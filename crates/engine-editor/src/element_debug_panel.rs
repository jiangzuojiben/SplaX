//! Dockable GAS-Style Elemental Reaction & Presentation Workbench (`EditorTab::ElementDebugger`)
//! plus 3D Viewport Element Badges, Wind Direction Arrows, and Play-mode Test Sprayer.
//!
//! Upgrades the Element Debugger into a full Unreal-GAS-style orchestrator:
//! 1. **Reaction GAS & FX (`Orchestrator`)**: per-reaction trigger rules, GAS tag gates,
//!    custom `GameplayEffect` (Instant / Duration / Infinite + DoT/HoT + AoE + Granted Tags + Cue/Event/Script Hook),
//!    VFX recipe binding, 3D lightning arcs, bouncing micro-debris, material flash, physics blasts/sparks/water/wind,
//!    spatial audio (event + file), camera shake, gamepad rumble, and 1-click live preview!
//! 2. **Editable 7×7 Reaction Matrix (`Matrix`)**: click any `(Target, Applied)` pair to inspect,
//!    rebind its `ReactionKind` live, jump to its GAS/FX orchestrator, or apply onto the selected entity.
//! 3. **Projectiles & Brush Presentation (`Skills`)**: author `ElementProjectileProfile` & `DipFeedbackConfig`
//!    persisted to `res://data/element_skills.ron`.
//! 4. **Interactive Scene Elements (`Entities`)**: filter, inspect live GAS attributes/tags, and live-edit
//!    an entity's `ElementalComp` traits in both Edit and Play modes.
//! 5. **Reaction Audit Log (`Log`)**: live event stream with dispatched GAS & presentation trace pills.

use crate::element_preview::{ElementPreviewHostView, ElementReactionPreview, PreviewSubject};
use crate::gizmos::Projector;
use crate::i18n::{UiLanguage, current_language, t, tf};
use crate::theme;
use egui::{Color32, Pos2, Rect, RichText, Stroke, Vec2};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EffectiveActive, EntityId, Name, Parent};
use engine_ecs::world::GameWorld;
use engine_element::{
    ElementBrushComp, ElementSkillConfig, ElementType, ElementalComp, ElementalRuntimeState,
    ProjectileMotionStyle, ProjectileShapeKind, ProjectileSpreadPattern, ReactionEffectDuration,
    ReactionKind, ReactionModifierOp, WeightClass, entity_world_pos,
};
use engine_gas::AbilitySystemComp;
use engine_runtime::host::EngineHost;
use engine_vfs::Vfs;
use engine_vfx::VfxSimulator;
use glam::Vec3;
use std::collections::HashMap;

/// Non-GPU read-only host snapshot borrowed from `EngineHost`, enabling identical rendering
/// inside Studio and inside headless `egui` + `egui_dock` UI interaction tests.
#[derive(Copy, Clone)]
pub struct ElementDebugHostView<'a> {
    pub is_playing: bool,
    pub world: &'a GameWorld,
    pub skill_config: &'a ElementSkillConfig,
    pub skill_config_dirty: bool,
    pub element_runtime: &'a ElementalRuntimeState,
    pub vfx: &'a VfxSimulator,
    pub vfs: Option<&'a dyn Vfs>,
}

impl<'a> ElementDebugHostView<'a> {
    pub fn from_host(host: &'a EngineHost) -> Self {
        Self {
            is_playing: host.mode.is_playing(),
            world: host.active_world(),
            skill_config: &host.element_skill_config,
            skill_config_dirty: host.element_skill_config_dirty,
            element_runtime: &host.element_runtime,
            vfx: &host.vfx,
            vfs: Some(host.project.vfs.as_ref()),
        }
    }

    pub fn preview_view(&self) -> ElementPreviewHostView<'a> {
        ElementPreviewHostView {
            vfx: self.vfx,
            vfs: self.vfs,
        }
    }
}

fn select_reaction(state: &mut ElementDebugPanelState, kind: ReactionKind) {
    if state.selected_reaction != kind {
        state.selected_reaction = kind;
        state.req_tag_draft.clear();
        state.blk_tag_draft.clear();
        state.grant_tag_draft.clear();
    }
}

const BUILTIN_VFX_RECIPES: &[&str] = &[
    "",
    "blast_fireball",
    "chem_flame_plume",
    "chem_steam_burst",
    "chem_frost_shatter",
    "chem_electric_burst",
    "water_splash",
    "fire_ember",
    "wind_leaves",
    "wind_dust_motes",
    "dust_puff",
    "metal_sparks",
    "wood_splinters",
];

const QUICK_GAS_ATTRIBUTES: &[&str] = &[
    "Health",
    "ElementIntegrity",
    "MoveSpeed",
    "Mana",
    "Armor",
    "AttackPower",
];

const QUICK_GAS_TAGS: &[&str] = &[
    "State.Debuff.Burn",
    "State.Debuff.Stun",
    "State.Debuff.Frosted",
    "State.Debuff.Frozen",
    "State.Debuff.Shocked",
    "State.Buff.Flourishing",
    "State.Buff.Haste",
];

const FOOTPRINT_OPTIONS: &[&str] = &["soft_gaussian", "hard_disc", "star", "diamond"];

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ElementDebugSubTab {
    #[default]
    Orchestrator,
    Matrix,
    Skills,
    Entities,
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

/// Persistent UI state for Studio's Elemental GAS & Presentation Workbench + 3D Viewport Overlay.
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
    pub selected_reaction: ReactionKind,
    pub selected_matrix_cell: (ElementType, ElementType),
    pub selected_skill_element: ElementType,
    pub req_tag_draft: String,
    pub blk_tag_draft: String,
    pub grant_tag_draft: String,
    pub persist_entity_to_edit: bool,
    pub preview: ElementReactionPreview,
}

impl Default for ElementDebugPanelState {
    fn default() -> Self {
        Self {
            sub_tab: ElementDebugSubTab::Orchestrator,
            show_viewport_overlay: true,
            spray_mode_enabled: false,
            active_test_element: ElementType::Fire,
            filter_element: None,
            filter_trait: ElementTraitFilter::All,
            search: String::new(),
            clear_log_requested: false,
            selected_reaction: ReactionKind::Explode,
            selected_matrix_cell: (ElementType::Fire, ElementType::Lightning),
            selected_skill_element: ElementType::Fire,
            req_tag_draft: String::new(),
            blk_tag_draft: String::new(),
            grant_tag_draft: String::new(),
            persist_entity_to_edit: true,
            preview: ElementReactionPreview::new(),
        }
    }
}

/// Deferred runtime actions emitted by the Elemental GAS Workbench or Viewport Test Sprayer.
#[derive(Clone, Debug, Default)]
pub struct ElementDebugActions {
    pub apply_to_entity: Option<(EntityId, ElementType)>,
    pub spray_ray: Option<(ElementType, [f32; 3], [f32; 3])>,
    pub select_entity: Option<EntityId>,
    pub start_play: bool,
    pub clear_log: bool,
    pub update_skill_config: Option<ElementSkillConfig>,
    pub save_skill_config: bool,
    pub reload_skill_config: bool,
    pub reset_skill_config: bool,
    pub preview_reaction: Option<(ReactionKind, Option<EntityId>)>,
    pub preview_spray_element: Option<ElementType>,
    pub patch_entity_elemental: Option<(EntityId, ElementalComp, bool)>,
    pub audition_audio: Option<(String, String, f32)>,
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

fn shape_label(s: ProjectileShapeKind) -> &'static str {
    if current_language() == UiLanguage::ZhCn {
        s.label_zh()
    } else {
        s.label_en()
    }
}

fn motion_label(m: ProjectileMotionStyle) -> &'static str {
    if current_language() == UiLanguage::ZhCn {
        m.label_zh()
    } else {
        m.label_en()
    }
}

fn spread_label(p: ProjectileSpreadPattern) -> &'static str {
    if current_language() == UiLanguage::ZhCn {
        p.label_zh()
    } else {
        p.label_en()
    }
}

fn duration_policy_label(p: ReactionEffectDuration) -> &'static str {
    match p {
        ReactionEffectDuration::Instant => t("elem_debug.gas.duration_instant") /* Instant */,
        ReactionEffectDuration::Duration => t("elem_debug.gas.duration_timed") /* Duration */,
        ReactionEffectDuration::Infinite => t("elem_debug.gas.duration_infinite") /* Infinite */,
    }
}

/// Draw the upgraded dockable `元素调试台` (`Element Debugger` — GAS Reaction & Presentation Workbench).
pub fn draw_element_debugger_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) {
    draw_element_debugger_panel_with_view(
        ui,
        ElementDebugHostView::from_host(host),
        state,
        selected_entity,
        actions,
    );
}

pub fn draw_element_debugger_panel_with_view(
    ui: &mut egui::Ui,
    host: ElementDebugHostView<'_>,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) {
    let is_playing = host.is_playing;
    let world = host.world;
    let mut cfg = host.skill_config.clone();
    let mut cfg_dirty = false;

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

        ui.separator();
        if host.skill_config_dirty {
            ui.label(
                RichText::new(t("elem_debug.config.unsaved") /* ● Unsaved */)
                    .size(10.5)
                    .color(Color32::from_rgb(245, 186, 72)),
            );
        }
        if ui
            .small_button(t("elem_debug.config.save") /* Save Config */)
            .on_hover_text(
                t("elem_debug.config.save_tip") /* Save all reaction GAS effects, presentation bindings, matrix overrides & projectile profiles to res://data/element_skills.ron */,
            )
            .clicked()
        {
            actions.save_skill_config = true;
        }
        if ui
            .small_button(t("elem_debug.config.reload") /* Reload */)
            .on_hover_text(
                t("elem_debug.config.reload_tip") /* Reload res://data/element_skills.ron from disk */,
            )
            .clicked()
        {
            actions.reload_skill_config = true;
        }
        if ui
            .small_button(t("common.reset_all") /* Reset All */)
            .on_hover_text(
                t("elem_debug.config.reset_all_tip") /* Restore all reaction specs, matrix rules & projectile profiles to canonical engine defaults */,
            )
            .clicked()
        {
            actions.reset_skill_config = true;
        }
        ui.separator();
        let pop_active = state.preview.popout_open;
        let pop_btn = egui::Button::new(
            RichText::new(t("elem_debug.preview.window_btn") /* 🗗 Preview Window */)
                .size(11.0)
                .color(if pop_active {
                    Color32::from_rgb(14, 18, 24)
                } else {
                    Color32::from_rgb(126, 210, 255)
                }),
        )
        .fill(if pop_active {
            Color32::from_rgb(112, 198, 255)
        } else {
            theme::BG_CARD
        });
        if ui
            .add(pop_btn)
            .on_hover_text(
                t("elem_debug.preview.popout_tip") /* Open a dedicated resizable floating Reaction Preview Window */,
            )
            .clicked()
        {
            state.preview.popout_open = !state.preview.popout_open;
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
            .stroke(Stroke::new(
                1.0_f32,
                col.linear_multiply(if active { 1.0 } else { 0.45 }),
            ));
            if ui.add(btn).clicked() {
                state.active_test_element = elem;
            }
        }
        if is_playing {
            ui.separator();
            if ui
                .small_button(t("elem_debug.cast_preview") /* ▶ Cast Burst */)
                .on_hover_text(
                    t("elem_debug.cast_preview_tip") /* Fire a test burst of the selected element forward from the active camera */,
                )
                .clicked()
            {
                actions.preview_spray_element = Some(state.active_test_element);
            }
            if let Some(sel) = selected_entity {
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
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut state.sub_tab,
            ElementDebugSubTab::Orchestrator,
            t("elem_debug.tab.orchestrator") /* Reaction GAS & FX */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            ElementDebugSubTab::Matrix,
            t("elem_debug.tab.matrix") /* 7×7 Reaction Matrix */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            ElementDebugSubTab::Skills,
            t("elem_debug.tab.skills") /* Projectiles & Brush */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            ElementDebugSubTab::Entities,
            t("elem_debug.tab.entities") /* Scene Elements */,
        );
        let log_label = tf(
            "elem_debug.tab.log",
            &[("count", &host.element_runtime.reaction_log.len())],
        ) /* Reaction Log ({count}) */;
        ui.selectable_value(&mut state.sub_tab, ElementDebugSubTab::Log, log_label);
    });
    ui.add_space(4.0);

    match state.sub_tab {
        ElementDebugSubTab::Orchestrator => {
            cfg_dirty |= draw_reaction_orchestrator_tab(
                ui,
                host,
                &mut cfg,
                is_playing,
                state,
                selected_entity,
                actions,
            );
        }
        ElementDebugSubTab::Matrix => {
            cfg_dirty |= draw_reaction_matrix_tab(
                ui,
                &mut cfg,
                is_playing,
                state,
                selected_entity,
                actions,
            );
        }
        ElementDebugSubTab::Skills => {
            cfg_dirty |=
                draw_skills_presentation_tab(ui, host, &mut cfg, is_playing, state, actions);
        }
        ElementDebugSubTab::Entities => {
            draw_scene_elements_tab(ui, world, is_playing, state, selected_entity, actions);
        }
        ElementDebugSubTab::Log => {
            draw_reaction_log_tab(ui, host, state, actions);
        }
    }

    if cfg_dirty {
        actions.update_skill_config = Some(cfg);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tab 1: GAS-Style Elemental Reaction & Multi-Modal Presentation Orchestrator
// ═══════════════════════════════════════════════════════════════════════════

fn draw_reaction_orchestrator_tab(
    ui: &mut egui::Ui,
    host: ElementDebugHostView<'_>,
    cfg: &mut ElementSkillConfig,
    is_playing: bool,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) -> bool {
    let mut changed = false;
    let avail_w = ui.available_width().max(240.0);
    let avail_h = ui.available_height().max(160.0);

    // Responsive split:
    // - Wide dock (`>= 560px`): dedicated bounded two-column layout (left 13-reaction list + right inspector).
    // - Narrow dock (`< 560px`, e.g. right-side Inspector pane): full-width 13-reaction quick-select strip
    //   on top + full-width inspector below so the reaction list is NEVER clipped or pushed off-screen.
    if avail_w >= 560.0 {
        let list_w = (avail_w * 0.28).clamp(202.0, 250.0);
        let right_w = (avail_w - list_w - 14.0).max(260.0);

        ui.horizontal_top(|ui| {
            // ── Left Sidebar: All 13 Active Reactions (bounded width + height) ──
            ui.allocate_ui_with_layout(
                Vec2::new(list_w, avail_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_clip_rect(ui.clip_rect().intersect(ui.max_rect()));
                    ui.label(
                        RichText::new(t("elem_debug.orch.list_title") /* Reactions (13) */)
                            .size(11.0)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(3.0);
                    egui::ScrollArea::vertical()
                        .id_salt("elem_orch_reaction_list")
                        .auto_shrink([false, false])
                        .drag_to_scroll(false)
                        .show(ui, |ui| {
                            for &kind in &ReactionKind::ACTIVE {
                                changed |= draw_reaction_list_row(ui, host, cfg, state, kind);
                                ui.add_space(3.0);
                            }
                        });
                },
            );

            ui.separator();

            // ── Right Inspector: GAS & Multi-Modal Presentation Authoring (bounded) ──
            ui.allocate_ui_with_layout(
                Vec2::new(right_w, avail_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_clip_rect(ui.clip_rect().intersect(ui.max_rect()));
                    changed |= draw_reaction_inspector_column(
                        ui,
                        host,
                        cfg,
                        is_playing,
                        state,
                        selected_entity,
                        actions,
                    );
                },
            );
        });
    } else {
        // ── Narrow Mode: Compact Top Reaction Selector (Prev/Combo/Next + 13 Clickable Pills) ──
        egui::Frame::NONE
            .fill(theme::BG_CARD)
            .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(6, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(t("elem_debug.orch.list_title") /* Reactions (13) */)
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    if ui.small_button("◀").clicked() {
                        let idx = ReactionKind::ACTIVE
                            .iter()
                            .position(|&r| r == state.selected_reaction)
                            .unwrap_or(0);
                        let prev = (idx + ReactionKind::ACTIVE.len() - 1) % ReactionKind::ACTIVE.len();
                        select_reaction(state, ReactionKind::ACTIVE[prev]);
                    }
                    if ui.small_button("▶").clicked() {
                        let idx = ReactionKind::ACTIVE
                            .iter()
                            .position(|&r| r == state.selected_reaction)
                            .unwrap_or(0);
                        let next = (idx + 1) % ReactionKind::ACTIVE.len();
                        select_reaction(state, ReactionKind::ACTIVE[next]);
                    }
                    let mut picked = state.selected_reaction;
                    egui::ComboBox::from_id_salt("elem_orch_compact_reaction_pick")
                        .selected_text(reaction_short_label(picked))
                        .width((ui.available_width() - 8.0).clamp(96.0, 170.0))
                        .show_ui(ui, |ui| {
                            for &rk in &ReactionKind::ACTIVE {
                                if ui
                                    .selectable_value(&mut picked, rk, reaction_short_label(rk))
                                    .changed()
                                {
                                    select_reaction(state, picked);
                                }
                            }
                        });
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    for &kind in &ReactionKind::ACTIVE {
                        let spec_ro = cfg.reaction_spec(kind);
                        let is_sel = state.selected_reaction == kind;
                        let [r, g, b] = kind.color_rgb();
                        let col = Color32::from_rgb(r, g, b);
                        let custom = cfg.is_reaction_customized(kind);
                        let label_txt = if custom {
                            format!("{} ●", reaction_short_label(kind))
                        } else {
                            reaction_short_label(kind).to_string()
                        };
                        let text_col = if !spec_ro.enabled {
                            theme::TEXT_MUTED
                        } else if is_sel {
                            Color32::from_rgb(14, 16, 20)
                        } else {
                            col
                        };
                        let fill = if is_sel {
                            col
                        } else if !spec_ro.enabled {
                            Color32::from_rgba_unmultiplied(30, 32, 38, 120)
                        } else {
                            Color32::from_rgba_unmultiplied(r, g, b, 24)
                        };
                        let btn = egui::Button::new(
                            RichText::new(label_txt).size(10.5).strong().color(text_col),
                        )
                        .fill(fill)
                        .stroke(Stroke::new(
                            if is_sel { 1.4_f32 } else { 1.0_f32 },
                            col.linear_multiply(if is_sel { 1.0 } else { 0.55 }),
                        ));
                        let resp = ui
                            .add(btn)
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(reaction_description(kind));
                        if resp.clicked() {
                            select_reaction(state, kind);
                        }
                    }
                });
            });

        ui.add_space(4.0);
        let rem_h = ui.available_height().max(140.0);
        ui.allocate_ui_with_layout(
            Vec2::new(avail_w, rem_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_clip_rect(ui.clip_rect().intersect(ui.max_rect()));
                changed |= draw_reaction_inspector_column(
                    ui,
                    host,
                    cfg,
                    is_playing,
                    state,
                    selected_entity,
                    actions,
                );
            },
        );
    }

    changed
}

/// Render a single row in the 13-reaction sidebar:
/// - Left: non-overlapping `[✓]` enable/disable checkbox.
/// - Right: 100%-area clickable card with instant hover feedback, pointing-hand cursor,
///   selected accent stripe, and active channel pills (`GAS`/`VFX`/`PHY`/`SFX`/`CAM`).
fn draw_reaction_list_row(
    ui: &mut egui::Ui,
    host: ElementDebugHostView<'_>,
    cfg: &mut ElementSkillConfig,
    state: &mut ElementDebugPanelState,
    kind: ReactionKind,
) -> bool {
    let mut changed = false;
    let spec_ro = cfg.reaction_spec(kind);
    let is_sel = state.selected_reaction == kind;
    let [r, g, b] = kind.color_rgb();
    let col = Color32::from_rgb(r, g, b);
    let custom = cfg.is_reaction_customized(kind);
    let count = host
        .element_runtime
        .reaction_counts
        .get(&kind)
        .copied()
        .unwrap_or(0);

    ui.push_id(kind, |ui| {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;

            // Non-overlapping enable/disable toggle on the left, aligned with the card title row
            let mut en = spec_ro.enabled;
            ui.vertical(|ui| {
                ui.add_space(4.0);
                if ui
                    .checkbox(&mut en, "")
                    .on_hover_text(
                        t("elem_debug.orch.enable_reaction_tip") /* Enable / Disable this reaction rule globally (unchecked reactions will not fire in gameplay) */,
                    )
                    .changed()
                {
                    cfg.reaction_spec_mut(kind).enabled = en;
                    changed = true;
                }
            });

            // Full-width clickable reaction card on the right (ZERO inner interactive widgets!)
            let card_w = (ui.available_width() - 2.0).max(96.0);
            let card_id = ui.make_persistent_id(("elem_reaction_card", kind));

            let mut prepared = egui::Frame::NONE
                .corner_radius(4.0)
                .inner_margin(egui::Margin {
                    left: 8,
                    right: 6,
                    top: 4,
                    bottom: 4,
                })
                .begin(ui);
            {
                let cui = &mut prepared.content_ui;
                let inner_w = (card_w - 14.0).max(76.0);
                cui.set_min_width(inner_w);
                cui.set_max_width(inner_w);

                let title_col = if !spec_ro.enabled {
                    theme::TEXT_MUTED
                } else if is_sel {
                    Color32::WHITE
                } else {
                    col
                };

                cui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(reaction_short_label(kind))
                                .size(11.5)
                                .strong()
                                .color(title_col),
                        )
                        .selectable(false),
                    );
                    if count > 0 {
                        draw_small_tag(ui, &format!("×{count}"), theme::PLAY_GREEN);
                    }
                    if custom {
                        ui.add(
                            egui::Label::new(
                                RichText::new("●")
                                    .size(9.0)
                                    .color(Color32::from_rgb(245, 190, 72)),
                            )
                            .selectable(false),
                        );
                    }
                });

                // Compact active-channel indicator strip (non-interactive pills so entire card clicks cleanly)
                cui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                    if spec_ro.gas_effect_enabled {
                        draw_small_tag(ui, "GAS", Color32::from_rgb(112, 232, 152));
                    }
                    if spec_ro.vfx_enabled && !spec_ro.vfx_recipe.is_empty() {
                        draw_small_tag(ui, "VFX", Color32::from_rgb(116, 196, 255));
                    }
                    if spec_ro.blast_strength > 1e-3 || spec_ro.wind_impulse_strength > 1e-3 {
                        draw_small_tag(ui, "PHY", Color32::from_rgb(255, 174, 86));
                    }
                    if !spec_ro.audio_event.is_empty() || !spec_ro.audio_file.is_empty() {
                        draw_small_tag(ui, "SFX", Color32::from_rgb(218, 156, 255));
                    }
                    if spec_ro.camera_shake_amp > 1e-4 {
                        draw_small_tag(ui, "CAM", Color32::from_rgb(255, 126, 146));
                    }
                });
            }

            let space_resp = prepared.allocate_space(ui);
            let card_rect = space_resp.rect;
            let card_resp = ui
                .interact(card_rect, card_id, egui::Sense::click())
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(reaction_description(kind));

            let hovered = card_resp.hovered();
            let pressed = card_resp.is_pointer_button_down_on();

            prepared.frame.fill = if is_sel {
                Color32::from_rgba_unmultiplied(r, g, b, if hovered { 68 } else { 54 })
            } else if pressed {
                Color32::from_rgba_unmultiplied(r, g, b, 46)
            } else if hovered {
                Color32::from_rgba_unmultiplied(r, g, b, 30)
            } else if !spec_ro.enabled {
                Color32::from_rgba_unmultiplied(30, 32, 38, 120)
            } else {
                theme::BG_CARD
            };
            prepared.frame.stroke = if is_sel {
                Stroke::new(1.5_f32, col)
            } else if hovered {
                Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(r, g, b, 170))
            } else {
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(r, g, b, 55))
            };
            prepared.paint(ui);

            if is_sel {
                let stripe = Rect::from_min_max(
                    Pos2::new(card_rect.left() + 1.0, card_rect.top() + 3.0),
                    Pos2::new(card_rect.left() + 4.0, card_rect.bottom() - 3.0),
                );
                ui.painter().rect_filled(stripe, 1.5, col);
            }

            if card_resp.clicked() {
                select_reaction(state, kind);
            }
        });
    });

    changed
}

fn draw_reaction_inspector_column(
    ui: &mut egui::Ui,
    host: ElementDebugHostView<'_>,
    cfg: &mut ElementSkillConfig,
    is_playing: bool,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) -> bool {
    let mut changed = false;
    let kind = state.selected_reaction;
    let [r, g, b] = kind.color_rgb();
    let accent = Color32::from_rgb(r, g, b);
    let mut spec = cfg.reaction_spec(kind);
    let mut spec_changed = false;

    // Header Banner (pinned cleanly at top of inspector column)
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(r, g, b, 28))
        .stroke(Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(r, g, b, 110),
        ))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                ui.label(
                    RichText::new(reaction_short_label(kind))
                        .size(14.0)
                        .strong()
                        .color(accent),
                );
                ui.label(
                    RichText::new(format!("({})", kind.as_str()))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                spec_changed |= ui
                    .checkbox(
                        &mut spec.enabled,
                        t("elem_debug.orch.enable_reaction") /* Enabled */,
                    )
                    .changed();

                // Isolated zero-side-effect sandbox audition button (NEVER mutates main scene or locks scene switching!)
                let preview_btn = egui::Button::new(
                    RichText::new(
                        t("elem_debug.orch.preview_btn") /* ▶ Preview FX & GAS */,
                    )
                    .size(11.5)
                    .strong()
                    .color(Color32::from_rgb(14, 18, 22)),
                )
                .fill(accent);
                if ui
                    .add(preview_btn)
                    .on_hover_text(
                        t("elem_debug.orch.preview_tip") /* Safely replays this reaction with full VFX, GAS effects & SFX inside the isolated preview stage — never modifies your active scene or blocks scene switching. */,
                    )
                    .clicked()
                {
                    if !state.preview.popout_open {
                        state.preview.embedded_open = true;
                    }
                    state.preview.paused = false;
                    state.preview.request_explicit_replay();
                }
                if is_playing
                    && ui
                        .small_button(
                            t("elem_debug.orch.trigger_in_play_btn") /* ⚡ Trigger in Play Scene */,
                        )
                        .on_hover_text(
                            t("elem_debug.orch.trigger_in_play_tip") /* Trigger this reaction directly on the selected entity (or in front of camera) inside the currently running Play scene. */,
                        )
                        .clicked()
                {
                    actions.preview_reaction = Some((kind, selected_entity));
                }
                if ui
                    .small_button(t("elem_debug.orch.reset_one") /* Reset Default */)
                    .clicked()
                {
                    cfg.reset_reaction_spec(kind);
                    spec = cfg.reaction_spec(kind);
                    spec_changed = false;
                    changed = true;
                }
            });
            ui.label(
                RichText::new(reaction_description(kind))
                    .size(11.0)
                    .color(theme::TEXT_SECONDARY),
            );
        });

    ui.add_space(4.0);

    // Scrollable right-inspector body (Embedded 3D Preview + all 4 GAS/VFX/Physics/Audio cards)
    // Putting the preview inside this ScrollArea guarantees short bottom docks NEVER squish the
    // GAS/VFX/Physics/Audio controls to 0px height!
    egui::ScrollArea::vertical()
        .id_salt("elem_orch_inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Embedded Live 3D Reaction Preview Viewport (or dock-back strip if popped out!)
            draw_embedded_preview_section(
                ui,
                host,
                cfg,
                state,
                PreviewSubject::Reaction(kind),
                200.0,
                actions,
            );
            ui.add_space(4.0);

            let field_w = (ui.available_width() * 0.48).clamp(110.0, 220.0);

            // ── Card 1: Trigger Gate & Core Reaction Rules ──
            egui::CollapsingHeader::new(
                RichText::new(
                    t("elem_debug.orch.sec_rules") /* 1. Trigger Gate & Core Rules */,
                )
                .strong(),
            )
            .id_salt("elem_gas_sec_rules")
            .default_open(true)
            .show(ui, |ui| {
                ui.push_id(kind, |ui| {
                    egui::Grid::new("elem_orch_rules_grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label(t("elem_debug.orch.cooldown") /* Cooldown (s): */);
                                spec_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut spec.cooldown_sec)
                                            .speed(0.02)
                                            .range(0.0..=30.0)
                                            .suffix(" s"),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label(t("elem_debug.orch.radius_mul") /* Radius Scale: */);
                                spec_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut spec.radius_mul, 0.1..=4.0)
                                            .suffix("x"),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label(t("elem_debug.orch.duration_mul") /* Duration Scale: */);
                                spec_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut spec.duration_mul, 0.1..=5.0)
                                            .suffix("x"),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label(
                                    t("elem_debug.orch.secondary_life") /* Spawned Lifetime (s): */,
                                );
                                spec_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut spec.secondary_lifetime_sec)
                                            .speed(0.2)
                                            .range(0.0..=120.0)
                                            .suffix(" s"),
                                    )
                                    .on_hover_text(
                                        t("elem_debug.orch.secondary_life_tip") /* 0 = use built-in default lifetime for steam clouds / water & ice patches */,
                                    )
                                    .changed();
                                ui.end_row();
                            });

                        ui.horizontal_wrapped(|ui| {
                            spec_changed |= ui
                                .checkbox(
                                    &mut spec.consume_target,
                                    t("elem_debug.orch.consume_target") /* Consume Non-Solidified */,
                                )
                                .changed();
                            spec_changed |= ui
                                .checkbox(
                                    &mut spec.chain_enabled,
                                    t("elem_debug.orch.chain_enabled") /* Allow Chain Spread */,
                                )
                                .changed();
                            spec_changed |= ui
                                .checkbox(
                                    &mut spec.spawn_secondary_entity,
                                    t("elem_debug.orch.spawn_secondary") /* Spawn Secondary Entity */,
                                )
                                .changed();
                        });

                        ui.add_space(3.0);
                        spec_changed |= draw_tag_chip_editor(
                            ui,
                            t("elem_debug.orch.required_tags") /* Required Target Tags: */,
                            &mut spec.required_tags,
                            &mut state.req_tag_draft,
                            Color32::from_rgb(112, 206, 255),
                        );
                        spec_changed |= draw_tag_chip_editor(
                            ui,
                            t("elem_debug.orch.blocked_tags") /* Blocked Target Tags: */,
                            &mut spec.blocked_tags,
                            &mut state.blk_tag_draft,
                            Color32::from_rgb(245, 118, 118),
                        );
                    });
                    });

                    ui.add_space(4.0);

                    // ── Card 2: GAS GameplayEffect, Attributes, Tags & Script Hooks ──
                    egui::CollapsingHeader::new(
                        RichText::new(
                            t("elem_debug.orch.sec_gas") /* 2. GAS GameplayEffect, Tags & Hooks */,
                        )
                        .strong(),
                    )
                    .id_salt("elem_gas_sec_effect")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.push_id(kind, |ui| {
                        spec_changed |= ui
                            .checkbox(
                                &mut spec.gas_effect_enabled,
                                t("elem_debug.gas.enable_effect") /* Apply GAS GameplayEffect on Reaction */,
                            )
                            .changed();

                        if spec.gas_effect_enabled {
                            egui::Grid::new("elem_orch_gas_grid")
                                .num_columns(2)
                                .spacing([10.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label(
                                        t("elem_debug.gas.duration_policy") /* Duration Policy: */,
                                    );
                                    egui::ComboBox::from_id_salt("elem_gas_dur_policy")
                                        .selected_text(duration_policy_label(
                                            spec.gas_duration_policy,
                                        ))
                                        .width(120.0)
                                        .show_ui(ui, |ui| {
                                            for &pol in &ReactionEffectDuration::ALL {
                                                if ui
                                                    .selectable_value(
                                                        &mut spec.gas_duration_policy,
                                                        pol,
                                                        duration_policy_label(pol),
                                                    )
                                                    .changed()
                                                {
                                                    spec_changed = true;
                                                }
                                            }
                                        });
                                    ui.end_row();

                                    if spec.gas_duration_policy != ReactionEffectDuration::Instant {
                                        if spec.gas_duration_policy
                                            == ReactionEffectDuration::Duration
                                        {
                                            ui.label(
                                                t("elem_debug.gas.duration_sec") /* Effect Duration: */,
                                            );
                                            spec_changed |= ui
                                                .add(
                                                    egui::DragValue::new(
                                                        &mut spec.gas_duration_sec,
                                                    )
                                                    .speed(0.1)
                                                    .range(0.1..=300.0)
                                                    .suffix(" s"),
                                                )
                                                .changed();
                                            ui.end_row();
                                        }

                                        ui.label(
                                            t("elem_debug.gas.period_sec") /* Period Tick (DoT): */,
                                        );
                                        spec_changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut spec.gas_period_sec)
                                                    .speed(0.05)
                                                    .range(0.0..=60.0)
                                                    .suffix(" s"),
                                            )
                                            .on_hover_text(
                                                t("elem_debug.gas.period_tip") /* 0 = continuous modifier (e.g. MoveSpeed slow); >0 = periodic DoT/HoT tick interval */,
                                            )
                                            .changed();
                                        ui.end_row();

                                        ui.label(
                                            t("elem_debug.gas.max_stacks") /* Max Stacks: */,
                                        );
                                        spec_changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut spec.gas_max_stacks)
                                                    .range(1..=99),
                                            )
                                            .changed();
                                        ui.end_row();
                                    }

                                    ui.label(t("elem_debug.gas.modifier") /* Attribute Modifier: */);
                                    ui.horizontal(|ui| {
                                        spec_changed |= ui
                                            .add(
                                                egui::TextEdit::singleline(&mut spec.gas_attribute)
                                                    .desired_width(110.0),
                                            )
                                            .changed();
                                        egui::ComboBox::from_id_salt("elem_gas_attr_quick")
                                            .selected_text("▾")
                                            .width(26.0)
                                            .show_ui(ui, |ui| {
                                                for &attr in QUICK_GAS_ATTRIBUTES {
                                                    if ui
                                                        .selectable_label(
                                                            spec.gas_attribute == attr,
                                                            attr,
                                                        )
                                                        .clicked()
                                                    {
                                                        spec.gas_attribute = attr.into();
                                                        spec_changed = true;
                                                    }
                                                }
                                            });
                                        egui::ComboBox::from_id_salt("elem_gas_mod_op")
                                            .selected_text(spec.gas_modifier_op.symbol())
                                            .width(42.0)
                                            .show_ui(ui, |ui| {
                                                for &op in &ReactionModifierOp::ALL {
                                                    if ui
                                                        .selectable_value(
                                                            &mut spec.gas_modifier_op,
                                                            op,
                                                            op.symbol(),
                                                        )
                                                        .changed()
                                                    {
                                                        spec_changed = true;
                                                    }
                                                }
                                            });
                                        spec_changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut spec.gas_magnitude)
                                                    .speed(0.5),
                                            )
                                            .changed();
                                    });
                                    ui.end_row();

                                    ui.label(t("elem_debug.gas.aoe") /* AoE Broadcast: */);
                                    ui.horizontal(|ui| {
                                        spec_changed |= ui
                                            .checkbox(
                                                &mut spec.gas_apply_aoe,
                                                t("elem_debug.gas.apply_aoe") /* Apply to Nearby ASCs */,
                                            )
                                            .changed();
                                        if spec.gas_apply_aoe {
                                            spec_changed |= ui
                                                .add(
                                                    egui::DragValue::new(&mut spec.gas_aoe_radius)
                                                        .speed(0.1)
                                                        .range(0.2..=40.0)
                                                        .suffix(" m"),
                                                )
                                                .changed();
                                        }
                                    });
                                    ui.end_row();
                                });

                            ui.add_space(2.0);
                            spec_changed |= draw_tag_chip_editor(
                                ui,
                                t("elem_debug.gas.granted_tags") /* Granted Tags: */,
                                &mut spec.gas_granted_tags,
                                &mut state.grant_tag_draft,
                                Color32::from_rgb(108, 232, 148),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(t("elem_debug.gas.quick_tags") /* Quick Add: */)
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                for &qt in QUICK_GAS_TAGS {
                                    if !spec.gas_granted_tags.iter().any(|x| x == qt)
                                        && ui
                                            .small_button(format!(
                                                "+{}",
                                                qt.rsplit('.').next().unwrap_or(qt)
                                            ))
                                            .on_hover_text(qt)
                                            .clicked()
                                    {
                                        spec.gas_granted_tags.push(qt.into());
                                        spec_changed = true;
                                    }
                                }
                            });
                        }

                        ui.add_space(4.0);
                        egui::Grid::new("elem_orch_hooks_grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label(t("elem_debug.gas.cue_tag") /* GameplayCue Tag: */);
                                spec_changed |= ui
                                    .add(
                                        egui::TextEdit::singleline(&mut spec.gas_cue_tag)
                                            .hint_text(kind.cue_tag())
                                            .desired_width(field_w),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label(t("elem_debug.gas.event_tag") /* GameplayEvent Tag: */);
                                spec_changed |= ui
                                    .add(
                                        egui::TextEdit::singleline(&mut spec.gas_event_tag)
                                            .hint_text("Event.Element.Reaction")
                                            .desired_width(field_w),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label(
                                    t("elem_debug.gas.script_hook") /* Luau Script Hook ID: */,
                                );
                                spec_changed |= ui
                                    .add(
                                        egui::TextEdit::singleline(&mut spec.script_hook_tag)
                                            .hint_text("e.g. Hook.BossExplode")
                                            .desired_width(field_w),
                                    )
                                    .on_hover_text(
                                        t("elem_debug.gas.script_hook_tip") /* Forwarded inside payload.script_hook to Luau on_cue(ctx, cue) and on_event(ctx, tag, mag, payload) */,
                                    )
                                    .changed();
                                ui.end_row();
                            });
                        });
                    });

                    ui.add_space(4.0);

                    // ── Card 3: Visual FX, Lightning Arcs, Micro-Debris & Material Flash ──
                    egui::CollapsingHeader::new(
                        RichText::new(
                            t("elem_debug.orch.sec_visual") /* 3. VFX, Arcs, Debris & Material Presentation */,
                        )
                        .strong(),
                    )
                    .id_salt("elem_gas_sec_visual")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.push_id(kind, |ui| {
                        egui::Grid::new("elem_orch_vfx_grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label(t("elem_debug.vfx.recipe") /* VFX Recipe: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui.checkbox(&mut spec.vfx_enabled, "").changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::TextEdit::singleline(&mut spec.vfx_recipe)
                                                .hint_text("blast_fireball / res://vfx/...")
                                                .desired_width(155.0),
                                        )
                                        .changed();
                                    egui::ComboBox::from_id_salt("elem_vfx_recipe_picker")
                                        .selected_text("▾")
                                        .width(26.0)
                                        .show_ui(ui, |ui| {
                                            for &preset in BUILTIN_VFX_RECIPES {
                                                let lbl = if preset.is_empty() {
                                                    t("elem_debug.vfx.none") /* (None) */
                                                } else {
                                                    preset
                                                };
                                                if ui
                                                    .selectable_label(spec.vfx_recipe == preset, lbl)
                                                    .clicked()
                                                {
                                                    spec.vfx_recipe = preset.into();
                                                    spec.vfx_enabled = !preset.is_empty();
                                                    spec_changed = true;
                                                }
                                            }
                                            // Also surface any extra custom loaded recipes in VfxSimulator
                                            let mut extra: Vec<String> = host
                                                .vfx
                                                .recipes
                                                .keys()
                                                .filter(|k| {
                                                    !BUILTIN_VFX_RECIPES.contains(&k.as_str())
                                                })
                                                .cloned()
                                                .collect();
                                            extra.sort();
                                            if !extra.is_empty() {
                                                ui.separator();
                                                for name in extra {
                                                    if ui
                                                        .selectable_label(
                                                            spec.vfx_recipe == name,
                                                            &name,
                                                        )
                                                        .clicked()
                                                    {
                                                        spec.vfx_recipe = name;
                                                        spec.vfx_enabled = true;
                                                        spec_changed = true;
                                                    }
                                                }
                                            }
                                        });
                                });
                                ui.end_row();

                                ui.label(t("elem_debug.vfx.scale_offset") /* Scale / Offset Y: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut spec.vfx_scale, 0.1..=5.0)
                                                .suffix("x"),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.vfx_offset_y)
                                                .speed(0.05)
                                                .range(-5.0..=10.0)
                                                .prefix("Y ")
                                                .suffix("m"),
                                        )
                                        .changed();
                                });
                                ui.end_row();

                                ui.label(
                                    t("elem_debug.vfx.arcs_debris") /* 3D Arcs & Micro-Debris: */,
                                );
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .checkbox(
                                            &mut spec.spawn_lightning_arcs,
                                            t("elem_debug.vfx.lightning_arcs") /* Lightning Arcs */,
                                        )
                                        .changed();
                                    ui.label(t("elem_debug.vfx.debris_count") /* Debris: */);
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.debris_count)
                                                .range(0..=48),
                                        )
                                        .changed();
                                });
                                ui.end_row();

                                ui.label(t("elem_debug.vfx.mat_flash") /* Material Flash: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .checkbox(
                                            &mut spec.material_flash_enabled,
                                            t("common.enabled") /* Enabled */,
                                        )
                                        .changed();
                                    if spec.material_flash_enabled {
                                        let mut rgb = spec.material_tint;
                                        if ui.color_edit_button_srgb(&mut rgb).changed() {
                                            spec.material_tint = rgb;
                                            spec_changed = true;
                                        }
                                        spec_changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut spec.material_emissive_intensity,
                                                    0.0..=5.0,
                                                )
                                                .prefix("Em "),
                                            )
                                            .changed();
                                    }
                                });
                                ui.end_row();
                            });
                        });
                    });

                    ui.add_space(4.0);

                    // ── Card 4: Physics, Spatial Audio, Camera Shake & Haptics ──
                    egui::CollapsingHeader::new(
                        RichText::new(
                            t("elem_debug.orch.sec_juice") /* 4. Physics, Spatial Audio, Camera Shake & Rumble */,
                        )
                        .strong(),
                    )
                    .id_salt("elem_gas_sec_juice")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.push_id(kind, |ui| {
                        egui::Grid::new("elem_orch_juice_grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label(t("elem_debug.juice.blast") /* Physics Blast: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.blast_strength)
                                                .speed(0.25)
                                                .range(0.0..=80.0)
                                                .prefix("F "),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.blast_radius)
                                                .speed(0.1)
                                                .range(0.3..=30.0)
                                                .prefix("R ")
                                                .suffix("m"),
                                        )
                                        .changed();
                                });
                                ui.end_row();

                                ui.label(
                                    t("elem_debug.juice.sparks_water") /* Embers / Water Pour: */,
                                );
                                ui.horizontal(|ui| {
                                    ui.label(t("elem_debug.juice.sparks") /* Embers: */);
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.spark_count)
                                                .range(0..=48),
                                        )
                                        .changed();
                                    ui.label(t("elem_debug.juice.water") /* Water: */);
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.water_splash_volume)
                                                .speed(0.02)
                                                .range(0.0..=2.0),
                                        )
                                        .changed();
                                });
                                ui.end_row();

                                ui.label(t("elem_debug.juice.wind_burst") /* 3D Wind Burst: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.wind_impulse_strength)
                                                .speed(0.2)
                                                .range(0.0..=40.0)
                                                .prefix("F "),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.wind_impulse_radius)
                                                .speed(0.1)
                                                .range(0.3..=30.0)
                                                .prefix("R ")
                                                .suffix("m"),
                                        )
                                        .changed();
                                });
                                ui.end_row();

                                ui.label(t("elem_debug.juice.audio_event") /* Audio Event: */);
                                spec_changed |= ui
                                    .add(
                                        egui::TextEdit::singleline(&mut spec.audio_event)
                                            .hint_text("Play_Element_Explode")
                                            .desired_width(field_w),
                                    )
                                    .changed();
                                ui.end_row();

                                ui.label(t("elem_debug.juice.audio_file") /* Audio File URI: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .add(
                                            egui::TextEdit::singleline(&mut spec.audio_file)
                                                .hint_text("res://audio/sfx/boom.wav")
                                                .desired_width((field_w - 48.0).max(90.0)),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.audio_volume)
                                                .speed(0.05)
                                                .range(0.0..=2.0)
                                                .prefix("Vol "),
                                        )
                                        .changed();
                                });
                                ui.end_row();

                                ui.label(t("elem_debug.juice.camera_shake") /* Camera Shake: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.camera_shake_amp)
                                                .speed(0.01)
                                                .range(0.0..=2.0)
                                                .prefix("Amp "),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.camera_shake_dur)
                                                .speed(0.02)
                                                .range(0.0..=5.0)
                                                .suffix("s"),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.camera_shake_freq)
                                                .speed(0.5)
                                                .range(1.0..=60.0)
                                                .suffix("Hz"),
                                        )
                                        .changed();
                                });
                                ui.end_row();

                                ui.label(t("elem_debug.juice.rumble") /* Gamepad Rumble: */);
                                ui.horizontal(|ui| {
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.rumble_low)
                                                .speed(0.05)
                                                .range(0.0..=1.0)
                                                .prefix("Lo "),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.rumble_high)
                                                .speed(0.05)
                                                .range(0.0..=1.0)
                                                .prefix("Hi "),
                                        )
                                        .changed();
                                    spec_changed |= ui
                                        .add(
                                            egui::DragValue::new(&mut spec.rumble_dur)
                                                .speed(0.02)
                                                .range(0.0..=3.0)
                                                .suffix("s"),
                                        )
                                        .changed();
                                });
                                ui.end_row();
                            });
                        });
                    });
                });

    if spec_changed {
        spec.sanitize();
        *cfg.reaction_spec_mut(kind) = spec;
        changed = true;
    }

    changed
}

fn draw_embedded_preview_section(
    ui: &mut egui::Ui,
    host: ElementDebugHostView<'_>,
    cfg: &ElementSkillConfig,
    state: &mut ElementDebugPanelState,
    subject: PreviewSubject,
    height: f32,
    actions: &mut ElementDebugActions,
) {
    if state.preview.popout_open {
        egui::Frame::NONE
            .fill(theme::BG_CARD)
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(82, 162, 224)))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(
                            t("elem_debug.preview.popout_active_banner") /* ● Dedicated Preview Window is open */,
                        )
                        .size(11.0)
                        .color(Color32::from_rgb(132, 212, 255)),
                    );
                    if ui
                        .small_button(t("elem_debug.preview.dock_back") /* Dock Back */)
                        .clicked()
                    {
                        state.preview.popout_open = false;
                    }
                });
            });
        return;
    }

    egui::Frame::NONE
        .fill(theme::BG_CARD)
        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 5))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let arrow = if state.preview.embedded_open { "▾" } else { "▸" };
                if ui
                    .small_button(format!(
                        "{arrow} {}",
                        t("elem_debug.preview.embedded_title") /* Live 3D Reaction Preview */
                    ))
                    .clicked()
                {
                    state.preview.embedded_open = !state.preview.embedded_open;
                }
                if !state.preview.embedded_open
                    && ui
                        .small_button(t("elem_debug.preview.popout") /* 🗗 Pop-Out Window */)
                        .clicked()
                {
                    state.preview.popout_open = true;
                }
            });
            if state.preview.embedded_open {
                ui.add_space(3.0);
                state.preview.draw_viewport_with_view(
                    ui,
                    host.preview_view(),
                    cfg,
                    subject,
                    Some(height),
                    false,
                    actions,
                );
            }
        });
}

fn draw_tag_chip_editor(
    ui: &mut egui::Ui,
    label: &str,
    tags: &mut Vec<String>,
    draft: &mut String,
    chip_col: Color32,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).size(10.5).color(theme::TEXT_SECONDARY));
        let mut rm_idx = None;
        for (i, tag) in tags.iter().enumerate() {
            let btn = egui::Button::new(RichText::new(format!("{tag} ×")).size(10.0).color(chip_col))
                .fill(Color32::from_rgba_unmultiplied(
                    chip_col.r(),
                    chip_col.g(),
                    chip_col.b(),
                    28,
                ))
                .small();
            if ui.add(btn).clicked() {
                rm_idx = Some(i);
            }
        }
        if let Some(idx) = rm_idx {
            tags.remove(idx);
            changed = true;
        }
        let resp = ui.add(
            egui::TextEdit::singleline(draft)
                .hint_text("State.Tag")
                .desired_width(110.0),
        );
        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if (ui.small_button("+").clicked() || enter) && !draft.trim().is_empty() {
            let clean = draft.trim().to_string();
            if !tags.iter().any(|x| x == &clean) {
                tags.push(clean);
                changed = true;
            }
            draft.clear();
        }
    });
    changed
}

// ═══════════════════════════════════════════════════════════════════════════
// Tab 2: Editable 7×7 Ordered Reaction Matrix
// ═══════════════════════════════════════════════════════════════════════════

fn draw_reaction_matrix_tab(
    ui: &mut egui::Ui,
    cfg: &mut ElementSkillConfig,
    is_playing: bool,
    state: &mut ElementDebugPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut ElementDebugActions,
) -> bool {
    let mut changed = false;
    ui.label(
        RichText::new(
            t("elem_debug.matrix_hint") /* Ordered Matrix: Row = Target Element (Scene Object), Column = Applied Element (Brush Particle). Click a cell to rebind its reaction rule or apply onto the selected entity. */,
        )
        .size(11.0)
        .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);

    // Selected cell rule rebinding bar
    let (sel_target, sel_applied) = state.selected_matrix_cell;
    let cur_reaction = cfg.resolve_matrix(sel_target, sel_applied);
    egui::Frame::NONE
        .fill(theme::BG_CARD)
        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(t("elem_debug.matrix.selected_rule") /* Selected Rule: */)
                        .size(11.0)
                        .strong(),
                );
                draw_element_pill(ui, sel_target);
                ui.label(RichText::new("+").size(11.0).color(theme::TEXT_MUTED));
                draw_element_pill(ui, sel_applied);
                ui.label(RichText::new("→").size(11.0).color(theme::TEXT_MUTED));

                let mut chosen = cur_reaction;
                egui::ComboBox::from_id_salt("elem_matrix_rule_override")
                    .selected_text(reaction_short_label(chosen))
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        for &rk in &ReactionKind::ALL {
                            if ui
                                .selectable_value(&mut chosen, rk, reaction_short_label(rk))
                                .changed()
                            {
                                cfg.set_matrix_override(sel_target, sel_applied, chosen);
                                changed = true;
                            }
                        }
                    });

                if !chosen.is_none()
                    && ui
                        .small_button(
                            t("elem_debug.matrix.edit_effect") /* Edit GAS & FX → */,
                        )
                        .clicked()
                {
                    select_reaction(state, chosen);
                    state.sub_tab = ElementDebugSubTab::Orchestrator;
                }

                if is_playing {
                    if let Some(sel) = selected_entity {
                        if ui
                            .small_button(tf(
                                "elem_debug.apply_to_selected",
                                &[("elem", &elem_short_label(sel_applied))],
                            ) /* Apply {elem} to Selected */)
                            .clicked()
                        {
                            actions.apply_to_entity = Some((sel, sel_applied));
                        }
                    }
                }

                if !cfg.matrix_overrides.is_empty()
                    && ui
                        .small_button(
                            t("elem_debug.matrix.reset_overrides") /* Reset Matrix Overrides */,
                        )
                        .clicked()
                {
                    cfg.matrix_overrides.clear();
                    changed = true;
                }
            });
        });

    ui.add_space(5.0);

    egui::ScrollArea::both()
        .id_salt("elem_debug_matrix_scroll")
        .show(ui, |ui| {
            egui::Grid::new("elem_reaction_matrix_grid")
                .striped(true)
                .spacing([4.0, 4.0])
                .show(ui, |ui| {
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
                            let reaction = cfg.resolve_matrix(target, applied);
                            let overridden = cfg.is_matrix_overridden(target, applied);
                            let is_sel = state.selected_matrix_cell == (target, applied);
                            let [r, g, b] = reaction.color_rgb();
                            let bg = if reaction.is_none() {
                                Color32::from_rgba_unmultiplied(38, 42, 50, 140)
                            } else {
                                Color32::from_rgba_unmultiplied(r, g, b, if is_sel { 92 } else { 52 })
                            };
                            let fg = if reaction.is_none() {
                                theme::TEXT_MUTED
                            } else {
                                Color32::from_rgb(r, g, b)
                            };
                            let base_txt = if reaction.is_none() {
                                "—"
                            } else {
                                reaction_short_label(reaction)
                            };
                            let text = if overridden {
                                format!("{base_txt}*")
                            } else {
                                base_txt.to_string()
                            };
                            let stroke = if is_sel {
                                Stroke::new(1.6_f32, Color32::WHITE)
                            } else if overridden {
                                Stroke::new(1.2_f32, Color32::from_rgb(245, 190, 72))
                            } else {
                                Stroke::NONE
                            };
                            let btn = egui::Button::new(RichText::new(text).size(10.5).color(fg))
                                .fill(bg)
                                .stroke(stroke)
                                .min_size(Vec2::new(68.0, 22.0));
                            let resp = ui
                                .add(btn)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(format!(
                                    "{} + {} → {}\n{}",
                                    elem_short_label(target),
                                    elem_short_label(applied),
                                    reaction_short_label(reaction),
                                    reaction_description(reaction)
                                ));
                            if resp.clicked() {
                                state.selected_matrix_cell = (target, applied);
                                state.active_test_element = applied;
                                if !reaction.is_none() {
                                    select_reaction(state, reaction);
                                }
                            }
                            if resp.double_clicked() && !reaction.is_none() {
                                select_reaction(state, reaction);
                                state.sub_tab = ElementDebugSubTab::Orchestrator;
                            }
                        }
                        ui.end_row();
                    }
                });
        });

    changed
}

// ═══════════════════════════════════════════════════════════════════════════
// Tab 3: Elemental Projectiles & Brush Dip Visual Feedback (`element_skills.ron`)
// ═══════════════════════════════════════════════════════════════════════════

fn draw_skills_presentation_tab(
    ui: &mut egui::Ui,
    host: ElementDebugHostView<'_>,
    cfg: &mut ElementSkillConfig,
    is_playing: bool,
    state: &mut ElementDebugPanelState,
    actions: &mut ElementDebugActions,
) -> bool {
    let mut changed = false;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(t("elem_debug.skills.element_lbl") /* Element Profile: */)
                .size(11.0)
                .strong(),
        );
        for &elem in &ElementType::ACTIVE {
            let active = state.selected_skill_element == elem;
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
            .stroke(Stroke::new(
                1.0_f32,
                col.linear_multiply(if active { 1.0 } else { 0.45 }),
            ));
            if ui.add(btn).clicked() {
                state.selected_skill_element = elem;
                state.active_test_element = elem;
            }
        }
        ui.separator();
        if is_playing
            && ui
                .small_button(t("elem_debug.skills.test_cast") /* ▶ Test Cast */)
                .clicked()
        {
            actions.preview_spray_element = Some(state.selected_skill_element);
        }
        if ui
            .small_button(t("elem_debug.skills.reset_elem") /* Reset Profile */)
            .clicked()
        {
            cfg.projectiles.remove(&state.selected_skill_element);
            changed = true;
        }
    });

    ui.add_space(4.0);

    let elem = state.selected_skill_element;
    let mut prof = cfg.profile_for(elem);
    let mut prof_changed = false;

    egui::ScrollArea::vertical()
        .id_salt("elem_skills_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            draw_embedded_preview_section(
                ui,
                host,
                cfg,
                state,
                PreviewSubject::Projectile(elem),
                195.0,
                actions,
            );
            ui.add_space(4.0);

            egui::CollapsingHeader::new(
                RichText::new(t("elem_debug.skills.sec_projectile") /* Projectile Geometry, Motion & PBR Material */)
                    .strong(),
            )
            .id_salt("elem_skills_sec_proj")
            .default_open(true)
            .show(ui, |ui| {
                ui.push_id(elem, |ui| {
                egui::Grid::new("elem_skills_proj_grid")
                    .num_columns(2)
                    .spacing([10.0, 4.0])
                    .show(ui, |ui| {
                        ui.label(t("elem_debug.skills.shape") /* SDF Silhouette: */);
                        egui::ComboBox::from_id_salt("elem_skill_shape")
                            .selected_text(shape_label(prof.shape))
                            .width(140.0)
                            .show_ui(ui, |ui| {
                                for &s in &ProjectileShapeKind::ALL {
                                    if ui
                                        .selectable_value(&mut prof.shape, s, shape_label(s))
                                        .changed()
                                    {
                                        prof_changed = true;
                                    }
                                }
                            });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.motion") /* Flight Motion: */);
                        egui::ComboBox::from_id_salt("elem_skill_motion")
                            .selected_text(motion_label(prof.motion))
                            .width(140.0)
                            .show_ui(ui, |ui| {
                                for &m in &ProjectileMotionStyle::ALL {
                                    if ui
                                        .selectable_value(&mut prof.motion, m, motion_label(m))
                                        .changed()
                                    {
                                        prof_changed = true;
                                    }
                                }
                            });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.spread") /* Spread Pattern: */);
                        egui::ComboBox::from_id_salt("elem_skill_spread")
                            .selected_text(spread_label(prof.spread_pattern))
                            .width(140.0)
                            .show_ui(ui, |ui| {
                                for &sp in &ProjectileSpreadPattern::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut prof.spread_pattern,
                                            sp,
                                            spread_label(sp),
                                        )
                                        .changed()
                                    {
                                        prof_changed = true;
                                    }
                                }
                            });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.kinematics") /* Speed / Gravity / Spread: */);
                        ui.horizontal(|ui| {
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.speed_mul)
                                        .speed(0.05)
                                        .range(0.25..=3.0)
                                        .prefix("Spd "),
                                )
                                .changed();
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.gravity_mul)
                                        .speed(0.05)
                                        .range(0.0..=3.0)
                                        .prefix("Grav "),
                                )
                                .changed();
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.spread_mul)
                                        .speed(0.05)
                                        .range(0.1..=3.0)
                                        .prefix("Spr "),
                                )
                                .changed();
                        });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.lifetime") /* Lifetime (s): */);
                        prof_changed |= ui
                            .add(
                                egui::Slider::new(&mut prof.lifetime_sec, 0.4..=12.0).suffix(" s"),
                            )
                            .changed();
                        ui.end_row();

                        ui.label(t("elem_debug.skills.colors") /* Color / Alt Color / Noise: */);
                        ui.horizontal(|ui| {
                            let mut has_col = prof.color.is_some();
                            if ui.checkbox(&mut has_col, "").changed() {
                                prof.color = if has_col { Some(elem.color_rgb()) } else { None };
                                prof_changed = true;
                            }
                            if let Some(ref mut c) = prof.color {
                                if ui.color_edit_button_srgb(c).changed() {
                                    prof_changed = true;
                                }
                            }
                            let mut has_alt = prof.color_alt.is_some();
                            if ui
                                .checkbox(&mut has_alt, t("elem_debug.skills.alt") /* Alt */)
                                .changed()
                            {
                                prof.color_alt = if has_alt { Some([255, 255, 255]) } else { None };
                                prof_changed = true;
                            }
                            if let Some(ref mut ca) = prof.color_alt {
                                if ui.color_edit_button_srgb(ca).changed() {
                                    prof_changed = true;
                                }
                            }
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.color_noise)
                                        .speed(0.02)
                                        .range(0.0..=1.0)
                                        .prefix("Noise "),
                                )
                                .changed();
                        });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.emissive") /* Emissive / Opacity: */);
                        ui.horizontal(|ui| {
                            prof_changed |= ui
                                .add(
                                    egui::Slider::new(&mut prof.emissive_intensity, 0.0..=5.0)
                                        .prefix("Em "),
                                )
                                .changed();
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.opacity)
                                        .speed(0.02)
                                        .range(0.1..=1.0)
                                        .prefix("Op "),
                                )
                                .changed();
                        });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.pbr") /* Roughness / ClearCoat: */);
                        ui.horizontal(|ui| {
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.roughness)
                                        .speed(0.02)
                                        .range(0.02..=1.0)
                                        .prefix("Rgh "),
                                )
                                .changed();
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.clear_coat)
                                        .speed(0.02)
                                        .range(0.0..=1.0)
                                        .prefix("CC "),
                                )
                                .changed();
                        });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.footprint") /* Splat Footprint / Scale: */);
                        ui.horizontal(|ui| {
                            let cur_fp = prof
                                .footprint
                                .clone()
                                .unwrap_or_else(|| "soft_gaussian".to_string());
                            egui::ComboBox::from_id_salt("elem_skill_footprint")
                                .selected_text(cur_fp.as_str())
                                .width(112.0)
                                .show_ui(ui, |ui| {
                                    for &fp in FOOTPRINT_OPTIONS {
                                        if ui.selectable_label(cur_fp == fp, fp).clicked() {
                                            prof.footprint = Some(fp.into());
                                            prof_changed = true;
                                        }
                                    }
                                });
                            prof_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut prof.splat_scale)
                                        .speed(0.03)
                                        .range(0.5..=2.0)
                                        .prefix("Scale "),
                                )
                                .changed();
                        });
                        ui.end_row();
                    });
                });
            });

            if prof_changed {
                cfg.projectiles.insert(elem, prof);
                changed = true;
            }

            ui.add_space(4.0);

            egui::CollapsingHeader::new(
                RichText::new(t("elem_debug.skills.sec_dip") /* Brush Dip Absorption Stream Feedback */)
                    .strong(),
            )
            .id_salt("elem_skills_sec_dip")
            .default_open(true)
            .show(ui, |ui| {
                let dip = &mut cfg.dip_feedback;
                egui::Grid::new("elem_skills_dip_grid")
                    .num_columns(2)
                    .spacing([10.0, 4.0])
                    .show(ui, |ui| {
                        ui.label(t("common.enabled") /* Enabled */);
                        changed |= ui.checkbox(&mut dip.enabled, "").changed();
                        ui.end_row();

                        ui.label(t("elem_debug.skills.dip_orbs") /* Orb Count / Duration: */);
                        ui.horizontal(|ui| {
                            changed |= ui
                                .add(egui::DragValue::new(&mut dip.orb_count).range(1..=12))
                                .changed();
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut dip.duration_sec)
                                        .speed(0.02)
                                        .range(0.1..=1.2)
                                        .suffix(" s"),
                                )
                                .changed();
                        });
                        ui.end_row();

                        ui.label(t("elem_debug.skills.dip_radius_em") /* Orb Radius / Emissive: */);
                        ui.horizontal(|ui| {
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut dip.orb_radius)
                                        .speed(0.005)
                                        .range(0.03..=0.25)
                                        .suffix(" m"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut dip.emissive_intensity, 0.1..=4.0)
                                        .prefix("Em "),
                                )
                                .changed();
                        });
                        ui.end_row();
                    });
            });
        });

    changed
}

// ═══════════════════════════════════════════════════════════════════════════
// Tab 4: Interactive Scene Elements + Selected Entity Live GAS & Trait Editor
// ═══════════════════════════════════════════════════════════════════════════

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

    // Selected Entity Live Elemental & GAS Quick Editor
    if let Some(sel_id) = selected_entity {
        let sel_elem = world.get_comp::<ElementalComp>(sel_id).map(|e| (*e).clone());
        let sel_asc = world
            .get_comp::<AbilitySystemComp>(sel_id)
            .map(|a| a.inspect_snapshot());
        if sel_elem.is_some() || sel_asc.is_some() {
            let sel_name = world
                .get_comp::<Name>(sel_id)
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Entity#{}", sel_id.0));
            egui::Frame::NONE
                .fill(theme::BG_CARD)
                .stroke(Stroke::new(1.0_f32, theme::ACCENT_BLUE))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.push_id(sel_id, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(tf(
                                "elem_debug.entity.quick_edit",
                                &[("name", &sel_name)],
                            ) /* Live Edit: {name} */)
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                        );
                        ui.checkbox(
                            &mut state.persist_entity_to_edit,
                            t("elem_debug.entity.persist_edit") /* Sync to Edit */,
                        );
                    });

                    if let Some(mut ec) = sel_elem {
                        let mut ec_changed = false;
                        ui.horizontal_wrapped(|ui| {
                            ui.label(t("elem_debug.entity.primary") /* Primary: */);
                            egui::ComboBox::from_id_salt("elem_quick_primary")
                                .selected_text(elem_short_label(ec.primary))
                                .width(74.0)
                                .show_ui(ui, |ui| {
                                    for &e in &ElementType::ALL {
                                        if ui
                                            .selectable_label(ec.primary == e, elem_short_label(e))
                                            .clicked()
                                        {
                                            ec.set_primary_with_defaults(e);
                                            ec_changed = true;
                                        }
                                    }
                                });
                            ui.label(t("elem_debug.entity.secondary") /* Secondary: */);
                            egui::ComboBox::from_id_salt("elem_quick_secondary")
                                .selected_text(
                                    ec.secondary
                                        .map(elem_short_label)
                                        .unwrap_or(t("elem_debug.vfx.none") /* (None) */),
                                )
                                .width(74.0)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_value(
                                            &mut ec.secondary,
                                            None,
                                            t("elem_debug.vfx.none") /* (None) */,
                                        )
                                        .changed()
                                    {
                                        ec.secondary_remaining_sec = None;
                                        ec_changed = true;
                                    }
                                    for &e in &ElementType::ACTIVE {
                                        if ui
                                            .selectable_value(
                                                &mut ec.secondary,
                                                Some(e),
                                                elem_short_label(e),
                                            )
                                            .changed()
                                        {
                                            ec_changed = true;
                                        }
                                    }
                                });
                            ec_changed |= ui
                                .checkbox(
                                    &mut ec.solidified,
                                    t("elem_debug.badge.solid") /* Solid */,
                                )
                                .changed();
                            let mut is_light = ec.weight == WeightClass::Light;
                            if ui
                                .checkbox(&mut is_light, t("elem_debug.badge.light") /* Light */)
                                .changed()
                            {
                                ec.weight = if is_light {
                                    WeightClass::Light
                                } else {
                                    WeightClass::Heavy
                                };
                                ec_changed = true;
                            }
                            ec_changed |= ui
                                .checkbox(
                                    &mut ec.combustible,
                                    t("elem_debug.entity.combustible") /* Combustible */,
                                )
                                .changed();
                            ec_changed |= ui
                                .checkbox(
                                    &mut ec.conductive,
                                    t("elem_debug.entity.conductive") /* Conductive */,
                                )
                                .changed();
                        });
                        if ec_changed {
                            actions.patch_entity_elemental =
                                Some((sel_id, ec, state.persist_entity_to_edit));
                        }
                    }

                    if let Some(snap) = sel_asc {
                        ui.horizontal_wrapped(|ui| {
                            if let Some(&(_, hp)) = snap.attributes.get("Health") {
                                let max_hp = snap
                                    .attributes
                                    .get("MaxHealth")
                                    .map(|&(_, m)| m)
                                    .unwrap_or(100.0);
                                draw_small_tag(
                                    ui,
                                    &format!("HP {hp:.0}/{max_hp:.0}"),
                                    Color32::from_rgb(100, 232, 138),
                                );
                            }
                            if let Some(&(_, integ)) = snap.attributes.get("ElementIntegrity") {
                                draw_small_tag(
                                    ui,
                                    &format!("Integrity {integ:.0}%"),
                                    Color32::from_rgb(245, 194, 86),
                                );
                            }
                            if !snap.active_effects.is_empty() {
                                draw_small_tag(
                                    ui,
                                    &format!("GE ×{}", snap.active_effects.len()),
                                    Color32::from_rgb(132, 198, 255),
                                );
                            }
                            for (tag, cnt) in snap.active_tags.iter().take(6) {
                                draw_small_tag(
                                    ui,
                                    &format!("{tag}×{cnt}"),
                                    Color32::from_rgb(186, 160, 245),
                                );
                            }
                        });
                    }
                    });
                });
            ui.add_space(4.0);
        }
    }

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
                    let matches_elem = elem_opt
                        .as_ref()
                        .is_some_and(|e| e.primary == fe || e.secondary == Some(fe))
                        || brush_opt.as_ref().is_some_and(|b| b.dipped_element == fe);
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
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .clicked()
                            {
                                actions.select_entity = Some(id);
                            }

                            if let Some(ref e) = elem_opt {
                                draw_element_pill(ui, e.primary);
                                if let Some(sec) = e.secondary {
                                    ui.label(
                                        RichText::new("+").size(10.0).color(theme::TEXT_MUTED),
                                    );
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

// ═══════════════════════════════════════════════════════════════════════════
// Tab 5: Reaction Audit Log with Dispatched GAS & Presentation Trace Pills
// ═══════════════════════════════════════════════════════════════════════════

fn draw_reaction_log_tab(
    ui: &mut egui::Ui,
    host: ElementDebugHostView<'_>,
    state: &mut ElementDebugPanelState,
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
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(r, g, b, 64),
                    ))
                    .corner_radius(3.0)
                    .inner_margin(egui::Margin::symmetric(6, 4))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("#{} [{:.1}s]", rec.seq, rec.time_sec))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                            if rec.target_entity.0 != 0
                                && ui
                                    .add(
                                        egui::Label::new(
                                            RichText::new(&rec.target_name)
                                                .size(11.0)
                                                .strong()
                                                .color(theme::TEXT_PRIMARY),
                                        )
                                        .sense(egui::Sense::click()),
                                    )
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .clicked()
                            {
                                actions.select_entity = Some(rec.target_entity);
                            } else if rec.target_entity.0 == 0 {
                                ui.label(
                                    RichText::new(&rec.target_name)
                                        .size(11.0)
                                        .strong()
                                        .color(theme::TEXT_SECONDARY),
                                );
                            }
                            if rec.target_element != ElementType::Default
                                || rec.applied_element != ElementType::Default
                            {
                                draw_element_pill(ui, rec.target_element);
                                ui.label(RichText::new("+").size(10.0).color(theme::TEXT_MUTED));
                                draw_element_pill(ui, rec.applied_element);
                            }
                            ui.label(RichText::new("→").size(10.5).color(theme::TEXT_MUTED));
                            let reaction_btn = egui::Button::new(
                                RichText::new(reaction_short_label(rec.reaction))
                                    .size(11.0)
                                    .strong()
                                    .color(rcol),
                            )
                            .fill(Color32::from_rgba_unmultiplied(r, g, b, 34))
                            .stroke(Stroke::new(
                                1.0_f32,
                                Color32::from_rgba_unmultiplied(r, g, b, 130),
                            ))
                            .small();
                            if ui
                                .add(reaction_btn)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(
                                    t("elem_debug.log.click_edit") /* Click to open this reaction in GAS & FX Orchestrator */,
                                )
                                .clicked()
                            {
                                select_reaction(state, rec.reaction);
                                state.sub_tab = ElementDebugSubTab::Orchestrator;
                            }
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
                        if !rec.presentation_summary.is_empty() {
                            ui.label(
                                RichText::new(&rec.presentation_summary)
                                    .size(9.5)
                                    .color(Color32::from_rgb(130, 218, 255)),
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
            1.0_f32,
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 140),
        ))
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(
                    RichText::new(elem_short_label(elem))
                        .size(10.5)
                        .strong()
                        .color(col),
                )
                .selectable(false),
            );
        });
}

fn draw_small_tag(ui: &mut egui::Ui, text: &str, col: Color32) {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28))
        .corner_radius(2.0)
        .inner_margin(egui::Margin::symmetric(4, 1))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(RichText::new(text).size(9.5).color(col))
                    .wrap_mode(egui::TextWrapMode::Extend)
                    .selectable(false),
            );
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
                painter.line_segment([p0, p1], Stroke::new(2.4_f32, wind_col));
                let d2 = (p1 - p0).normalized();
                let n2 = Vec2::new(-d2.y, d2.x);
                let head_a = p1 - d2 * 9.0 + n2 * 5.0;
                let head_b = p1 - d2 * 9.0 - n2 * 5.0;
                painter.line_segment([p1, head_a], Stroke::new(2.2_f32, wind_col));
                painter.line_segment([p1, head_b], Stroke::new(2.2_f32, wind_col));
            }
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
                let pt =
                    pos + Vec3::new(ang.cos() * elem.wind_radius, 0.08, ang.sin() * elem.wind_radius);
                let cur = proj.project(pt);
                if let (Some(a), Some(b)) = (prev, cur) {
                    painter.line_segment([a, b], Stroke::new(1.1_f32, ring_col));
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
                let bg_rect = Rect::from_center_size(sp, galley.size() + Vec2::new(10.0, 4.0));
                painter.rect_filled(
                    bg_rect,
                    3.0,
                    Color32::from_rgba_unmultiplied(16, 20, 28, if is_sel { 225 } else { 175 }),
                );
                painter.rect_stroke(
                    bg_rect,
                    3.0,
                    Stroke::new(
                        if is_sel { 1.5_f32 } else { 1.0_f32 },
                        Color32::from_rgba_unmultiplied(
                            col.r(),
                            col.g(),
                            col.b(),
                            if is_sel { 230 } else { 140 },
                        ),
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
        painter.rect_stroke(bg, 4.0, Stroke::new(1.5_f32, col), egui::StrokeKind::Inside);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element_preview::draw_element_preview_floating_window_with_view;
    use egui_dock::{DockArea, DockState, TabViewer};
    use engine_ecs::world::{GameWorld, SceneMeta};
    use engine_element::ElementalRuntimeState;
    use engine_vfx::VfxSimulator;
    use std::sync::Arc;

    struct DockElementViewer {
        world: GameWorld,
        cfg: ElementSkillConfig,
        runtime: ElementalRuntimeState,
        vfx: VfxSimulator,
        state: ElementDebugPanelState,
        actions: ElementDebugActions,
    }

    impl DockElementViewer {
        fn new() -> Self {
            let reg = Arc::new(engine_ecs::registry::ComponentRegistry::with_core_components());
            Self {
                world: GameWorld::with_registry(SceneMeta::default(), reg),
                cfg: ElementSkillConfig::default(),
                runtime: ElementalRuntimeState::new(),
                vfx: VfxSimulator::default(),
                state: ElementDebugPanelState::default(),
                actions: ElementDebugActions::default(),
            }
        }
    }

    impl TabViewer for DockElementViewer {
        type Tab = usize;

        fn title(&mut self, _tab: &mut Self::Tab) -> egui::WidgetText {
            "ElementDebugger".into()
        }

        fn ui(&mut self, ui: &mut egui::Ui, _tab: &mut Self::Tab) {
            let view = ElementDebugHostView {
                is_playing: false,
                world: &self.world,
                skill_config: &self.cfg,
                skill_config_dirty: false,
                element_runtime: &self.runtime,
                vfx: &self.vfx,
                vfs: None,
            };
            let mut actions = ElementDebugActions::default();
            draw_element_debugger_panel_with_view(ui, view, &mut self.state, None, &mut actions);
            if let Some(next_cfg) = actions.update_skill_config.take() {
                self.cfg = next_cfg;
            }
            self.actions = actions;
        }

        fn scroll_bars(&self, _tab: &Self::Tab) -> [bool; 2] {
            [false, false]
        }
    }

    fn run_frame(
        ctx: &egui::Context,
        dock: &mut DockState<usize>,
        viewer: &mut DockElementViewer,
        screen: Rect,
        events: Vec<egui::Event>,
    ) {
        let raw = egui::RawInput {
            screen_rect: Some(screen),
            events,
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            DockArea::new(dock).show(ctx, viewer);
            let pview = ElementPreviewHostView {
                vfx: &viewer.vfx,
                vfs: None,
            };
            let cfg_snap = viewer.cfg.clone();
            let mut win_actions = ElementDebugActions::default();
            draw_element_preview_floating_window_with_view(
                ctx,
                pview,
                &cfg_snap,
                &mut viewer.state,
                &mut win_actions,
            );
        });
    }

    fn click_pos(
        ctx: &egui::Context,
        dock: &mut DockState<usize>,
        viewer: &mut DockElementViewer,
        screen: Rect,
        pos: Pos2,
    ) {
        run_frame(ctx, dock, viewer, screen, vec![egui::Event::PointerMoved(pos)]);
        run_frame(
            ctx,
            dock,
            viewer,
            screen,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        run_frame(
            ctx,
            dock,
            viewer,
            screen,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        // One extra settle frame so preview syncs immediately to the newly selected subject
        run_frame(ctx, dock, viewer, screen, vec![egui::Event::PointerMoved(pos)]);
    }

    fn find_widget_rect_by_text(
        ctx: &egui::Context,
        dock: &mut DockState<usize>,
        viewer: &mut DockElementViewer,
        screen: Rect,
        needle: &str,
    ) -> Option<Rect> {
        let raw = egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        };
        let out = ctx.run(raw, |ctx| {
            DockArea::new(dock).show(ctx, viewer);
            let pview = ElementPreviewHostView {
                vfx: &viewer.vfx,
                vfs: None,
            };
            let cfg_snap = viewer.cfg.clone();
            let mut win_actions = ElementDebugActions::default();
            draw_element_preview_floating_window_with_view(
                ctx,
                pview,
                &cfg_snap,
                &mut viewer.state,
                &mut win_actions,
            );
        });
        for clipped in &out.shapes {
            if let egui::Shape::Text(ts) = &clipped.shape {
                if ts.galley.text() == needle {
                    return Some(Rect::from_min_size(ts.pos, ts.galley.size()));
                }
            }
        }
        None
    }

    #[test]
    fn wide_dock_clicking_card_body_and_tags_switches_reactions_and_preview() {
        let ctx = egui::Context::default();
        let mut dock = DockState::new(vec![0usize]);
        let mut viewer = DockElementViewer::new();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1040.0, 760.0));

        for _ in 0..3 {
            run_frame(&ctx, &mut dock, &mut viewer, screen, Vec::new());
        }
        assert_eq!(viewer.state.selected_reaction, ReactionKind::Explode);

        // Click FAR TO THE RIGHT of the label AND lower on the tag strip inside each visible reaction card!
        // Previously, clicking outside the tiny 24x14 text glyph failed completely.
        for &target_kind in &[
            ReactionKind::BurnLevel1,
            ReactionKind::BurnLevel2,
            ReactionKind::Diffuse,
            ReactionKind::Conduct,
            ReactionKind::Evaporate,
            ReactionKind::Extinguish,
            ReactionKind::Frost,
            ReactionKind::Freeze,
            ReactionKind::Liquefy,
        ] {
            let lbl_rect = find_widget_rect_by_text(
                &ctx,
                &mut dock,
                &mut viewer,
                screen,
                reaction_short_label(target_kind),
            )
            .unwrap_or_else(|| panic!("label for {target_kind:?} must be visible in wide dock"));

            // Offset +75px right (empty card area) and +16px down (over the GAS/VFX tag row!)
            let card_body_pt = Pos2::new(lbl_rect.left() + 75.0, lbl_rect.top() + 16.0);
            viewer.state.req_tag_draft = "Stale.Draft".into();
            click_pos(&ctx, &mut dock, &mut viewer, screen, card_body_pt);

            assert_eq!(
                viewer.state.selected_reaction, target_kind,
                "Clicking card body/tags at {card_body_pt:?} must select {target_kind:?}"
            );
            assert_eq!(
                viewer.state.preview.subject,
                PreviewSubject::Reaction(target_kind),
                "Embedded 3D preview must immediately sync to {target_kind:?}"
            );
            assert!(
                viewer.state.req_tag_draft.is_empty(),
                "Switching reactions must clear stale tag drafts"
            );
        }

        // Also verify clicking the non-overlapping checkbox on the left toggles `enabled`
        // WITHOUT breaking selection!
        let conduct_lbl = find_widget_rect_by_text(
            &ctx,
            &mut dock,
            &mut viewer,
            screen,
            reaction_short_label(ReactionKind::Conduct),
        )
        .expect("Conduct label visible");
        let cb_pt = Pos2::new((conduct_lbl.left() - 20.0).max(12.0), conduct_lbl.center().y);
        assert!(viewer.cfg.reaction_spec(ReactionKind::Conduct).enabled);
        click_pos(&ctx, &mut dock, &mut viewer, screen, cb_pt);
        assert!(
            !viewer.cfg.reaction_spec(ReactionKind::Conduct).enabled,
            "Clicking checkbox at {cb_pt:?} must toggle reaction enabled state"
        );
    }

    #[test]
    fn narrow_inspector_dock_switches_all_13_reactions_via_pills_and_arrows() {
        let ctx = egui::Context::default();
        let mut dock = DockState::new(vec![0usize]);
        let mut viewer = DockElementViewer::new();
        // Default right-side Inspector pane width (~360px)
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 720.0));

        for _ in 0..3 {
            run_frame(&ctx, &mut dock, &mut viewer, screen, Vec::new());
        }
        assert_eq!(viewer.state.selected_reaction, ReactionKind::Explode);

        // Click compact pills across the full 13-reaction list!
        for &target_kind in &[
            ReactionKind::Conduct,
            ReactionKind::Evaporate,
            ReactionKind::Frost,
            ReactionKind::LiquefyAndExtinguish,
            ReactionKind::Flourish,
            ReactionKind::Sow,
            ReactionKind::Diffuse,
        ] {
            let pill_rect = find_widget_rect_by_text(
                &ctx,
                &mut dock,
                &mut viewer,
                screen,
                reaction_short_label(target_kind),
            )
            .unwrap_or_else(|| panic!("compact pill for {target_kind:?} must be visible in narrow dock"));
            assert!(
                pill_rect.max.x <= screen.max.x,
                "compact pill for {target_kind:?} must not overflow narrow dock right edge: {pill_rect:?}"
            );
            click_pos(&ctx, &mut dock, &mut viewer, screen, pill_rect.center());
            assert_eq!(viewer.state.selected_reaction, target_kind);
            assert_eq!(
                viewer.state.preview.subject,
                PreviewSubject::Reaction(target_kind)
            );
        }

        // Click `▶` arrow button to advance cleanly from Diffuse -> Conduct
        let next_rect = find_widget_rect_by_text(&ctx, &mut dock, &mut viewer, screen, "▶")
            .expect("next reaction button visible in narrow dock");
        click_pos(&ctx, &mut dock, &mut viewer, screen, next_rect.center());
        assert_eq!(viewer.state.selected_reaction, ReactionKind::Conduct);
    }

    #[test]
    fn floating_preview_window_cycles_all_13_reactions_cleanly() {
        let ctx = egui::Context::default();
        let mut dock = DockState::new(vec![0usize]);
        let mut viewer = DockElementViewer::new();
        viewer.state.preview.popout_open = true;
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1100.0, 760.0));

        for _ in 0..3 {
            run_frame(&ctx, &mut dock, &mut viewer, screen, Vec::new());
        }

        let mut seen = Vec::new();
        seen.push(viewer.state.selected_reaction);
        // `▶` is placed BEFORE the ComboBox so rapid clicking NEVER shifts under the cursor!
        let fixed_next_rect = find_widget_rect_by_text(&ctx, &mut dock, &mut viewer, screen, "▶")
            .expect("floating preview window next button must be visible");
        for step in 1..ReactionKind::ACTIVE.len() {
            let before = viewer.state.selected_reaction;
            click_pos(&ctx, &mut dock, &mut viewer, screen, fixed_next_rect.center());
            let cur_next_rect = find_widget_rect_by_text(&ctx, &mut dock, &mut viewer, screen, "▶");
            assert_eq!(
                cur_next_rect,
                Some(fixed_next_rect),
                "step {step}: next button shifted from {fixed_next_rect:?} to {cur_next_rect:?}"
            );
            assert_ne!(
                viewer.state.selected_reaction, before,
                "step {step} stayed stuck on {before:?} while clicking fixed next button at {fixed_next_rect:?}"
            );
            seen.push(viewer.state.selected_reaction);
            assert_eq!(
                viewer.state.preview.subject,
                PreviewSubject::Reaction(viewer.state.selected_reaction)
            );
        }
        assert_eq!(seen.as_slice(), &ReactionKind::ACTIVE);
    }

    #[test]
    fn matrix_tab_click_switches_selected_reaction() {
        let ctx = egui::Context::default();
        let mut dock = DockState::new(vec![0usize]);
        let mut viewer = DockElementViewer::new();
        viewer.state.sub_tab = ElementDebugSubTab::Matrix;
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 620.0));

        for _ in 0..3 {
            run_frame(&ctx, &mut dock, &mut viewer, screen, Vec::new());
        }

        let cell_rect = find_widget_rect_by_text(
            &ctx,
            &mut dock,
            &mut viewer,
            screen,
            reaction_short_label(ReactionKind::Conduct),
        )
        .expect("Conduct cell must be visible in Matrix tab");
        click_pos(&ctx, &mut dock, &mut viewer, screen, cell_rect.center());
        assert_eq!(viewer.state.selected_reaction, ReactionKind::Conduct);
    }

    #[test]
    fn preview_button_never_starts_play_or_mutates_scene_and_defaults_to_rendered_view() {
        let ctx = egui::Context::default();
        let mut dock = DockState::new(vec![0usize]);
        let mut viewer = DockElementViewer::new();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1040.0, 760.0));

        assert_eq!(
            viewer.state.preview.view_mode,
            crate::element_preview::PreviewViewMode::Rendered
        );

        for _ in 0..3 {
            run_frame(&ctx, &mut dock, &mut viewer, screen, Vec::new());
        }
        let initial_entities = viewer.world.entity_count();

        let btn_rect = find_widget_rect_by_text(
            &ctx,
            &mut dock,
            &mut viewer,
            screen,
            t("elem_debug.orch.preview_btn"),
        )
        .expect("Preview FX & GAS button must be visible");
        click_pos(&ctx, &mut dock, &mut viewer, screen, btn_rect.center());

        assert!(
            !viewer.actions.start_play,
            "Clicking Preview FX & GAS must NEVER silently enter Play mode on the main scene"
        );
        assert!(
            viewer.actions.preview_reaction.is_none(),
            "Clicking Preview FX & GAS in Edit mode must NOT dispatch live main-scene preview_reaction"
        );
        assert_eq!(
            viewer.world.entity_count(),
            initial_entities,
            "Main scene entity count must remain untouched after previewing"
        );

        // Toggle view mode directly to AbstractLogic and verify clean rendering
        viewer.state.preview.view_mode = viewer.state.preview.view_mode.toggle();
        assert_eq!(
            viewer.state.preview.view_mode,
            crate::element_preview::PreviewViewMode::AbstractLogic
        );
        run_frame(&ctx, &mut dock, &mut viewer, screen, Vec::new());
    }
}
