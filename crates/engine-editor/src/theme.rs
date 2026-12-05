//! Unreal Engine 5 Dark Slate visual theme & `egui_dock` styling for SplaX Studio.

use egui::{Color32, CornerRadius, Margin, Stroke, Style, Visuals};

// ── UE5 Dark Slate Layered Surface Palette ────────────────────────────────────
pub const BG_VOID: Color32 = Color32::from_rgb(13, 15, 19);
pub const BG_WINDOW: Color32 = Color32::from_rgb(19, 21, 26);
pub const BG_PANEL: Color32 = Color32::from_rgb(24, 27, 33);
pub const BG_CARD: Color32 = Color32::from_rgb(31, 35, 43);
pub const BG_HEADER: Color32 = Color32::from_rgb(38, 43, 52);
pub const BG_INPUT: Color32 = Color32::from_rgb(16, 18, 23);
pub const BG_HOVER: Color32 = Color32::from_rgb(46, 52, 64);

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(44, 50, 60);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(66, 75, 90);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(228, 232, 240);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(165, 174, 190);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(118, 127, 142);

// ── Semantic Accents (UE5 Cobalt Blue, PIE Green, XYZ Axes, Asset Types) ──────
pub const ACCENT_BLUE: Color32 = Color32::from_rgb(45, 127, 249);
pub const ACCENT_BLUE_DIM: Color32 = Color32::from_rgb(32, 74, 138);
pub const PLAY_GREEN: Color32 = Color32::from_rgb(46, 178, 86);
pub const PAUSE_AMBER: Color32 = Color32::from_rgb(235, 178, 52);
pub const WARN_YELLOW: Color32 = Color32::from_rgb(238, 192, 68);
pub const ERROR_RED: Color32 = Color32::from_rgb(232, 82, 82);

pub const AXIS_X: Color32 = Color32::from_rgb(218, 66, 66);
pub const AXIS_Y: Color32 = Color32::from_rgb(72, 190, 102);
pub const AXIS_Z: Color32 = Color32::from_rgb(64, 138, 240);

// ── UE5 Asset & Component Category Color Strips ───────────────────────────────
pub const CAT_SCENE: Color32 = Color32::from_rgb(59, 130, 246);
pub const CAT_PREFAB: Color32 = Color32::from_rgb(20, 184, 166);
pub const CAT_SCRIPT: Color32 = Color32::from_rgb(168, 85, 247);
pub const CAT_MESH: Color32 = Color32::from_rgb(249, 115, 22);
pub const CAT_IMAGE: Color32 = Color32::from_rgb(56, 189, 248);
pub const CAT_VFX: Color32 = Color32::from_rgb(234, 179, 8);
pub const CAT_SEQUENCE: Color32 = Color32::from_rgb(236, 72, 153);
pub const CAT_AUDIO: Color32 = Color32::from_rgb(34, 197, 94);
pub const CAT_INPUT: Color32 = Color32::from_rgb(6, 182, 212);
pub const CAT_LIGHT: Color32 = Color32::from_rgb(250, 204, 21);
pub const CAT_PHYSICS: Color32 = Color32::from_rgb(96, 165, 250);
pub const CAT_TERRAIN: Color32 = Color32::from_rgb(132, 204, 22);
pub const CAT_GAMEPLAY: Color32 = Color32::from_rgb(244, 114, 182);
pub const CAT_DOC: Color32 = Color32::from_rgb(96, 200, 180);
pub const CAT_DATA: Color32 = Color32::from_rgb(148, 163, 184);

/// Install the UE5 Dark Slate theme onto `egui::Context`.
pub fn apply_ue5_theme(ctx: &egui::Context) {
    let mut style = Style::default();
    let mut v = Visuals::dark();

    v.dark_mode = true;
    v.override_text_color = Some(TEXT_PRIMARY);
    v.window_fill = BG_PANEL;
    v.panel_fill = BG_PANEL;
    v.faint_bg_color = BG_CARD;
    v.extreme_bg_color = BG_INPUT;
    v.code_bg_color = BG_INPUT;
    v.warn_fg_color = WARN_YELLOW;
    v.error_fg_color = ERROR_RED;
    v.hyperlink_color = ACCENT_BLUE;

    v.window_corner_radius = CornerRadius::same(4);
    v.window_stroke = Stroke::new(1.0, BORDER_STRONG);
    v.menu_corner_radius = CornerRadius::same(4);

    v.selection.bg_fill = ACCENT_BLUE_DIM;
    v.selection.stroke = Stroke::new(1.0, ACCENT_BLUE);

    // Non-interactive surfaces (labels, frames, separators)
    v.widgets.noninteractive.bg_fill = BG_PANEL;
    v.widgets.noninteractive.weak_bg_fill = BG_CARD;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(3);

    // Inactive interactive widgets (buttons, combos, drag values)
    v.widgets.inactive.bg_fill = BG_CARD;
    v.widgets.inactive.weak_bg_fill = BG_CARD;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CornerRadius::same(3);

    // Hovered widgets
    v.widgets.hovered.bg_fill = BG_HOVER;
    v.widgets.hovered.weak_bg_fill = BG_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.hovered.corner_radius = CornerRadius::same(3);
    v.widgets.hovered.expansion = 0.0;

    // Active / pressed widgets
    v.widgets.active.bg_fill = ACCENT_BLUE_DIM;
    v.widgets.active.weak_bg_fill = ACCENT_BLUE_DIM;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    v.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.active.corner_radius = CornerRadius::same(3);
    v.widgets.active.expansion = 0.0;

    // Open menu/combo headers
    v.widgets.open.bg_fill = BG_HEADER;
    v.widgets.open.weak_bg_fill = BG_HEADER;
    v.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    v.widgets.open.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.open.corner_radius = CornerRadius::same(3);

    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = egui::vec2(7.0, 3.0);
    style.spacing.window_margin = Margin::same(8);
    style.spacing.indent = 14.0;
    style.spacing.slider_width = 110.0;
    style.spacing.combo_width = 128.0;
    style.spacing.scroll.bar_width = 7.0;

    ctx.set_style(style);
}

/// Build an Unreal Engine 5 Slate-inspired `egui_dock::Style` with crisp tab chrome and blue active accents.
pub fn ue5_dock_style(egui_style: &Style) -> egui_dock::Style {
    let mut ds = egui_dock::Style::from_egui(egui_style);
    ds.dock_area_padding = Some(Margin::same(2));
    ds.main_surface_border_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    ds.separator.width = 2.0;
    ds.separator.color_idle = BG_VOID;
    ds.separator.color_hovered = ACCENT_BLUE;
    ds.separator.color_dragged = ACCENT_BLUE;

    ds.tab_bar.bg_fill = BG_WINDOW;
    ds.tab_bar.height = 26.0;
    ds.tab_bar.hline_color = BORDER_SUBTLE;
    ds.tab_bar.corner_radius = CornerRadius::ZERO;

    ds.tab.tab_body.bg_fill = BG_PANEL;
    ds.tab.tab_body.stroke = Stroke::NONE;
    ds.tab.tab_body.inner_margin = Margin::same(6);

    ds.tab.inactive.bg_fill = BG_WINDOW;
    ds.tab.inactive.text_color = TEXT_SECONDARY;
    ds.tab.inactive.outline_color = BORDER_SUBTLE;

    ds.tab.hovered.bg_fill = BG_CARD;
    ds.tab.hovered.text_color = TEXT_PRIMARY;
    ds.tab.hovered.outline_color = BORDER_STRONG;

    ds.tab.active.bg_fill = BG_PANEL;
    ds.tab.active.text_color = Color32::WHITE;
    ds.tab.active.outline_color = BORDER_SUBTLE;

    ds.tab.focused.bg_fill = BG_PANEL;
    ds.tab.focused.text_color = Color32::WHITE;
    ds.tab.focused.outline_color = ACCENT_BLUE;

    ds.tab.hline_below_active_tab_name = false;
    ds.tab.minimum_width = Some(64.0);
    ds
}
