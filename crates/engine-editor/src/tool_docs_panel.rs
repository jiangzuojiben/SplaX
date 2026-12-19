//! Illustrated In-Editor Tool Guide & Detailed Parameter Reference (`ToolDocsWindow`).
//!
//! Right-click ANY dock tab in SplaX Studio (or open `Help -> Tool Guide & Parameter Manual`)
//! to jump straight to that tool's illustrated documentation page featuring:
//! 1. Purpose overview & step-by-step workflow
//! 2. Custom vector schematic diagram drawn with `egui::Painter`
//! 3. Complete parameter reference table (name, type/range, default, behavior & tuning tips)
//! 4. Keyboard shortcuts & best practices

use crate::i18n::{UiLanguage, current_language, t, tf};
use crate::layout::EditorTab;
use crate::theme;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Stroke, pos2, vec2};

/// Persistent UI state for the floating Illustrated Tool Documentation window.
#[derive(Clone, Debug)]
pub struct ToolDocsState {
    pub open: bool,
    pub selected_tab: EditorTab,
    pub search: String,
    pub category_filter: Option<ToolDocCategory>,
}

impl Default for ToolDocsState {
    fn default() -> Self {
        Self {
            open: false,
            selected_tab: EditorTab::Viewport,
            search: String::new(),
            category_filter: None,
        }
    }
}

impl ToolDocsState {
    pub fn open_for_tab(&mut self, tab: EditorTab) {
        self.selected_tab = tab;
        self.open = true;
        self.search.clear();
        self.category_filter = None;
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ToolDocCategory {
    ViewportAndScene,
    LookDevAndRender,
    GameplayAndSim,
    AnimAudioInput,
    AssetsAndDiagnostics,
}

impl ToolDocCategory {
    pub const ALL: [Self; 5] = [
        Self::ViewportAndScene,
        Self::LookDevAndRender,
        Self::GameplayAndSim,
        Self::AnimAudioInput,
        Self::AssetsAndDiagnostics,
    ];

    pub fn label(self, zh: bool) -> &'static str {
        match (self, zh) {
            (Self::ViewportAndScene, true) => "视口与场景编排",
            (Self::ViewportAndScene, false) => "Viewport & Scene",
            (Self::LookDevAndRender, true) => "材质、光照与画质",
            (Self::LookDevAndRender, false) => "LookDev & Render",
            (Self::GameplayAndSim, true) => "玩法、元素、物理与3C",
            (Self::GameplayAndSim, false) => "Gameplay & Physics",
            (Self::AnimAudioInput, true) => "动画、过场、音频与输入",
            (Self::AnimAudioInput, false) => "Anim, Audio & Input",
            (Self::AssetsAndDiagnostics, true) => "资产与调试诊断",
            (Self::AssetsAndDiagnostics, false) => "Assets & Diagnostics",
        }
    }

    pub fn accent(self) -> Color32 {
        match self {
            Self::ViewportAndScene => Color32::from_rgb(86, 174, 255),
            Self::LookDevAndRender => Color32::from_rgb(255, 186, 86),
            Self::GameplayAndSim => Color32::from_rgb(104, 232, 152),
            Self::AnimAudioInput => Color32::from_rgb(212, 146, 255),
            Self::AssetsAndDiagnostics => Color32::from_rgb(255, 130, 142),
        }
    }
}

pub struct ParamDoc {
    pub name_zh: &'static str,
    pub name_en: &'static str,
    pub range: &'static str,
    pub default_val: &'static str,
    pub desc_zh: &'static str,
    pub desc_en: &'static str,
}

pub struct ToolDocSpec {
    pub tab: EditorTab,
    pub category: ToolDocCategory,
    pub title_zh: &'static str,
    pub title_en: &'static str,
    pub tagline_zh: &'static str,
    pub tagline_en: &'static str,
    pub overview_zh: &'static str,
    pub overview_en: &'static str,
    pub diagram_caption_zh: &'static str,
    pub diagram_caption_en: &'static str,
    pub workflow_zh: &'static [&'static str],
    pub workflow_en: &'static [&'static str],
    pub params: &'static [ParamDoc],
    pub tips_zh: &'static [&'static str],
    pub tips_en: &'static [&'static str],
}

/// Complete illustrated documentation registry for all Studio tools.
pub fn tool_doc_for(tab: EditorTab) -> &'static ToolDocSpec {
    ALL_TOOL_DOCS
        .iter()
        .find(|d| d.tab == tab)
        .unwrap_or(&ALL_TOOL_DOCS[0])
}

/// Draw the floating Illustrated Tool Guide & Parameter Reference window.
/// Returns `Some(tab)` if the user clicks "Focus / Open Panel" for the currently viewed tool.
pub fn draw_tool_docs_window(ctx: &egui::Context, state: &mut ToolDocsState) -> Option<EditorTab> {
    if !state.open {
        return None;
    }

    let is_zh = current_language() == UiLanguage::ZhCn;
    let mut open = state.open;
    let mut focus_panel: Option<EditorTab> = None;

    egui::Window::new(t("tool_docs.window_title") /* SplaX Studio Tool Guide & Parameter Reference */)
        .id(egui::Id::new("splax_tool_docs_window"))
        .open(&mut open)
        .resizable(true)
        .collapsible(true)
        .default_pos(pos2(90.0, 64.0))
        .default_size(vec2(920.0, 620.0))
        .min_size(vec2(620.0, 420.0))
        .show(ctx, |ui| {
            let avail = ui.available_size();
            let sidebar_w = (avail.x * 0.25).clamp(190.0, 240.0);
            let body_w = (avail.x - sidebar_w - 14.0).max(360.0);

            ui.horizontal_top(|ui| {
                // ── Left Navigation Sidebar ──
                ui.allocate_ui_with_layout(
                    vec2(sidebar_w, avail.y),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut state.search)
                                .desired_width(sidebar_w - 8.0)
                                .hint_text(t("tool_docs.search_hint") /* Search tools or parameters... */),
                        );
                        ui.add_space(4.0);

                        // Category filter pills
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                            if ui
                                .selectable_label(
                                    state.category_filter.is_none(),
                                    RichText::new(t("tool_docs.cat_all") /* All */).size(10.0),
                                )
                                .clicked()
                            {
                                state.category_filter = None;
                            }
                            for cat in ToolDocCategory::ALL {
                                let short = match (cat, is_zh) {
                                    (ToolDocCategory::ViewportAndScene, true) => "视口场景",
                                    (ToolDocCategory::ViewportAndScene, false) => "Scene",
                                    (ToolDocCategory::LookDevAndRender, true) => "光照画质",
                                    (ToolDocCategory::LookDevAndRender, false) => "Render",
                                    (ToolDocCategory::GameplayAndSim, true) => "玩法物理",
                                    (ToolDocCategory::GameplayAndSim, false) => "Play",
                                    (ToolDocCategory::AnimAudioInput, true) => "动画音频",
                                    (ToolDocCategory::AnimAudioInput, false) => "Audio",
                                    (ToolDocCategory::AssetsAndDiagnostics, true) => "资产诊断",
                                    (ToolDocCategory::AssetsAndDiagnostics, false) => "Diag",
                                };
                                if ui
                                    .selectable_label(
                                        state.category_filter == Some(cat),
                                        RichText::new(short).size(10.0),
                                    )
                                    .clicked()
                                {
                                    state.category_filter = Some(cat);
                                }
                            }
                        });
                        ui.separator();

                        let needle = state.search.trim().to_ascii_lowercase();
                        egui::ScrollArea::vertical()
                            .id_salt("tool_docs_sidebar_scroll")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                for cat in ToolDocCategory::ALL {
                                    if state.category_filter.is_some()
                                        && state.category_filter != Some(cat)
                                    {
                                        continue;
                                    }
                                    let items: Vec<&ToolDocSpec> = ALL_TOOL_DOCS
                                        .iter()
                                        .filter(|d| d.category == cat && doc_matches(d, &needle))
                                        .collect();
                                    if items.is_empty() {
                                        continue;
                                    }
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(cat.label(is_zh))
                                            .size(10.5)
                                            .strong()
                                            .color(cat.accent()),
                                    );
                                    for doc in items {
                                        let is_sel = state.selected_tab == doc.tab;
                                        let label = if is_zh { doc.title_zh } else { doc.title_en };
                                        let btn = egui::Button::new(
                                            RichText::new(label)
                                                .size(11.5)
                                                .color(if is_sel {
                                                    Color32::WHITE
                                                } else {
                                                    theme::TEXT_PRIMARY
                                                }),
                                        )
                                        .fill(if is_sel {
                                            Color32::from_rgba_unmultiplied(
                                                cat.accent().r(),
                                                cat.accent().g(),
                                                cat.accent().b(),
                                                56,
                                            )
                                        } else {
                                            Color32::TRANSPARENT
                                        })
                                        .stroke(if is_sel {
                                            Stroke::new(1.0, cat.accent())
                                        } else {
                                            Stroke::NONE
                                        })
                                        .min_size(vec2(sidebar_w - 14.0, 22.0));
                                        if ui.add(btn).clicked() {
                                            state.selected_tab = doc.tab;
                                        }
                                    }
                                }
                            });
                    },
                );

                ui.separator();

                // ── Right Illustrated Documentation Reader ──
                ui.allocate_ui_with_layout(
                    vec2(body_w, avail.y),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        let doc = tool_doc_for(state.selected_tab);
                        let accent = doc.category.accent();

                        // Header Card
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(
                                accent.r(),
                                accent.g(),
                                accent.b(),
                                24,
                            ))
                            .stroke(Stroke::new(
                                1.0,
                                Color32::from_rgba_unmultiplied(
                                    accent.r(),
                                    accent.g(),
                                    accent.b(),
                                    110,
                                ),
                            ))
                            .corner_radius(5.0)
                            .inner_margin(egui::Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(if is_zh {
                                            format!("{}  ({})", doc.title_zh, doc.title_en)
                                        } else {
                                            format!("{}  ({})", doc.title_en, doc.title_zh)
                                        })
                                        .size(15.5)
                                        .strong()
                                        .color(Color32::WHITE),
                                    );
                                    ui.label(
                                        RichText::new(format!("[{}]", doc.category.label(is_zh)))
                                            .size(10.5)
                                            .color(accent),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .small_button(
                                                    t("tool_docs.focus_panel") /* Open / Focus Panel */,
                                                )
                                                .clicked()
                                            {
                                                focus_panel = Some(doc.tab);
                                            }
                                        },
                                    );
                                });
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(if is_zh { doc.tagline_zh } else { doc.tagline_en })
                                        .size(11.5)
                                        .color(theme::TEXT_SECONDARY),
                                );
                            });

                        ui.add_space(6.0);

                        egui::ScrollArea::vertical()
                            .id_salt(("tool_docs_body_scroll", doc.tab))
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                // 1. Overview
                                ui.label(
                                    RichText::new(t("tool_docs.sec_overview") /* 1. Overview & Workflow */)
                                        .size(12.5)
                                        .strong()
                                        .color(accent),
                                );
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(if is_zh {
                                        doc.overview_zh
                                    } else {
                                        doc.overview_en
                                    })
                                    .size(11.5)
                                    .color(theme::TEXT_PRIMARY),
                                );
                                ui.add_space(4.0);
                                let wf = if is_zh { doc.workflow_zh } else { doc.workflow_en };
                                for (i, step) in wf.iter().enumerate() {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(format!("{}.", i + 1))
                                                .size(11.0)
                                                .strong()
                                                .color(accent),
                                        );
                                        ui.label(
                                            RichText::new(*step)
                                                .size(11.0)
                                                .color(theme::TEXT_SECONDARY),
                                        );
                                    });
                                }

                                ui.add_space(8.0);

                                // 2. Custom Illustrated Vector Schematic
                                ui.label(
                                    RichText::new(
                                        t("tool_docs.sec_diagram") /* 2. Architecture & Visual Schematic */,
                                    )
                                    .size(12.5)
                                    .strong()
                                    .color(accent),
                                );
                                ui.add_space(3.0);
                                let diag_w = (ui.available_width() - 8.0).clamp(280.0, 760.0);
                                let (diag_rect, _) =
                                    ui.allocate_exact_size(vec2(diag_w, 138.0), egui::Sense::hover());
                                paint_tool_schematic(&ui.painter_at(diag_rect), diag_rect, doc.tab, accent, is_zh);
                                ui.label(
                                    RichText::new(if is_zh {
                                        doc.diagram_caption_zh
                                    } else {
                                        doc.diagram_caption_en
                                    })
                                    .size(10.0)
                                    .italics()
                                    .color(theme::TEXT_MUTED),
                                );

                                ui.add_space(8.0);

                                // 3. Detailed Parameter Reference Table
                                ui.label(
                                    RichText::new(tf(
                                        "tool_docs.sec_params",
                                        &[("count", &doc.params.len())],
                                    ) /* 3. Detailed Parameter Reference ({count}) */)
                                    .size(12.5)
                                    .strong()
                                    .color(accent),
                                );
                                ui.add_space(3.0);

                                egui::Frame::NONE
                                    .fill(theme::BG_CARD)
                                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                                    .corner_radius(4.0)
                                    .inner_margin(egui::Margin::same(6))
                                    .show(ui, |ui| {
                                        egui::Grid::new(("tool_docs_param_grid", doc.tab))
                                            .num_columns(4)
                                            .striped(true)
                                            .spacing([10.0, 5.0])
                                            .show(ui, |ui| {
                                                for hdr in [
                                                    t("tool_docs.col_param") /* Parameter */,
                                                    t("tool_docs.col_range") /* Type / Range */,
                                                    t("tool_docs.col_default") /* Default */,
                                                    t("tool_docs.col_desc") /* Behavior & Tuning Tips */,
                                                ] {
                                                    ui.label(
                                                        RichText::new(hdr)
                                                            .size(10.5)
                                                            .strong()
                                                            .color(accent),
                                                    );
                                                }
                                                ui.end_row();

                                                let desc_w = (body_w - 280.0).max(160.0);
                                                for p in doc.params {
                                                    ui.label(
                                                        RichText::new(if is_zh {
                                                            p.name_zh
                                                        } else {
                                                            p.name_en
                                                        })
                                                        .size(11.0)
                                                        .strong()
                                                        .color(Color32::WHITE),
                                                    );
                                                    ui.label(
                                                        RichText::new(p.range)
                                                            .monospace()
                                                            .size(10.0)
                                                            .color(Color32::from_rgb(138, 212, 255)),
                                                    );
                                                    ui.label(
                                                        RichText::new(p.default_val)
                                                            .monospace()
                                                            .size(10.0)
                                                            .color(Color32::from_rgb(245, 200, 108)),
                                                    );
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(if is_zh {
                                                                p.desc_zh
                                                            } else {
                                                                p.desc_en
                                                            })
                                                            .size(10.5)
                                                            .color(theme::TEXT_SECONDARY),
                                                        )
                                                        .wrap()
                                                        .selectable(true),
                                                    )
                                                    .on_hover_text(if is_zh {
                                                        p.name_en
                                                    } else {
                                                        p.name_zh
                                                    });
                                                    let _ = desc_w;
                                                    ui.end_row();
                                                }
                                            });
                                    });

                                ui.add_space(8.0);

                                // 4. Hotkeys & Pro Tips
                                ui.label(
                                    RichText::new(t("tool_docs.sec_tips") /* 4. Hotkeys & Best Practices */)
                                        .size(12.5)
                                        .strong()
                                        .color(accent),
                                );
                                ui.add_space(2.0);
                                let tips = if is_zh { doc.tips_zh } else { doc.tips_en };
                                for tip in tips {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("•").color(accent));
                                        ui.label(
                                            RichText::new(*tip)
                                                .size(11.0)
                                                .color(theme::TEXT_SECONDARY),
                                        );
                                    });
                                }
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(
                                        t("tool_docs.footer_tip") /* Tip: Right-click any Studio dock tab at any time to jump directly to its guide & parameters. */,
                                    )
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                                );
                            });
                    },
                );
            });
        });

    state.open = open;
    focus_panel
}

fn doc_matches(doc: &ToolDocSpec, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    doc.title_zh.to_ascii_lowercase().contains(needle)
        || doc.title_en.to_ascii_lowercase().contains(needle)
        || doc.tagline_zh.to_ascii_lowercase().contains(needle)
        || doc.overview_zh.to_ascii_lowercase().contains(needle)
        || doc.params.iter().any(|p| {
            p.name_zh.to_ascii_lowercase().contains(needle)
                || p.name_en.to_ascii_lowercase().contains(needle)
                || p.desc_zh.to_ascii_lowercase().contains(needle)
        })
}

// ═══════════════════════════════════════════════════════════════════════════
// Custom Vector Schematic Illustrations (`egui::Painter`) for Every Tool!
// ═══════════════════════════════════════════════════════════════════════════

fn paint_tool_schematic(
    painter: &egui::Painter,
    rect: Rect,
    tab: EditorTab,
    accent: Color32,
    zh: bool,
) {
    // Crisp dark blueprint frame + subtle grid dots
    painter.rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(12, 17, 26));
    let step = 22.0_f32;
    let mut gx = rect.left() + 14.0;
    while gx < rect.right() - 8.0 {
        let mut gy = rect.top() + 14.0;
        while gy < rect.bottom() - 8.0 {
            painter.circle_filled(
                pos2(gx, gy),
                0.9,
                Color32::from_rgba_unmultiplied(92, 126, 172, 42),
            );
            gy += step;
        }
        gx += step;
    }

    match tab {
        EditorTab::Viewport => {
            // 3D Gizmo + Raycast Snap Arc + Right Tool Rail
            let c = pos2(rect.left() + rect.width() * 0.28, rect.center().y + 10.0);
            draw_arrow_2d(painter, c, c + vec2(44.0, 6.0), Color32::from_rgb(245, 92, 92), 2.2);
            draw_arrow_2d(painter, c, c + vec2(0.0, -42.0), Color32::from_rgb(98, 228, 126), 2.2);
            draw_arrow_2d(painter, c, c + vec2(-32.0, 22.0), Color32::from_rgb(92, 166, 255), 2.2);
            painter.text(c + vec2(48.0, 6.0), Align2::LEFT_CENTER, "X", FontId::monospace(10.0), Color32::from_rgb(245, 92, 92));
            painter.text(c + vec2(0.0, -49.0), Align2::CENTER_CENTER, "Y", FontId::monospace(10.0), Color32::from_rgb(98, 228, 126));
            painter.text(c + vec2(-38.0, 24.0), Align2::RIGHT_CENTER, "Z", FontId::monospace(10.0), Color32::from_rgb(92, 166, 255));
            draw_box_node(
                painter,
                Rect::from_center_size(pos2(rect.center().x + 25.0, rect.top() + 36.0), vec2(150.0, 30.0)),
                if zh { "Shift+WASD 漫游 / 滚轮调速" } else { "Shift+WASD Fly / Scroll Speed" },
                Color32::from_rgb(108, 214, 255),
            );
            draw_box_node(
                painter,
                Rect::from_center_size(pos2(rect.center().x + 25.0, rect.bottom() - 36.0), vec2(150.0, 30.0)),
                if zh { "Ctrl+W 射线吸附 / End 贴地" } else { "Ctrl+W Ray Snap / End Floor" },
                Color32::from_rgb(112, 232, 152),
            );
            // Right tool rail mockup
            let rail = Rect::from_min_size(pos2(rect.right() - 42.0, rect.top() + 14.0), vec2(26.0, rect.height() - 28.0));
            painter.rect_filled(rail, CornerRadius::same(4), Color32::from_rgb(22, 28, 40));
            painter.rect_stroke(rail, CornerRadius::same(4), Stroke::new(1.0, accent), egui::StrokeKind::Inside);
            for (i, sym) in ["✥", "↻", "⤢", "↓", "◎"].iter().enumerate() {
                painter.text(
                    pos2(rail.center().x, rail.top() + 14.0 + i as f32 * 20.0),
                    Align2::CENTER_CENTER,
                    *sym,
                    FontId::proportional(11.0),
                    if i == 0 { accent } else { theme::TEXT_SECONDARY },
                );
            }
        }
        EditorTab::Runtime => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "游戏相机\nCameraBrain" } else { "Game Camera\nCameraBrain" }, Color32::from_rgb(96, 186, 255)),
                    (if zh { "Play 世界\n隔离副本" } else { "Play World\nIsolated Clone" }, Color32::from_rgb(104, 232, 152)),
                    (if zh { "HUD + 输入捕获\n+ 比例裁剪" } else { "HUD + Input Lock\n+ Aspect Crop" }, Color32::from_rgb(255, 194, 86)),
                    (if zh { "~ GM 控制台\n实时热调参" } else { "~ GM Console\nLive Tweaks" }, Color32::from_rgb(218, 152, 255)),
                ],
            );
        }
        EditorTab::ElementDebugger => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "7 元素矩阵\n火水冰雷风草土" } else { "7×7 Matrix\nElement Pairs" }, Color32::from_rgb(255, 138, 76)),
                    (if zh { "13 反应规则\n[✓] 开关/标签门" } else { "13 Reactions\n[✓] Enable/Gate" }, Color32::from_rgb(104, 232, 152)),
                    (if zh { "GAS + VFX + 物理\n+ 工程音频资产" } else { "GAS + VFX + Phy\n+ Project SFX" }, Color32::from_rgb(112, 206, 255)),
                    (if zh { "隔离预览窗\n渲染 ↔ 抽象逻辑" } else { "Sandbox Preview\nRendered ↔ Logic" }, Color32::from_rgb(218, 152, 255)),
                ],
            );
        }
        EditorTab::Character3CTool => {
            // Left: Jump Parabola + Coyote/Buffer | Right: Genshin SpringArm Collision Recovery
            let mid = rect.center().x;
            let ground_y = rect.bottom() - 26.0;
            painter.line_segment([pos2(rect.left() + 18.0, ground_y), pos2(mid - 16.0, ground_y)], Stroke::new(1.5, theme::BORDER_STRONG));
            let mut prev = None;
            for i in 0..=20 {
                let u = i as f32 / 20.0;
                let x = rect.left() + 26.0 + u * (mid - rect.left() - 56.0);
                let y = ground_y - (std::f32::consts::PI * u).sin() * 68.0;
                let p = pos2(x, y);
                if let Some(a) = prev {
                    painter.line_segment([a, p], Stroke::new(2.0, Color32::from_rgb(104, 232, 152)));
                }
                prev = Some(p);
            }
            painter.text(pos2(rect.left() + 24.0, rect.top() + 16.0), Align2::LEFT_TOP, if zh { "跳跃抛物线 · 土狼时间 · 预输入缓冲" } else { "Jump Arc · Coyote Time · Input Buffer" }, FontId::proportional(10.0), Color32::from_rgb(104, 232, 152));
            // SpringArm wall pull-in diagram
            let pivot = pos2(mid + 44.0, rect.center().y + 14.0);
            let wall_x = mid + 115.0;
            let cam_norm = pos2(rect.right() - 28.0, rect.top() + 36.0);
            let cam_hit = pos2(wall_x - 10.0, rect.center().y - 6.0);
            painter.line_segment([pos2(wall_x, rect.top() + 26.0), pos2(wall_x, rect.bottom() - 22.0)], Stroke::new(3.0, Color32::from_rgb(245, 118, 98)));
            painter.line_segment([pivot, cam_norm], Stroke::new(1.2, Color32::from_rgba_unmultiplied(120, 160, 210, 110)));
            draw_arrow_2d(painter, pivot, cam_hit, Color32::from_rgb(102, 204, 255), 2.0);
            painter.circle_filled(pivot, 5.5, Color32::from_rgb(255, 206, 86));
            painter.circle_filled(cam_hit, 5.0, Color32::from_rgb(102, 204, 255));
            painter.text(pos2(mid + 16.0, rect.top() + 16.0), Align2::LEFT_TOP, if zh { "原神式弹簧臂防穿墙（快收慢放）" } else { "SpringArm Collision (Fast In / Smooth Out)" }, FontId::proportional(10.0), Color32::from_rgb(102, 204, 255));
        }
        EditorTab::PhysicsWorkbench => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "刚体与碰撞\nRigidBody/SDF" } else { "Rigid Bodies\nSDF Colliders" }, Color32::from_rgb(255, 168, 86)),
                    (if zh { "布料/丝带/绳索\nXPBD 约束" } else { "Cloth/Ribbon\nXPBD Solver" }, Color32::from_rgb(138, 214, 255)),
                    (if zh { "浅水/火星粒子\nMPM 软体耦合" } else { "Water/Embers\nMPM Coupling" }, Color32::from_rgb(96, 232, 162)),
                    (if zh { "3D 风场/爆破\n双向冲量回写" } else { "3D Wind/Blast\nTwo-Way Force" }, Color32::from_rgb(218, 152, 255)),
                ],
            );
        }
        EditorTab::PostProcess => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "HDR 线性场景\n3DGS 光照输出" } else { "HDR Linear\n3DGS Lighting" }, Color32::from_rgb(112, 198, 255)),
                    (if zh { "泛光 Bloom\n阈值/软膝盖" } else { "Bloom Pass\nThresh / Knee" }, Color32::from_rgb(255, 196, 86)),
                    (if zh { "色调映射\nACES / 色彩分级" } else { "Tonemap\nACES / Grading" }, Color32::from_rgb(255, 132, 146)),
                    (if zh { "像素化/抖动\n暗角/颗粒/轮廓" } else { "Pixel / Dither\nVignette / Edge" }, Color32::from_rgb(122, 238, 168)),
                ],
            );
        }
        EditorTab::EnvironmentLighting => {
            // Sky sun arc + directional ray + fog gradient
            let horizon = rect.bottom() - 28.0;
            painter.line_segment([pos2(rect.left() + 18.0, horizon), pos2(rect.right() - 18.0, horizon)], Stroke::new(1.5, Color32::from_rgb(92, 128, 168)));
            let sun = pos2(rect.left() + rect.width() * 0.25, rect.top() + 36.0);
            painter.circle_filled(sun, 14.0, Color32::from_rgba_unmultiplied(255, 206, 92, 55));
            painter.circle_filled(sun, 7.5, Color32::from_rgb(255, 218, 112));
            draw_arrow_2d(painter, sun + vec2(12.0, 10.0), pos2(rect.center().x - 10.0, horizon - 4.0), Color32::from_rgb(255, 212, 106), 1.8);
            draw_box_node(painter, Rect::from_center_size(pos2(rect.center().x + 90.0, rect.top() + 36.0), vec2(158.0, 28.0)), if zh { "天空渐变 + IBL 环境光" } else { "Sky Gradient + IBL Ambient" }, Color32::from_rgb(116, 204, 255));
            draw_box_node(painter, Rect::from_center_size(pos2(rect.center().x + 90.0, rect.bottom() - 48.0), vec2(158.0, 28.0)), if zh { "高度指数雾 / 体积光散射" } else { "Height Fog / Volumetric Scatter" }, Color32::from_rgb(180, 214, 245));
        }
        EditorTab::StyleAndPalette => {
            // Palette swatch ramp + pipeline styles
            let swatches = [
                Color32::from_rgb(28, 34, 56),
                Color32::from_rgb(62, 92, 142),
                Color32::from_rgb(104, 178, 186),
                Color32::from_rgb(232, 198, 114),
                Color32::from_rgb(248, 240, 212),
            ];
            let sx0 = rect.left() + 26.0;
            let sw = ((rect.width() - 52.0) / swatches.len() as f32).min(90.0);
            for (i, &c) in swatches.iter().enumerate() {
                let r = Rect::from_min_size(pos2(sx0 + i as f32 * (sw + 4.0), rect.top() + 20.0), vec2(sw, 28.0));
                painter.rect_filled(r, CornerRadius::same(3), c);
            }
            painter.text(pos2(rect.left() + 26.0, rect.top() + 56.0), Align2::LEFT_TOP, if zh { "调色板量化阶梯 · 球谐光照 SH (0~3阶) · 足迹形状 (高斯/菱形/星形)" } else { "Palette Quantization · SH Degree (0..3) · Footprint (Gaussian/Diamond/Star)" }, FontId::proportional(10.5), theme::TEXT_SECONDARY);
            draw_pipeline_flow(
                painter,
                Rect::from_min_max(pos2(rect.left(), rect.top() + 66.0), rect.max),
                &[
                    (if zh { "PBR 写实" } else { "PBR" }, Color32::from_rgb(122, 196, 255)),
                    (if zh { "像素艺术" } else { "Pixel Art" }, Color32::from_rgb(104, 232, 152)),
                    (if zh { "油画/厚涂" } else { "Oil / Impasto" }, Color32::from_rgb(255, 186, 86)),
                    (if zh { "水彩/赛璐璐" } else { "Watercolor / Cel" }, Color32::from_rgb(218, 152, 255)),
                ],
            );
        }
        EditorTab::AudioMixer => {
            // Bus faders + 3D occlusion portal
            let buses = ["Master", "SFX", "Music", "Ambient", "UI"];
            let levels = [0.78_f32, 0.65, 0.52, 0.44, 0.60];
            for (i, (b, lv)) in buses.iter().zip(levels.iter()).enumerate() {
                let x = rect.left() + 30.0 + i as f32 * 52.0;
                let bar = Rect::from_min_size(pos2(x, rect.top() + 22.0), vec2(18.0, 82.0));
                painter.rect_filled(bar, CornerRadius::same(3), Color32::from_rgb(24, 30, 44));
                let fill_h = bar.height() * lv;
                painter.rect_filled(
                    Rect::from_min_max(pos2(bar.left(), bar.bottom() - fill_h), bar.max),
                    CornerRadius::same(3),
                    accent,
                );
                painter.text(pos2(bar.center().x, bar.bottom() + 12.0), Align2::CENTER_CENTER, *b, FontId::monospace(9.0), theme::TEXT_SECONDARY);
            }
            draw_box_node(
                painter,
                Rect::from_center_size(pos2(rect.right() - 115.0, rect.center().y - 18.0), vec2(168.0, 32.0)),
                if zh { "3D 空间衰减 + 遮挡低通 LPF" } else { "3D Attenuation + Occlusion LPF" },
                Color32::from_rgb(112, 206, 255),
            );
            draw_box_node(
                painter,
                Rect::from_center_size(pos2(rect.right() - 115.0, rect.center().y + 24.0), vec2(168.0, 32.0)),
                if zh { "Wwise 事件映射 / 合成器兜底" } else { "Wwise Event Map / Synth Fallback" },
                Color32::from_rgb(104, 232, 152),
            );
        }
        EditorTab::Sequencer | EditorTab::Timeline => {
            // Multi-track timeline + keyframe diamonds + playhead
            let tracks = if tab == EditorTab::Sequencer {
                if zh {
                    ["相机切镜", "变换动画", "事件触发", "音频轨道"]
                } else {
                    ["Camera Cut", "Transform", "Events", "Audio"]
                }
            } else if zh {
                ["骨骼位移", "骨骼旋转", "缩放曲线", "事件标记"]
            } else {
                ["Bone Pos", "Bone Rot", "Scale Curve", "Markers"]
            };
            let track_left = rect.left() + 84.0;
            let track_right = rect.right() - 22.0;
            for (i, tr) in tracks.iter().enumerate() {
                let y = rect.top() + 24.0 + i as f32 * 26.0;
                painter.text(pos2(rect.left() + 14.0, y), Align2::LEFT_CENTER, *tr, FontId::proportional(10.0), theme::TEXT_SECONDARY);
                painter.rect_filled(
                    Rect::from_min_max(pos2(track_left, y - 8.0), pos2(track_right, y + 8.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(22, 28, 40),
                );
                for k in [0.15_f32, 0.45, 0.78] {
                    let kx = track_left + (track_right - track_left) * (k + (i as f32 * 0.04) % 0.12);
                    let pts = vec![pos2(kx, y - 5.0), pos2(kx + 5.0, y), pos2(kx, y + 5.0), pos2(kx - 5.0, y)];
                    painter.add(egui::Shape::convex_polygon(pts, accent, Stroke::NONE));
                }
            }
            let ph_x = track_left + (track_right - track_left) * 0.36;
            painter.line_segment([pos2(ph_x, rect.top() + 10.0), pos2(ph_x, rect.bottom() - 10.0)], Stroke::new(1.8, Color32::from_rgb(255, 108, 108)));
        }
        EditorTab::Profiler => {
            // 16.6ms stacked frame bar
            let bar = Rect::from_min_size(pos2(rect.left() + 24.0, rect.top() + 34.0), vec2(rect.width() - 48.0, 28.0));
            let segs = [
                (0.14_f32, "ECS", Color32::from_rgb(96, 186, 255)),
                (0.18, "Phy", Color32::from_rgb(255, 168, 86)),
                (0.12, "VFX", Color32::from_rgb(218, 152, 255)),
                (0.32, "3DGS GPU", Color32::from_rgb(104, 232, 152)),
                (0.14, "Post", Color32::from_rgb(255, 126, 146)),
            ];
            let mut x = bar.left();
            for (frac, lbl, col) in segs {
                let w = bar.width() * frac;
                let r = Rect::from_min_size(pos2(x, bar.top()), vec2(w - 2.0, bar.height()));
                painter.rect_filled(r, CornerRadius::same(3), col);
                painter.text(r.center(), Align2::CENTER_CENTER, lbl, FontId::monospace(9.5), Color32::from_rgb(12, 16, 22));
                x += w;
            }
            let budget_x = bar.left() + bar.width() * 0.90;
            painter.line_segment([pos2(budget_x, bar.top() - 12.0), pos2(budget_x, bar.bottom() + 18.0)], Stroke::new(1.5, Color32::from_rgb(255, 212, 86)));
            painter.text(pos2(budget_x - 4.0, bar.bottom() + 16.0), Align2::RIGHT_CENTER, "16.6 ms (60 FPS)", FontId::monospace(10.0), Color32::from_rgb(255, 212, 86));
        }
        EditorTab::Hierarchy => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "多场景状态卡\nActive / Open" } else { "Multi-Scene Cards\nActive / Open" }, Color32::from_rgb(86, 174, 255)),
                    (if zh { "父子层级树\n拖拽重挂 / F2改名" } else { "Hierarchy Tree\nDrag Reparent" }, Color32::from_rgb(104, 232, 152)),
                    (if zh { "显隐眼标 / 类型筛选\n自动隐藏 __ 池实体" } else { "Eye Toggle / Filter\nAuto-Hide __ Pools" }, Color32::from_rgb(255, 194, 86)),
                ],
            );
        }
        EditorTab::SceneList => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "自定义分组\ndefault / 白盒关卡" } else { "Custom Groups\ndefault / Whitebox" }, Color32::from_rgb(86, 174, 255)),
                    (if zh { "双击名字改名\n双击空白多开切换" } else { "DblClick Name: Rename\nDblClick Row: Open" }, Color32::from_rgb(104, 232, 152)),
                    (if zh { "与对象列表同步\nPlay态自动安全停止" } else { "Synced w/ Outliner\nSafe Play Stop" }, Color32::from_rgb(218, 152, 255)),
                ],
            );
        }
        EditorTab::PlaceActors => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "可折叠分类目录\n几何/白盒/物理/灯光" } else { "Collapsible Catalog\nSDF/Whitebox/Light" }, Color32::from_rgb(86, 174, 255)),
                    (if zh { "拖拽入视口\n射线吸附到表面" } else { "Drag to Viewport\nSurface Ray Snap" }, Color32::from_rgb(104, 232, 152)),
                    (if zh { "印章笔刷模式\n连续批量摆件" } else { "Stamp Brush Mode\nRapid Placement" }, Color32::from_rgb(255, 186, 86)),
                ],
            );
        }
        EditorTab::Inspector => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "Transform\n位置/旋转/缩放" } else { "Transform\nPos / Rot / Scale" }, Color32::from_rgb(86, 174, 255)),
                    (if zh { "几何与材质\nSDF / Splat / PBR" } else { "Geo & Material\nSDF / Splat / PBR" }, Color32::from_rgb(255, 186, 86)),
                    (if zh { "玩法组件栈\n物理/元素/GAS/Luau" } else { "Gameplay Stack\nPhy/Elem/GAS/Luau" }, Color32::from_rgb(104, 232, 152)),
                ],
            );
        }
        EditorTab::WorldSettings => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "世界元数据\n默认烘焙体素精度" } else { "Scene Meta\nDefault Bake Res" }, Color32::from_rgb(86, 174, 255)),
                    (if zh { "背景色与调色板\n场景级默认参数" } else { "Background/Palette\nScene Defaults" }, Color32::from_rgb(255, 186, 86)),
                    (if zh { "无损 PNG 导出\n原生分辨率 / 超分" } else { "Lossless Export\nNative / Upscaled" }, Color32::from_rgb(104, 232, 152)),
                ],
            );
        }
        EditorTab::GraphicsSettings => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "画质档位预设\nLow → Ultra" } else { "Quality Tiers\nLow → Ultra" }, Color32::from_rgb(255, 186, 86)),
                    (if zh { "阴影/泛光/抗锯齿\n渲染分辨率缩放" } else { "Shadow / AA / Scale\nRender Budget" }, Color32::from_rgb(112, 206, 255)),
                    (if zh { "3DGS LOD 预算\n动态稳帧保护" } else { "3DGS LOD Budget\nStable Frame Rate" }, Color32::from_rgb(104, 232, 152)),
                ],
            );
        }
        EditorTab::InputDebugger => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "物理设备输入\n键鼠 / 手柄摇杆" } else { "Raw Input\nKB / Mouse / Pad" }, Color32::from_rgb(112, 206, 255)),
                    (if zh { "IMC 优先级栈\nGameplay / UI / 菜单" } else { "IMC Priority Stack\nGameplay / UI" }, Color32::from_rgb(218, 152, 255)),
                    (if zh { "触发器与修饰器\n短按/长按/死区" } else { "Triggers & Mods\nTap/Hold/Deadzone" }, Color32::from_rgb(255, 186, 86)),
                    (if zh { "InputAction\n驱动角色/Luau" } else { "InputAction\n3C & Luau Hook" }, Color32::from_rgb(104, 232, 152)),
                ],
            );
        }
        EditorTab::ContentBrowser => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "项目 VFS 虚拟盘\nres:// 资产树" } else { "Project VFS\nres:// Asset Tree" }, Color32::from_rgb(86, 174, 255)),
                    (if zh { "类型过滤与预览\n场景/模型/脚本/VFX" } else { "Type Filters\nScene/3DGS/Luau" }, Color32::from_rgb(255, 186, 86)),
                    (if zh { "拖放实例化\nCtrl+Space 抽屉" } else { "Drag-Drop Spawn\nCtrl+Space Drawer" }, Color32::from_rgb(104, 232, 152)),
                ],
            );
        }
        EditorTab::AssetViewer => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "多格式资产加载\nSPXG2/PLY/GLB/WAV" } else { "Multi-Format Load\nSPXG2/PLY/GLB/WAV" }, Color32::from_rgb(112, 206, 255)),
                    (if zh { "3D 转盘预览\n波形/代码/文档" } else { "3D Turntable\nWaveform / Code" }, Color32::from_rgb(255, 186, 86)),
                    (if zh { "元数据与依赖\n关联场景一键跳转" } else { "Metadata & Links\nJump to Scene" }, Color32::from_rgb(104, 232, 152)),
                ],
            );
        }
        EditorTab::RenderDebugger => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "47 种调试视图\n法线/深度/过绘/化学场" } else { "47 Debug Views\nNorm/Depth/Chem" }, Color32::from_rgb(255, 132, 146)),
                    (if zh { "RenderGraph Pass\n耗时与内存统计" } else { "RenderGraph\nPass & Mem Stats" }, Color32::from_rgb(112, 206, 255)),
                    (if zh { "Splat 池与绑定缓存\n零泄漏核验" } else { "Splat Pool & Cache\nResource Audit" }, Color32::from_rgb(104, 232, 152)),
                ],
            );
        }
        EditorTab::ConsoleAndHistory | EditorTab::AgentPipeline => {
            draw_pipeline_flow(
                painter,
                rect,
                &[
                    (if zh { "结构化日志流\nInfo / Warn / Error" } else { "Structured Logs\nInfo / Warn / Err" }, Color32::from_rgb(112, 206, 255)),
                    (if zh { "命令总线 CommandBus\n原子 Undo / Redo" } else { "CommandBus\nAtomic Undo/Redo" }, Color32::from_rgb(104, 232, 152)),
                    (if zh { "检查点 Checkpoint\n一键状态回滚" } else { "Checkpoints\n1-Click Rollback" }, Color32::from_rgb(255, 186, 86)),
                ],
            );
        }
    }

    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );
}

fn draw_pipeline_flow(painter: &egui::Painter, rect: Rect, nodes: &[(&str, Color32)]) {
    let n = nodes.len().max(1);
    let pad_x = 18.0_f32;
    let gap = 22.0_f32;
    let box_w = ((rect.width() - pad_x * 2.0 - gap * (n - 1) as f32) / n as f32).clamp(70.0, 175.0);
    let total_w = box_w * n as f32 + gap * (n - 1) as f32;
    let start_x = rect.center().x - total_w * 0.5;
    let box_h = 56.0_f32;
    let cy = rect.center().y;

    for (i, &(label, col)) in nodes.iter().enumerate() {
        let x0 = start_x + i as f32 * (box_w + gap);
        let r = Rect::from_min_size(pos2(x0, cy - box_h * 0.5), vec2(box_w, box_h));
        draw_box_node(painter, r, label, col);
        if i + 1 < n {
            draw_arrow_2d(
                painter,
                pos2(r.right() + 3.0, cy),
                pos2(r.right() + gap - 3.0, cy),
                Color32::from_rgb(156, 176, 204),
                1.8,
            );
        }
    }
}

fn draw_box_node(painter: &egui::Painter, rect: Rect, text: &str, col: Color32) {
    painter.rect_filled(
        rect,
        CornerRadius::same(5),
        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 26),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.2, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 170)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(10.5),
        Color32::from_rgb(236, 242, 250),
    );
}

fn draw_arrow_2d(painter: &egui::Painter, a: Pos2, b: Pos2, col: Color32, width: f32) {
    painter.line_segment([a, b], Stroke::new(width, col));
    let d = b - a;
    if d.length_sq() < 4.0 {
        return;
    }
    let dir = d.normalized();
    let n = vec2(-dir.y, dir.x);
    painter.line_segment([b, b - dir * 6.0 + n * 3.5], Stroke::new(width, col));
    painter.line_segment([b, b - dir * 6.0 - n * 3.5], Stroke::new(width, col));
}

// ═══════════════════════════════════════════════════════════════════════════
// Complete Documentation Database for ALL 23 Studio Tools
// ═══════════════════════════════════════════════════════════════════════════

static ALL_TOOL_DOCS: &[ToolDocSpec] = &[
    ToolDocSpec {
        tab: EditorTab::Viewport,
        category: ToolDocCategory::ViewportAndScene,
        title_zh: "视口",
        title_en: "Viewport",
        tagline_zh: "主 3D 高斯泼溅（3DGS）场景编辑视窗，集成地编小工具、操纵器与自由漫游相机。",
        tagline_en: "Primary 3D Gaussian Splatting editing viewport with level-design rail, gizmos, and Unity-style free-fly camera.",
        overview_zh: "用于实时浏览、点选、摆放、变换、地形雕刻与高斯笔刷绘制 3D 场景。右侧悬浮竖向地编工具条提供移动/旋转/缩放操纵器、一键贴地、鼠标射线吸附、底部对齐旋转与白盒辅助。",
        overview_en: "Interactive 3D scene viewport supporting picking, transform gizmos, surface snapping, terrain/splat painting, and debug view modes.",
        diagram_caption_zh: "图解：3D 坐标操纵器、Shift+WASD 自由漫游、Ctrl+W 射线吸附与右侧悬浮地编工具条。",
        diagram_caption_en: "Schematic: 3D transform gizmo, Shift+WASD free-fly camera, Ctrl+W raycast snap, and floating level-design rail.",
        workflow_zh: &[
            "点击物体选中后，使用右侧工具条切换移动 / 旋转 / 缩放操纵器并在物体上直接拖拽。",
            "按住 Shift + WASD / Q E 像 Unity 一样自由飞行预览，期间滚动鼠标滚轮实时调节飞行速度。",
            "选中摆件后按 Ctrl+W 可从屏幕发射射线将物体精准吸附到鼠标所指表面，按 End 键一键贴地。",
        ],
        workflow_en: &[
            "Click any entity to select, then use the right tool rail to drag Translate / Rotate / Scale gizmos directly on the object.",
            "Hold Shift + WASD / Q E for Unity-style free-fly navigation; scroll wheel while flying to adjust move speed.",
            "Press Ctrl+W to raycast-snap selected entities onto the surface under cursor, or End to drop flush to floor.",
        ],
        params: &[
            ParamDoc { name_zh: "投影模式 (正交/透视)", name_en: "Projection (Ortho / Persp)", range: "Enum", default_val: "Ortho / Persp", desc_zh: "切换等距像素风正交相机与透视自由编辑相机。", desc_en: "Switch between isometric pixel-art orthographic camera and perspective editing camera." },
            ParamDoc { name_zh: "坐标系 (世界/局部)", name_en: "Coordinate Space", range: "World / Local", default_val: "World", desc_zh: "决定平移与旋转操纵器沿世界坐标轴还是物体自身朝向对齐。", desc_en: "Align gizmo axes to world coordinates or the selected entity's local rotation." },
            ParamDoc { name_zh: "网格吸附步进", name_en: "Grid / Angle Snap", range: "0.05 ~ 5.0m / 1°~90°", default_val: "0.25m / 15°", desc_zh: "开启吸附后拖拽移动与旋转将按固定步进对齐，适合白盒拼装。", desc_en: "Quantizes gizmo translation and rotation steps for clean modular whitebox alignment." },
            ParamDoc { name_zh: "游戏视图 (G)", name_en: "Game View (G)", range: "Bool", default_val: "false", desc_zh: "隐藏所有编辑器线框、选框与辅助图标，预览纯净画面。", desc_en: "Hides all editor gizmos, selection outlines, and overlay badges." },
            ParamDoc { name_zh: "渲染调试视图", name_en: "Debug View Mode", range: "47 Views", default_val: "Final", desc_zh: "实时切换最终画面、法线、深度、反照率、过绘热力图、化学场等缓冲视图。", desc_en: "Switch live buffer visualization (Final, Albedo, Normals, Depth, Overdraw, ChemistryField, etc.)." },
            ParamDoc { name_zh: "漫游移动速度", name_en: "Fly Camera Speed", range: "0.5 ~ 60.0 m/s", default_val: "8.0 m/s", desc_zh: "按住 Shift 飞行时滚轮动态增减，便于兼顾微调细节与大地图穿梭。", desc_en: "Adjusted live via mouse wheel while holding Shift+WASD." },
        ],
        tips_zh: &[
            "F：聚焦选中实体；Ctrl+Shift+W：复制并射线吸附到光标处；[ / ]：步进旋转偏航角。",
            "右键任意编辑器页签即可快速唤出本图文参数说明文档。",
        ],
        tips_en: &[
            "F frames selection; Ctrl+Shift+W clones & raycast-places at cursor; [ / ] steps yaw.",
            "Right-click any dock tab to open its tool guide & parameter docs immediately.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::Runtime,
        category: ToolDocCategory::ViewportAndScene,
        title_zh: "运行窗口 (RunTime)",
        title_en: "RunTime (Game)",
        tagline_zh: "独立的游戏运行态视图，严格使用游戏相机、HUD 与真实输入链路进行试玩测试。",
        tagline_en: "Dedicated Unity-style Game view rendering strictly through the active Game Camera with HUD and live input capture.",
        overview_zh: "进入运行态（F5）后引擎会克隆隔离的 Play 世界，所有物理、元素反应、Luau 脚本、3C 控制器与音频都在此窗口运行；停止后自动无损还原编辑态场景。",
        overview_en: "Entering Play (F5) clones an isolated runtime world for physics, elemental reactions, Luau scripts, 3C controls, and audio. Stopping restores the Edit world cleanly.",
        diagram_caption_zh: "图解：游戏相机大脑 → 隔离运行世界 → 画面比例裁剪与输入锁定 → GM 控制台热调参。",
        diagram_caption_en: "Schematic: CameraBrain -> isolated Play world -> aspect letterboxing & input capture -> GM console.",
        workflow_zh: &[
            "点击顶部「运行」或按 F5 启动试玩，窗口自动切到 RunTime。",
            "点击画布内部捕获键鼠操作角色（原神式鼠标旋转相机），按 Esc 释放光标。",
            "按 ~ 键可呼出运行时 GM 控制台，实时调整移速、时间缩放、元素画笔与传送点。",
        ],
        workflow_en: &[
            "Press F5 or Play to enter runtime; Studio automatically focuses RunTime.",
            "Click inside canvas to capture mouse/keyboard controls; press Esc to release cursor.",
            "Press ~ to open the in-game GM console for live speed, time scale, teleport, and element commands.",
        ],
        params: &[
            ParamDoc { name_zh: "画面比例", name_en: "Aspect Ratio", range: "Free / 16:9 / 21:9 / 4:3 / 9:16", default_val: "Free", desc_zh: "模拟不同显示器或移动端屏幕比例，超出区域自动黑边裁剪。", desc_en: "Simulates target display aspect ratios with automatic letterboxing." },
            ParamDoc { name_zh: "运行时最大化", name_en: "Maximize on Play", range: "Bool", default_val: "false", desc_zh: "开启后按 F5 进入运行态时自动全屏铺满工作区，停止后恢复原布局。", desc_en: "Expands RunTime across the whole workspace while playing." },
            ParamDoc { name_zh: "静音开关", name_en: "Mute Audio", range: "Bool", default_val: "false", desc_zh: "临时静音运行态所有音频总线输出，不影响场景音量配置。", desc_en: "Temporarily mutes audio playback during Play testing." },
            ParamDoc { name_zh: "相机调试叠加", name_en: "Camera Debug Overlay", range: "Bool", default_val: "false", desc_zh: "在画面上显示当前生效的 VirtualCamera、弹簧臂碰撞缩短量与轨迹。", desc_en: "Displays active VirtualCamera, SpringArm pull-in distance, and camera trail." },
            ParamDoc { name_zh: "性能统计 HUD", name_en: "Stats Overlay", range: "Bool", default_val: "false", desc_zh: "叠加 FPS、帧耗时、高斯点数量与当前活动实体统计。", desc_en: "Overlays live FPS, frame ms, active splat count, and entity metrics." },
        ],
        tips_zh: &[
            "运行态下也可以直接在场景列表或对象列表中双击切换场景，引擎会自动安全退出运行态后再切换。",
        ],
        tips_en: &[
            "Switching scenes while playing safely stops Play mode first before loading the target scene.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::Hierarchy,
        category: ToolDocCategory::ViewportAndScene,
        title_zh: "对象列表",
        title_en: "Outliner",
        tagline_zh: "多场景状态管理与当前场景实体父子层级大纲树。",
        tagline_en: "Multi-scene status strip and hierarchical entity outliner with drag-reparenting and filtering.",
        overview_zh: "顶部以紧凑状态卡展示当前已打开的多个场景（支持点击快速切换、保存、另存为与关闭）；下方展示当前激活场景的完整父子实体层级树，并自动过滤引擎内部临时池对象（如 __PhysSpark_*）。",
        overview_en: "Displays open scene status cards at the top and the active scene's entity hierarchy below, automatically filtering internal transient runtime pools.",
        diagram_caption_zh: "图解：多开场景状态卡 → 实体层级树（拖拽挂接父子）→ 类型筛选与显隐眼标。",
        diagram_caption_en: "Schematic: Multi-scene status cards -> entity hierarchy tree -> type filtering and visibility toggles.",
        workflow_zh: &[
            "点击顶部其他已打开的场景卡即可无缝切换多开场景，修改状态实时保留。",
            "拖拽实体到另一实体上可建立父子级关系；拖到表头「对象名称」可解除父级。",
            "选中实体按 F2 重命名，Ctrl+D 复制，Delete 删除，点击右侧眼标切换可见性。",
        ],
        workflow_en: &[
            "Click any background open-scene card to switch active scene while preserving unsaved edits.",
            "Drag an entity onto another to parent it, or onto the header bar to unparent to root.",
            "Press F2 to rename, Ctrl+D to duplicate, Delete to remove, and click the eye icon to toggle visibility.",
        ],
        params: &[
            ParamDoc { name_zh: "搜索过滤", name_en: "Search Filter", range: "String", default_val: "Empty", desc_zh: "按实体名称模糊匹配，自动保留命中节点的祖先路径。", desc_en: "Case-insensitive entity name filter preserving ancestor hierarchy." },
            ParamDoc { name_zh: "类型筛选器", name_en: "Type Filter", range: "All/Geo/Light/Cam/Script/Phy/UI", default_val: "All", desc_zh: "只显示挂载了指定类型组件的实体。", desc_en: "Filters outliner rows by component category." },
            ParamDoc { name_zh: "场景卡操作", name_en: "Scene Card Actions", range: "Save / SaveAs / Close", default_val: "-", desc_zh: "直接保存、另存为或关闭当前/后台已打开场景（折叠时关闭按钮以方框凸显）。", desc_en: "Quick save, save-as, or close any open scene slot." },
            ParamDoc { name_zh: "可见性开关 (眼标)", name_en: "Visibility Eye", range: "Bool", default_val: "true", desc_zh: "控制实体 Active 状态，父节点隐藏时子节点自动级联隐藏。", desc_en: "Toggles entity Active state with parent-to-child cascade." },
        ],
        tips_zh: &[
            "支持 Shift 连选与 Ctrl 多选实体，批量删除、批量显隐或编组。",
        ],
        tips_en: &[
            "Supports Shift range-select and Ctrl multi-select for batch operations.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::SceneList,
        category: ToolDocCategory::ViewportAndScene,
        title_zh: "场景列表",
        title_en: "Scene List",
        tagline_zh: "工程场景多开、自定义分组归类与快速重命名管理中心。",
        tagline_en: "Project scene browser with custom folders/groups, multi-open synchronization, and inline renaming.",
        overview_zh: "自动扫描工程内全部 .ron / .json 场景文件并按分组组织（内置 default 默认组与白盒关卡组，支持自由新建/删除/重命名分组及拖拽归类）。",
        overview_en: "Scans project scenes, organizes them into built-in (default, Whitebox) and custom groups, and tracks multi-open state in sync with Outliner.",
        diagram_caption_zh: "图解：自定义场景分组 → 单击选中 / 双击名字重命名 / 双击空白打开切换 → 与对象列表多开同步。",
        diagram_caption_en: "Schematic: Custom groups -> single-click select, double-click name rename, double-click blank open/switch.",
        workflow_zh: &[
            "单击场景行仅选中，不会误打开；双击场景名称文字进入行内重命名；双击非文字空白区域打开或切换该场景。",
            "点击「+ 分组」新增自定义分类，将场景直接拖拽到目标分组标题上完成归类。",
            "已打开的场景会在右侧显示「激活 / 已开」徽标与方框关闭按钮，与对象列表完全同步。",
        ],
        workflow_en: &[
            "Single-click selects only; double-click the name text to rename; double-click non-name area to open/switch.",
            "Click '+ Group' to create custom folders and drag scene rows onto group headers to organize.",
            "Open scenes show Active/Open badges and a framed close box synchronized with Outliner.",
        ],
        params: &[
            ParamDoc { name_zh: "新建场景模板", name_en: "New Scene Template", range: "Empty/Whitebox/Playground", default_val: "Whitebox", desc_zh: "创建新场景时选择初始光照、地面与相机模板。", desc_en: "Template used when creating a new scene." },
            ParamDoc { name_zh: "分组归属", name_en: "Group Assignment", range: "default / Whitebox / Custom", default_val: "default", desc_zh: "分组配置自动持久化保存于工程配置中，不改变磁盘物理路径。", desc_en: "Logical grouping persisted in project metadata without moving files." },
            ParamDoc { name_zh: "设为启动场景", name_en: "Set Startup Scene", range: "Right-Click Action", default_val: "manifest.startup_scene", desc_zh: "将指定场景写入 project.splaxproj 作为启动与导出默认首场景。", desc_en: "Writes startup_scene into project.splaxproj." },
        ],
        tips_zh: &[
            "右键任意场景行可选择「多开打开」、「替换当前打开」、「设为启动场景」或移动到其他分组。",
        ],
        tips_en: &[
            "Right-click a scene row to Multi-Open, Replace Current, Set Startup Scene, or Move Group.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::PlaceActors,
        category: ToolDocCategory::ViewportAndScene,
        title_zh: "放置对象",
        title_en: "Place Actors",
        tagline_zh: "分类可折叠的关卡摆件目录，支持点击贴地、拖入射线吸附与印章笔刷连续放置。",
        tagline_en: "Categorized collapsible actor catalog supporting click-to-spawn, drag ray-snap, and stamp brush placement.",
        overview_zh: "内置基础 SDF 几何、白盒模块、自然建筑、灯光天空、体积天气、物理可破坏体、玩法 AI、过场特效与音频等全套开箱即用对象模板。",
        overview_en: "Provides categorized ready-to-place actors across SDF geometry, whitebox blocks, lighting, volumes, physics destructibles, gameplay, VFX, and audio.",
        diagram_caption_zh: "图解：可折叠分类列表 → 拖拽入视口表面吸附 / 右键启用印章笔刷连续摆放。",
        diagram_caption_en: "Schematic: Collapsible categories -> drag to viewport surface snap or stamp brush rapid placement.",
        workflow_zh: &[
            "展开或搜索目标分类，单击条目即可在相机前方贴地生成对应实体。",
            "按住条目直接拖入 3D 视口，松手瞬间通过射线检测精准贴合目标表面。",
            "右键条目或点击印章图标启用「盖章笔刷」，在视口连续点击即可快速批量布景。",
        ],
        workflow_en: &[
            "Expand a category or search by keyword; click an entry to spawn grounded in front of the camera.",
            "Drag an entry directly into Viewport to raycast-snap onto any surface.",
            "Right-click or toggle Stamp icon to paint repeated instances on every viewport click.",
        ],
        params: &[
            ParamDoc { name_zh: "搜索过滤", name_en: "Catalog Search", range: "String", default_val: "Empty", desc_zh: "按中英文名称与分类标签即时过滤所有可放置对象。", desc_en: "Instant search across all actor categories." },
            ParamDoc { name_zh: "盖章笔刷模式", name_en: "Stamp Brush Mode", range: "Option<Actor>", default_val: "None", desc_zh: "激活后左键视口连续落点放置，按 Esc 退出笔刷。", desc_en: "Places repeated instances per viewport click; press Esc to exit." },
            ParamDoc { name_zh: "自动贴地偏移", name_en: "Grounded Pivot", range: "Auto", default_val: "BottomCenter", desc_zh: "放置对象时自动依据包围盒底部贴齐命中平面，避免陷入地面。", desc_en: "Aligns spawned actor bottom pivot flush with hit surface." },
        ],
        tips_zh: &[
            "点击分组标题即可折叠/展开不常用的摆件类别，保持界面整洁。",
        ],
        tips_en: &[
            "Click any category header to collapse rarely used actor groups.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::Inspector,
        category: ToolDocCategory::ViewportAndScene,
        title_zh: "属性",
        title_en: "Details (Inspector)",
        tagline_zh: "当前选中实体的全量组件参数编辑器（Transform、SDF、材质、物理、元素、GAS、脚本等）。",
        tagline_en: "Modular component inspector for the currently selected entity (Transform, SDF, Material, Physics, Elemental, GAS, Luau).",
        overview_zh: "选中任意实体后可在此编辑其名称、启用状态、Transform 变换以及所有挂载的 ECS 组件；点击底部「+ 添加组件」可按需扩展功能，所有修改均可 Ctrl+Z 撤销。",
        overview_en: "Inspect and edit entity metadata, Transform, and all attached ECS components with full undo/redo support.",
        diagram_caption_zh: "图解：Transform 基础变换 → 几何/材质渲染组件 → 物理/元素/GAS/Luau 玩法组件栈。",
        diagram_caption_en: "Schematic: Transform -> Geometry & Material components -> Physics / Elemental / GAS / Luau components.",
        workflow_zh: &[
            "在视口或对象列表点击实体，右侧属性面板自动加载其全部组件卡片。",
            "拖动数值框即可微调（按住 Shift 精细微调），所有变更实时同步到 GPU 3DGS 视图。",
            "点击「+ 添加组件」挂载 ElementalComp、RigidBody、CharacterController、Luau 脚本等。",
        ],
        workflow_en: &[
            "Select an entity in Viewport or Outliner to inspect all attached components.",
            "Drag numeric sliders/fields for live GPU feedback with atomic Undo/Redo.",
            "Click '+ Add Component' to compose geometry, physics, elemental, GAS, audio, or script behaviors.",
        ],
        params: &[
            ParamDoc { name_zh: "Transform 位置/旋转/缩放", name_en: "Transform Pos/Rot/Scale", range: "Vec3 / Euler°", default_val: "[0,0,0] / [0,0,0] / [1,1,1]", desc_zh: "实体相对父节点的空间位置、欧拉角旋转与三轴缩放。", desc_en: "Local position, Euler rotation (degrees), and 3-axis scale." },
            ParamDoc { name_zh: "ProceduralSdfComp", name_en: "Procedural SDF", range: "Box/Sphere/Cone/Hex/Spline...", default_val: "Sphere", desc_zh: "程序化有向距离场形状，引擎自动烘焙为 3D 高斯点云。", desc_en: "Procedural SDF primitive auto-baked into 3D Gaussian splats." },
            ParamDoc { name_zh: "PixelMaterialComp", name_en: "Pixel Material", range: "Color/Rough/Metal/Emissive", default_val: "Rough 0.65", desc_zh: "控制表面基色、粗糙度、金属度、清漆层、自发光与透明度。", desc_en: "Controls base tint, roughness, metallic, clear coat, emissive intensity, and opacity." },
            ParamDoc { name_zh: "ElementalComp", name_en: "Elemental Traits", range: "7 Elements + Traits", default_val: "Default", desc_zh: "配置主/副元素、轻重等级、固化(不消耗)、可燃、导电与风场方向强度。", desc_en: "Configures primary/secondary element, weight class, solidified, combustible, conductive, and wind." },
            ParamDoc { name_zh: "LuauScriptComp", name_en: "Luau Script", range: "res://scripts/*.luau", default_val: "None", desc_zh: "绑定行为脚本 URI 与暴露的可视化参数字段，支持热重载。", desc_en: "Attaches a hot-reloadable Luau script and serialized inspector properties." },
        ],
        tips_zh: &[
            "编辑态下修改属性会记录到撤销栈；运行态下修改用于临时调试，停止后自动还原。",
        ],
        tips_en: &[
            "Edit-mode changes push onto Undo/Redo; Play-mode changes safely revert on Stop.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::WorldSettings,
        category: ToolDocCategory::LookDevAndRender,
        title_zh: "世界设置",
        title_en: "World Settings",
        tagline_zh: "场景级全局元数据、默认高斯烘焙分辨率、背景色与无损 PNG 截图导出。",
        tagline_en: "Scene-level metadata, default splat baking resolution, clear color, and lossless PNG export.",
        overview_zh: "控制当前打开场景的整体基础属性，包括程序化几何烘焙体素密度、默认背景色以及一键导出原生分辨率或像素超分 PNG 截图。",
        overview_en: "Configures active scene metadata, procedural SDF bake density, backdrop color, and native/upscaled PNG screenshot export.",
        diagram_caption_zh: "图解：场景元数据与体素精度 → 背景色/调色板基线 → 原生与超分无损 PNG 导出。",
        diagram_caption_en: "Schematic: Scene metadata & voxel bake resolution -> backdrop defaults -> native/upscaled PNG export.",
        workflow_zh: &[
            "调整「默认烘焙分辨率」控制全局 SDF 转高斯点的精细度（数值越小点越密）。",
            "修改背景色或绑定场景默认调色板，保存场景后随 .ron 文件持久生效。",
            "需要留档宣传图时直接点击导出原生 PNG 或整数倍超分 PNG。",
        ],
        workflow_en: &[
            "Tune Default Bake Resolution to balance SDF splat density and GPU budget.",
            "Set scene clear color and default palette, saved directly inside the scene RON file.",
            "Export crisp native-resolution or integer-upscaled PNG captures.",
        ],
        params: &[
            ParamDoc { name_zh: "场景名称", name_en: "Scene Name", range: "String", default_val: "Untitled", desc_zh: "写入场景文件头并在对象列表场景卡与窗口中展示。", desc_en: "Scene display metadata stored in SceneMeta." },
            ParamDoc { name_zh: "默认烘焙精度", name_en: "Default Bake Res", range: "0.03 ~ 0.30 m", default_val: "0.11 m", desc_zh: "程序化 SDF 实体未指定单独精度时采用的体素采样间距，越小越精细但高斯点数呈立方增长。", desc_en: "Default voxel spacing for procedural SDF splat baking (smaller = finer, cubic splat growth)." },
            ParamDoc { name_zh: "背景清屏色", name_en: "Background RGB", range: "Linear [0..1]³", default_val: "[0.09,0.10,0.13]", desc_zh: "天空盒关闭或透明背景时的视口清屏底色。", desc_en: "Fallback viewport clear color when sky rendering is disabled." },
        ],
        tips_zh: &[
            "白盒搭建阶段可将默认精度调大（如 0.14m）加快烘焙速度，最终出片再调细到 0.06~0.08m。",
        ],
        tips_en: &[
            "Use coarser default_res (~0.14m) while blocking out levels, then tighten to 0.06–0.08m for final lookdev.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::EnvironmentLighting,
        category: ToolDocCategory::LookDevAndRender,
        title_zh: "环境与光照",
        title_en: "Env & Light",
        tagline_zh: "太阳方向光、天空球渐变、IBL 环境间接光、阴影软硬与指数高度雾控制面板。",
        tagline_en: "Directional sun lighting, procedural sky dome, IBL ambient fill, shadows, and exponential height fog.",
        overview_zh: "一站式调节场景整体明暗氛围与时段（晨曦、正午、黄昏、月夜），并可一键定位或选中场景内的主光源实体。",
        overview_en: "Controls global scene illumination, time-of-day mood, ambient sky fill, directional shadows, and atmospheric height fog.",
        diagram_caption_zh: "图解：太阳方位角/仰角投射阴影 + 天空渐变 IBL 补光 + 指数高度雾大气散射。",
        diagram_caption_en: "Schematic: Sun azimuth/elevation rays + sky gradient IBL fill + exponential height fog.",
        workflow_zh: &[
            "先选择光照氛围预设快速定调，再微调太阳方位角（Azimuth）与仰角（Elevation）塑造明暗体块。",
            "提高环境补光或调整天顶/地平线色改善暗部死黑。",
            "打开高度雾并调节雾密度与起始距离，拉开前中后景层次感。",
        ],
        workflow_en: &[
            "Pick an atmosphere preset, then tune sun azimuth & elevation for strong shadow silhouettes.",
            "Balance sky/ground ambient bounce to prevent crushed shadows.",
            "Enable height fog and adjust density & start distance for atmospheric depth.",
        ],
        params: &[
            ParamDoc { name_zh: "太阳方位角 / 仰角", name_en: "Sun Azimuth / Elevation", range: "0~360° / -15~90°", default_val: "42° / 52°", desc_zh: "决定主方向光照射方向与阴影拉长比例。", desc_en: "Controls directional sunlight angle and shadow length." },
            ParamDoc { name_zh: "主光强度与色温", name_en: "Sun Intensity & Color", range: "0.0 ~ 10.0", default_val: "2.2", desc_zh: "控制直射光亮度与冷暖色偏，强直射搭配像素化风格可获得清脆亮暗二分。", desc_en: "Controls direct sunlight intensity and warm/cool tint." },
            ParamDoc { name_zh: "环境光 / IBL 强度", name_en: "Ambient / IBL Strength", range: "0.0 ~ 3.0", default_val: "0.45", desc_zh: "控制背光面间接天空反射亮度。", desc_en: "Controls shadow-side sky fill and ambient bounce." },
            ParamDoc { name_zh: "阴影强度与偏移", name_en: "Shadow Strength / Bias", range: "0~1 / 0~0.05", default_val: "0.85 / 0.004", desc_zh: "调节阴影浓度；若平面出现条纹痤疮请微增 Bias。", desc_en: "Controls shadow darkness and depth bias to eliminate shadow acne." },
            ParamDoc { name_zh: "高度雾密度与高度衰减", name_en: "Fog Density / Falloff", range: "0.0 ~ 0.5", default_val: "0.015", desc_zh: "控制远景雾气浓度与低洼处积雾效果。", desc_en: "Controls distance haze thickness and low-altitude mist falloff." },
        ],
        tips_zh: &[
            "在像素艺术管线下，仰角 45°~60° 配合稍冷的环境光色能让立体像素边缘最清晰。",
        ],
        tips_en: &[
            "In Pixel Art mode, 45°–60° sun elevation with cool ambient fill gives crisp readable silhouettes.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::PostProcess,
        category: ToolDocCategory::LookDevAndRender,
        title_zh: "后期处理",
        title_en: "Post Process",
        tagline_zh: "HDR 泛光 Bloom、色调映射、色彩分级、边缘轮廓线与胶片暗角/颗粒栈。",
        tagline_en: "HDR Bloom, ACES/Filmic tonemapping, color grading, depth/normal outlines, vignette, and film grain.",
        overview_zh: "在 3DGS 光照着色后的线性 HDR 图像上执行全屏后期特效，负责高光溢出、色调统一、复古像素抖动与画面氛围收尾。",
        overview_en: "Applies full-screen HDR post-processing passes after 3DGS shading for glow, color consistency, outlines, and retro styling.",
        diagram_caption_zh: "图解：HDR 线性输出 → Bloom 泛光提取 → ACES 色调映射与色彩分级 → 像素化/抖动/轮廓收尾。",
        diagram_caption_en: "Schematic: HDR linear buffer -> Bloom threshold -> ACES tonemap & grading -> Pixelation / Dither / Outlines.",
        workflow_zh: &[
            "首先设定曝光度与色调映射（推荐 ACES）保证亮部不过曝、暗部有细节。",
            "调节 Bloom 阈值与强度，让火/雷元素特效与自发光材质产生柔和光晕。",
            "最后按美术方向决定是否启用深度/法线轮廓线、暗角或色彩饱和度微调。",
        ],
        workflow_en: &[
            "Set Exposure and Tonemapper (ACES recommended) first to anchor dynamic range.",
            "Tune Bloom threshold and intensity so Fire/Lightning VFX and emissives glow cleanly.",
            "Optionally enable outlines, vignette, and color grading for cohesive art direction.",
        ],
        params: &[
            ParamDoc { name_zh: "曝光度 (EV)", name_en: "Exposure", range: "0.1 ~ 4.0", default_val: "1.0", desc_zh: "全局线性亮度乘数，优先于泛光与色调映射生效。", desc_en: "Global pre-tonemap exposure multiplier." },
            ParamDoc { name_zh: "Bloom 强度 / 阈值", name_en: "Bloom Intensity / Threshold", range: "0~2 / 0.2~4.0", default_val: "0.35 / 1.0", desc_zh: "仅亮度高于阈值的像素产生泛光；适当提高阈值可避免普通白面发糊。", desc_en: "Intensity and luminance cutoff for emissive bloom glow." },
            ParamDoc { name_zh: "色调映射器", name_en: "Tonemapper", range: "ACES / Filmic / Reinhard / None", default_val: "ACES", desc_zh: "将 HDR 高动态范围平滑压缩至显示器 sRGB 空间。", desc_en: "Compresses HDR radiance to display sRGB." },
            ParamDoc { name_zh: "饱和度 / 对比度 / 色温", name_en: "Saturation / Contrast / Temp", range: "0.0 ~ 2.0", default_val: "1.0 / 1.0 / 0.0", desc_zh: "微调画面整体色彩鲜艳度、反差与冷暖倾向。", desc_en: "Final color-grading adjustments." },
            ParamDoc { name_zh: "轮廓线强度", name_en: "Outline Strength", range: "0.0 ~ 1.0", default_val: "0.25", desc_zh: "基于深度与法线跳变勾勒物体边缘，强化 HD-2D 像素与赛璐璐辨识度。", desc_en: "Depth & normal edge outline strength for HD-2D/cel clarity." },
            ParamDoc { name_zh: "暗角 / 胶片颗粒", name_en: "Vignette / Grain", range: "0.0 ~ 1.0", default_val: "0.15 / 0.0", desc_zh: "压暗四角引导视觉焦点或叠加轻微复古纹理质感。", desc_en: "Edge darkening and subtle film noise." },
        ],
        tips_zh: &[
            "元素反应爆炸与闪电的高光感主要依赖 Bloom 强度（建议 0.30~0.55，阈值 0.95~1.2）。",
        ],
        tips_en: &[
            "Elemental Explosion and Lightning punch best with Bloom intensity 0.30–0.55 and threshold ~1.0.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::StyleAndPalette,
        category: ToolDocCategory::LookDevAndRender,
        title_zh: "风格与调色板",
        title_en: "Style & Palette",
        tagline_zh: "一键切换引擎渲染风格管线、3DGS 球谐阶数、高斯足迹形状与像素艺术调色板量化。",
        tagline_en: "Switch rendering pipelines (PBR, Pixel Art, Oil, Watercolor, Cel), 3DGS SH degree, footprint shapes, and palette quantization.",
        overview_zh: "SplaX 标志性的风格化高斯渲染核心控制台。可在 PBR 写实、HD-2D 像素艺术、雕塑油画、厚涂浮雕、冷压水彩与日漫赛璐璐之间实时无损切换。",
        overview_en: "Controls SplaX's stylized 3DGS pipeline: real-time presets for PBR, Pixel Art, Oil Paint, Impasto, Watercolor, and Cel shading plus SH and palette controls.",
        diagram_caption_zh: "图解：调色板量化色阶 + 球谐阶数 SH (0~3) + 高斯足迹形态 → 六大实时风格化管线。",
        diagram_caption_en: "Schematic: Palette ramp + SH degree + splat footprint shape -> 6 real-time stylized pipelines.",
        workflow_zh: &[
            "点击顶部一键预设切换整套画风（像素艺术 / PBR / 油画 / 水彩 / 赛璐璐）。",
            "调节「像素缩放倍率」与「Bayer 透明抖动」精修像素颗粒大小与边缘过渡。",
            "调整「高斯缩放」「球谐阶数」「足迹形状」定制笔触质感。",
        ],
        workflow_en: &[
            "Use one-click style presets to switch the entire rendering look instantaneously.",
            "Adjust Pixel Scale and Bayer Dither to craft crisp pixel-art texel density.",
            "Tune Splat Scale, SH Degree, and Footprint Shape for bespoke painterly/crystalline strokes.",
        ],
        params: &[
            ParamDoc { name_zh: "渲染管线模式", name_en: "Pipeline Mode", range: "PBR / Pixel / Oil / Impasto / Watercolor / Cel", default_val: "Pixel (HDR→Pixel)", desc_zh: "决定着色、量化与后处理融合顺序的顶层画风管线。", desc_en: "Top-level stylized rendering pipeline." },
            ParamDoc { name_zh: "高斯缩放", name_en: "Splat Scale", range: "0.25 ~ 2.50", default_val: "1.00", desc_zh: "统一放大或缩小所有 3D 高斯椭球半径；过小出现孔洞，过大边缘偏糊。", desc_en: "Global 3D Gaussian splat radius multiplier." },
            ParamDoc { name_zh: "球谐最高阶数 (SH)", name_en: "Max SH Degree", range: "0 ~ 3", default_val: "3", desc_zh: "控制 3DGS 视角相关高光反射精度；0 阶最省性能且无视角闪烁。", desc_en: "Spherical Harmonics degree for view-dependent reflectance (0 = diffuse only, 3 = full)." },
            ParamDoc { name_zh: "足迹形状 / 柔化度", name_en: "Footprint / Softness", range: "Gaussian/Disc/Star/Diamond", default_val: "Default / 0.04", desc_zh: "改变单个高斯点的渲染轮廓，适合油画厚涂或星芒/菱形像素特效。", desc_en: "Overrides per-splat alpha footprint kernel." },
            ParamDoc { name_zh: "像素缩放倍率", name_en: "Pixel Scale Factor", range: "1 ~ 8x", default_val: "3x", desc_zh: "虚拟像素分辨率的整数缩小倍数，越大像素块越明显复古。", desc_en: "Integer downscale factor for crisp pixel-art rendering." },
            ParamDoc { name_zh: "Bayer 透明抖动", name_en: "Bayer Alpha Dither", range: "Bool", default_val: "true", desc_zh: "用有序抖动替代半透明柔边，还原经典 HD-2D 像素半透质感。", desc_en: "Replaces smooth alpha blending with ordered Bayer dithering." },
        ],
        tips_zh: &[
            "像素艺术模式建议配合正交相机 + 整数像素倍率（2x~4x）避免亚像素闪烁。",
        ],
        tips_en: &[
            "Pair Pixel Art mode with Orthographic camera and integer scale (2x–4x) to avoid pixel shimmer.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::GraphicsSettings,
        category: ToolDocCategory::LookDevAndRender,
        title_zh: "图形设置",
        title_en: "Graphics Settings",
        tagline_zh: "渲染画质档位、阴影分辨率、3DGS LOD 预算与性能保护配置。",
        tagline_en: "Quality tiers, shadow resolution, 3DGS LOD budgets, and performance protection settings.",
        overview_zh: "统一调节影响 GPU 帧率与显存占用的底层渲染质量参数，方便在开发期快速模拟低/中/高/超高画质档位。",
        overview_en: "Controls GPU quality/performance trade-offs including shadow maps, render scale, splat LOD thresholds, and VSync.",
        diagram_caption_zh: "图解：画质档位预设 → 渲染分辨率/阴影/抗锯齿 → 3DGS 动态 LOD 稳帧预算。",
        diagram_caption_en: "Schematic: Quality presets -> render scale & shadows -> 3DGS LOD splat budget.",
        workflow_zh: &[
            "切换 Low / Medium / High / Ultra 一键预设验证目标硬件帧率表现。",
            "大场景高斯点数超百万时，调低最大点预算或启用 Chunk LOD 距离剔除。",
        ],
        workflow_en: &[
            "Switch Low/Medium/High/Ultra presets to test target hardware budgets.",
            "Lower splat budget or tighten Chunk LOD bias when scenes exceed 1M+ splats.",
        ],
        params: &[
            ParamDoc { name_zh: "画质预设档位", name_en: "Quality Preset", range: "Low / Med / High / Ultra", default_val: "High", desc_zh: "联动配置阴影、后处理采样与 LOD 精细度。", desc_en: "Master quality tier updating shadow, post, and LOD settings." },
            ParamDoc { name_zh: "渲染分辨率比例", name_en: "Render Scale", range: "0.5 ~ 2.0", default_val: "1.0", desc_zh: "控制内部渲染缓冲相对窗口像素的缩放比例。", desc_en: "Internal framebuffer resolution scale factor." },
            ParamDoc { name_zh: "阴影贴图尺寸", name_en: "Shadow Map Size", range: "512 ~ 4096", default_val: "2048", desc_zh: "越高阴影边缘越锐利，但阴影 Pass 耗时与显存增加。", desc_en: "Directional shadow map resolution." },
            ParamDoc { name_zh: "Chunk LOD 偏置", name_en: "Chunk LOD Bias", range: "0.25 ~ 4.0", default_val: "1.0", desc_zh: "控制远距离 .spxg2 分块资产切换到粗层级高斯点的距离阈值。", desc_en: "Scales distance at which .spxg2 chunks transition to coarser LODs." },
        ],
        tips_zh: &[
            "配合「性能剖析」面板查看 3DGS Sort/Raster 耗时，能快速定位是点数过多还是分辨率过高。",
        ],
        tips_en: &[
            "Pair with Profiler to distinguish splat-count bottlenecks from fill-rate bottlenecks.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::ElementDebugger,
        category: ToolDocCategory::GameplayAndSim,
        title_zh: "元素反应台",
        title_en: "Element Debugger (GAS)",
        tagline_zh: "7 元素交互矩阵、13 种元素反应 GAS 数值/VFX/物理/音效编排器与实时双视图预览台。",
        tagline_en: "7×7 elemental matrix, 13-reaction GAS/VFX/Physics/Audio orchestrator, and dual-mode sandbox preview.",
        overview_zh: "用于策划与美术零代码编排全部 13 种元素反应（爆炸、燃烧1/2级、扩散、导电、蒸发、熄灭、霜冻、冰冻、液化、液化+熄灭、茂盛、播种）与 7 种元素画笔抛射体形态，所有修改保存至 res://data/element_skills.ron。",
        overview_en: "Data-driven GAS orchestrator for all 13 elemental reactions, 7×7 matrix overrides, and brush projectile silhouettes persisted to res://data/element_skills.ron.",
        diagram_caption_zh: "图解：7×7 元素配对矩阵 → 13 种反应规则与开关 [✓] → GAS/VFX/物理/工程音频绑定 → 渲染效果↔抽象逻辑双视图预览。",
        diagram_caption_en: "Schematic: 7×7 matrix -> 13 reaction specs [✓] -> GAS/VFX/Physics/Project SFX -> Rendered/Logic dual preview.",
        workflow_zh: &[
            "左侧「元素反应清单 (13)」每行左侧的勾选框 [✓] 是该反应的全局启用开关：勾选启用、取消勾选则全局禁用该反应。",
            "选中任意反应后，右侧「实时 3D 预览窗」默认直接显示渲染效果；单击画布任意处可在「渲染效果」与「抽象逻辑」之间一键切换。",
            "点击顶部「▶ 试播此反应」会在隔离沙盒预览窗内重播完整特效与音效，绝不污染当前编辑场景。",
            "调参完毕后点击「保存配置」写入 res://data/element_skills.ron。",
        ],
        workflow_en: &[
            "Each row's left checkbox [✓] in Reactions (13) is the global master enable/disable toggle for that reaction rule.",
            "The live preview defaults to Rendered 3DGS FX; single-click the canvas to toggle Abstract Logic blueprint mode.",
            "Clicking '▶ Preview FX & GAS' safely replays inside the isolated sandbox without touching your active scene.",
            "Click 'Save Config' to persist changes to res://data/element_skills.ron.",
        ],
        params: &[
            ParamDoc { name_zh: "左侧勾选框 [✓] (启用反应)", name_en: "Enabled Checkbox", range: "Bool", default_val: "true", desc_zh: "该元素反应规则的全局总开关；取消勾选后游戏运行中即使满足元素组合也不会触发该反应。", desc_en: "Global master on/off switch for this ReactionKind rule." },
            ParamDoc { name_zh: "防重入冷却 / 半径倍率 / 时长倍率", name_en: "Cooldown / Radius / Duration", range: "0~30s / 0.1~4x / 0.1~5x", default_val: "各反应默认", desc_zh: "控制反应冷却、爆炸/导电/蔓延半径缩放与燃烧/霜冻/冰冻持续时间倍率。", desc_en: "Per-entity cooldown and radius/duration scale multipliers." },
            ParamDoc { name_zh: "消耗非固化 / 链式传播 / 衍生实体", name_en: "Consume / Chain / Secondary", range: "3× Bool", default_val: "true", desc_zh: "控制非固化目标是否被消耗、是否允许导电/火星链式传播、是否生成蒸汽云/水滩/草芽等衍生物。", desc_en: "Toggles target consumption, chain spread, and secondary entity spawning." },
            ParamDoc { name_zh: "必需/阻止标签门 (GAS Gate)", name_en: "Required / Blocked Tags", range: "Vec<Tag>", default_val: "Empty", desc_zh: "目标实体必须具备所有必需标签且不含任何阻止标签（如 State.Immune.Explode）才允许触发。", desc_en: "GAS tag gating controlling which targets can receive the reaction." },
            ParamDoc { name_zh: "GAS 属性修改器与 AoE", name_en: "GAS Attribute & AoE", range: "Instant/Timed/Inf", default_val: "Health/MoveSpeed", desc_zh: "配置瞬发/持续/周期 DoT/HoT 数值改动（如爆炸 -35 Health、冰冻 ×0.15 MoveSpeed）与授予状态标签。", desc_en: "Configures GAS GameplayEffect policy, attribute modifier, periodic ticks, AoE broadcast, and granted tags." },
            ParamDoc { name_zh: "VFX 配方 / 闪电弧 / 微碎屑", name_en: "VFX / Arcs / Debris", range: "Recipe / Bool / 0~48", default_val: "内置配方", desc_zh: "绑定粒子配方、3D 锯齿电弧、物理弹跳微碎屑与材质受击自发光闪光。", desc_en: "Binds VFX recipe, 3D lightning arcs, bouncing micro-debris, and material flash." },
            ParamDoc { name_zh: "物理爆破 / 火星 / 水花 / 风冲", name_en: "Blast / Sparks / Water / Wind", range: "0~80 / 0~48 / 0~2 / 0~40", default_val: "各反应默认", desc_zh: "触发刚体与 MPM 径向冲击波、弹跳余烬、浅水倾倒与瞬态 3D 风场冲量。", desc_en: "Couples reaction output into rigid/MPM blast, ember sparks, shallow water flow, and wind impulses." },
            ParamDoc { name_zh: "空间音频事件 / 音频文件 / 音量", name_en: "Audio Event / File / Volume", range: "Event / res:// URI / 0~2", default_val: "工程按需配置", desc_zh: "在工程的 res://data/element_skills.ron 中为各反应绑定工程音频文件（如 res://audio/elements/explode.wav）或 Wwise 事件；引擎仅提供通用空间音频播放与试听能力。", desc_en: "Bind project-owned audio files (e.g. res://audio/elements/*.wav) or Wwise events in res://data/element_skills.ron; the engine provides generic spatial playback and audition." },
            ParamDoc { name_zh: "震屏振幅/时长 & 手柄震动", name_en: "Camera Shake & Rumble", range: "Amp 0~2 / Lo,Hi 0~1", default_val: "视反应强度", desc_zh: "配置反应爆发瞬间的相机震动打击感与双马达手柄震动反馈。", desc_en: "Camera trauma shake and dual-motor haptic feedback." },
        ],
        tips_zh: &[
            "预览窗操作：单击切换「渲染效果 ↔ 抽象逻辑」，左键拖拽旋转，右键平移，滚轮缩放，双击重播。",
            "反应音效资产归属游戏工程（res://audio/elements/*.wav 与 res://data/element_skills.ron），勾选预览条「音效」后即可实时试听工程音效；替换 WAV 后按 Ctrl+R 即可热刷新。",
        ],
        tips_en: &[
            "Preview canvas: click to toggle Rendered vs Abstract Logic, LMB drag orbit, RMB pan, scroll zoom, double-click replay.",
            "Reaction SFX belong to your project (res://audio/elements/*.wav in res://data/element_skills.ron); press Ctrl+R to hot-reload updated audio files.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::Character3CTool,
        category: ToolDocCategory::GameplayAndSim,
        title_zh: "角色 3C 调参台",
        title_en: "Character 3C Tool",
        tagline_zh: "角色移动手感（Character）、原神式弹簧臂相机（Camera）与操作响应（Control）专调工作台。",
        tagline_en: "Dedicated workbench for Character locomotion, Genshin-style SpringArm Camera feel, and Control responsiveness.",
        overview_zh: "集中调试主角移动速度、加减速、土狼时间、跳跃缓冲、转向平滑度以及第三人称鼠标跟随相机、碰撞防穿墙（快收慢放）与元素画笔手感，支持实时在运行态边跑边调并持久化回写场景。",
        overview_en: "Live-tune character speed, acceleration, coyote time, jump buffering, third-person mouse-orbit SpringArm camera collision recovery, and brush controls.",
        diagram_caption_zh: "图解：左——跳跃抛物线、土狼时间与预输入缓冲；右——原神式弹簧臂遇墙快速拉近、离开后平滑恢复。",
        diagram_caption_en: "Schematic: Left = jump parabola with coyote/buffer windows; Right = SpringArm fast pull-in & smooth recovery.",
        workflow_zh: &[
            "按 F5 进入运行态操控角色，在 3C 面板实时拖动参数立即感受手感变化。",
            "开启「写回编辑态」后，运行态调满意的参数会同步保存回场景组件，停止后不会丢失。",
            "使用书签传送功能在多个测试地形（台阶、窄廊、斜坡）之间一键往返验证。",
        ],
        workflow_en: &[
            "Enter Play (F5) and tune sliders live while running, jumping, and orbiting.",
            "Enable 'Persist to Edit' so tuned values survive Stop Play.",
            "Use telemetry metrics and teleport bookmarks to verify jump heights and camera corridors.",
        ],
        params: &[
            ParamDoc { name_zh: "移动速度 / 加速度 / 减速度", name_en: "Move Speed / Accel / Decel", range: "1~25 m/s / 5~120", default_val: "6.5 / 32 / 38", desc_zh: "决定起步响应与急停干脆度；高减速度可消除脚底打滑感。", desc_en: "Controls base walk/run speed, startup snappiness, and braking crispness." },
            ParamDoc { name_zh: "跳跃初速 / 重力 / 下落倍率", name_en: "Jump Speed / Gravity / Fall Mul", range: "2~25 / 5~45 / 1~3x", default_val: "9.2 / 22 / 1.35x", desc_zh: "增大下落重力倍率可消除飘浮感，让跳跃落地利落有分量。", desc_en: "Higher fall gravity multiplier removes floatiness for crisp platforming." },
            ParamDoc { name_zh: "土狼时间 / 跳跃预输入", name_en: "Coyote Time / Jump Buffer", range: "0.0 ~ 0.35 s", default_val: "0.12s / 0.12s", desc_zh: "离地瞬间宽限起跳与落地前提前按跳自动衔接，大幅提升操作容错。", desc_en: "Grace window after stepping off ledges and pre-landing jump buffering." },
            ParamDoc { name_zh: "弹簧臂距离 / 俯仰角限位", name_en: "SpringArm Dist / Pitch Clamp", range: "1.5~16m / -65°~80°", default_val: "6.5m / -35°~68°", desc_zh: "控制第三人称默认视距与上下仰俯限位。", desc_en: "Nominal follow distance and vertical orbit angle limits." },
            ParamDoc { name_zh: "相机碰撞拉近 / 恢复速度", name_en: "Collision Pull-In / Recover", range: "1~40 / 0.5~15", default_val: "快收 / 慢放平滑", desc_zh: "撞墙瞬间快速收缩防穿模，离开遮挡后经短暂滞回再柔和拉远，杜绝抖动。", desc_en: "Fast damped pull-in on wall contact with hysteresis and smooth zoom-back recovery." },
            ParamDoc { name_zh: "鼠标灵敏度 / 转向阻尼", name_en: "Mouse Sensitivity / Turn Damp", range: "0.05~2.0 / 1~30", default_val: "0.22 / 12.0", desc_zh: "控制鼠标水平/垂直旋转相机速度与角色面向移动方向的平滑转身。", desc_en: "Mouse look sensitivity and character yaw turn damping." },
        ],
        tips_zh: &[
            "建议配合 RunTime 顶部「相机调试」开关观察弹簧臂射线命中点与目标轨迹。",
        ],
        tips_en: &[
            "Enable Camera Debug in RunTime to visualize SpringArm obstacle hits and eye trail.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::PhysicsWorkbench,
        category: ToolDocCategory::GameplayAndSim,
        title_zh: "物理工作台",
        title_en: "Physics Workbench",
        tagline_zh: "刚体、布料丝带、浅水流、余烬粒子、MPM 软体与 3D 风场多物理域联调台。",
        tagline_en: "Multi-domain physics workbench for Rigid Bodies, Cloth/Ribbons, Shallow Water, Embers, MPM, and 3D Wind.",
        overview_zh: "集中控制全局重力、子步精度、休眠阈值、环境风场，并提供一键投放测试刚体、触发爆破冲量、倾倒水流与播撒余烬的快捷沙盒工具。",
        overview_en: "Configures global gravity, solver substeps, ambient wind, and one-click spawn tools for test rigid bodies, blasts, water pours, and fire embers.",
        diagram_caption_zh: "图解：刚体/SDF 碰撞 ↔ XPBD 布料丝带 ↔ 浅水流/MPM 软体 ↔ 3D 风场与爆破双向耦合。",
        diagram_caption_en: "Schematic: Rigid/SDF <-> XPBD Cloth/Ribbon <-> Shallow Water/MPM <-> 3D Wind & Blast coupling.",
        workflow_zh: &[
            "调节重力、子步迭代数与全局风向风速，实时观察场景内物理实体响应。",
            "给选中实体一键挂载刚体/布料/水体等预设物理配置。",
            "运行态下可使用单步推进（Single Step）逐帧排查碰撞穿插与受力曲线。",
        ],
        workflow_en: &[
            "Tune gravity, solver substeps, and ambient wind live.",
            "Attach physics presets to the selected entity with one click.",
            "Use Single Step during Play mode to diagnose contacts frame by frame.",
        ],
        params: &[
            ParamDoc { name_zh: "全局重力向量", name_en: "Gravity", range: "Vec3 (m/s²)", default_val: "[0, -9.81, 0]", desc_zh: "影响全部动态刚体、布料、水花与碎片粒子的加速度。", desc_en: "Global gravity vector applied to all dynamic domains." },
            ParamDoc { name_zh: "物理子步数 / 迭代次数", name_en: "Substeps / Iterations", range: "1~8 / 1~24", default_val: "2 / 6", desc_zh: "增加子步可显著提升高速碰撞与布料绳索稳定性，但会增加 CPU 耗时。", desc_en: "Higher substeps stabilize fast collisions and XPBD constraints." },
            ParamDoc { name_zh: "环境风向 / 风速 / 阵风", name_en: "Ambient Wind Dir/Speed/Gust", range: "Vec3 / 0~30 / 0~15", default_val: "[1,0,0] / 2.5 / 1.0", desc_zh: "驱动植被摇曳、丝带飘动、烟雾粒子飘移与火元素扩散方向。", desc_en: "Drives foliage sway, cloth ribbons, smoke drift, and elemental wind interaction." },
            ParamDoc { name_zh: "测试爆破半径 / 力度", name_en: "Blast Radius / Strength", range: "1~20m / 1~80", default_val: "5.0m / 18.0", desc_zh: "在相机/主角前方产生径向冲击波，测试刚体击飞与可破坏体破碎。", desc_en: "Radial impulse burst for testing ragdolls, rigid stacks, and destructibles." },
        ],
        tips_zh: &[
            "若动态刚体静止后仍在微抖，可适当提高线性/角速度休眠阈值或增加子步数。",
        ],
        tips_en: &[
            "If resting bodies jitter, slightly raise sleep thresholds or increase solver substeps.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::AudioMixer,
        category: ToolDocCategory::AnimAudioInput,
        title_zh: "音频混音器",
        title_en: "Audio Mixer",
        tagline_zh: "多总线混音台（Master/SFX/Music/Ambient/UI）、3D 遮挡声学与 Wwise/原生事件调试。",
        tagline_en: "Multi-bus audio mixer (Master/SFX/Music/Ambient/UI), 3D occlusion/reverb acoustics, and Wwise/native event monitor.",
        overview_zh: "管理引擎音频后端（自动/原生 AudioServer/Wwise SDK）、五条混音总线推子与静音/独奏、DSP 混响滤波以及实时事件触发日志。",
        overview_en: "Monitors live voices, bus gain/mute/solo faders, DSP effects, spatial occlusion, and event dispatch logs.",
        diagram_caption_zh: "图解：五路混音总线推子与实时电平表 + 3D 空间衰减/遮挡低通 + Wwise/程序合成器双路径。",
        diagram_caption_en: "Schematic: 5 bus faders & VU meters + 3D spatial occlusion LPF + Wwise/procedural synth routing.",
        workflow_zh: &[
            "调节 Master / SFX / Music / Ambient / UI 总线分贝增益，实时查看电平峰值表。",
            "点击事件列表中的测试按钮直接试听 Wwise 事件、工程 res:// 音频资产或基础合成器测试音。",
            "配合 3D 声源组件与房间混响区验证墙体遮挡低通衰减效果。",
        ],
        workflow_en: &[
            "Balance Master/SFX/Music/Ambient/UI bus gains while monitoring live peak meters.",
            "Audition built-in event mappings or procedural synth presets directly from the panel.",
            "Inspect live 3D voice attenuation, obstruction, and reverb room sends.",
        ],
        params: &[
            ParamDoc { name_zh: "音频后端模式", name_en: "Audio Backend", range: "Auto / Native / Wwise / Null", default_val: "Auto", desc_zh: "优先尝试加载动态 Wwise SDK，无 SDK 时无缝回落到纯 Rust 原生混音器与语义仿真。", desc_en: "Selects Wwise native bridge or pure-Rust AudioServer with Wwise semantic emulation." },
            ParamDoc { name_zh: "总线增益 (dB) / 静音 / 独奏", name_en: "Bus Gain / Mute / Solo", range: "-60 ~ +12 dB", default_val: "0.0 dB", desc_zh: "分级控制各音频通道响度，支持快速隔离排查问题音轨。", desc_en: "Per-bus gain attenuation, mute, and solo controls." },
            ParamDoc { name_zh: "3D 遮挡低通截止频率", name_en: "Occlusion LPF Cutoff", range: "300 ~ 20000 Hz", default_val: "动态计算", desc_zh: "声源被墙体遮挡时自动衰减高频，营造隔墙闷声空间感。", desc_en: "Automatically muffles occluded 3D sources through low-pass filtering." },
            ParamDoc { name_zh: "全局 RTPC 调制", name_en: "Global RTPC", range: "Key -> f32", default_val: "Empty", desc_zh: "实时动态调制匹配事件的音高（Pitch）与响度（Volume dB）。", desc_en: "Real-time parameter control modulating event pitch and volume." },
        ],
        tips_zh: &[
            "支持通过 VFS 直接播放工程内 res://audio/*.wav|ogg|mp3|flac 音频资产（打包 .splaxpak 同样生效），修改音频文件后按 Ctrl+R 即可清缓存热重载。",
        ],
        tips_en: &[
            "Supports streaming project res://audio/*.wav|ogg|mp3|flac assets directly via VFS (including .splaxpak builds); press Ctrl+R to clear decoded cache and hot-reload.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::InputDebugger,
        category: ToolDocCategory::AnimAudioInput,
        title_zh: "增强输入",
        title_en: "Enhanced Input",
        tagline_zh: "虚幻风格上下文优先级栈（IMC）、输入动作（InputAction）、触发器与手柄震动监视器。",
        tagline_en: "UE5-style Input Mapping Context priority stack, InputActions, triggers/modifiers, and live rebinding debugger.",
        overview_zh: "实时可视化当前按键/鼠标/手柄摇杆值、已激活的映射上下文优先级以及各 InputAction 的触发状态，支持运行时交互式改键。",
        overview_en: "Visualizes raw hardware state, prioritized InputMappingContexts, action trigger phases (Started/Triggered/Completed), and interactive key rebinding.",
        diagram_caption_zh: "图解：物理外设 → IMC 优先级映射栈 → 触发器/死区修饰 → InputAction 驱动角色与脚本。",
        diagram_caption_en: "Schematic: Hardware devices -> prioritized IMC stack -> Triggers & Deadzones -> InputActions.",
        workflow_zh: &[
            "按下键盘/鼠标/手柄，在实时监视器中确认对应 InputAction 数值与触发阶段。",
            "检查 IMC 栈优先级，确认 UI 菜单打开时正确屏蔽底层 Gameplay 移动输入。",
            "点击任意绑定旁的「重新绑定」按键即时测试自定义键位。",
        ],
        workflow_en: &[
            "Press keys/buttons/sticks to inspect live InputAction values and trigger states.",
            "Verify IMC priority ordering so UI contexts cleanly mask gameplay actions.",
            "Click Rebind on any mapping to interactively test custom keybindings.",
        ],
        params: &[
            ParamDoc { name_zh: "映射上下文优先级", name_en: "IMC Priority", range: "i32", default_val: "0 (高优先覆盖)", desc_zh: "高优先级上下文先消费按键事件，可隔离菜单、过场与战斗操控。", desc_en: "Higher-priority contexts consume conflicting keys first." },
            ParamDoc { name_zh: "触发器类型", name_en: "Trigger Kind", range: "Down/Pressed/Released/Hold/Tap", default_val: "Down", desc_zh: "定义按住、点按、长按蓄力等动作判定条件。", desc_en: "Defines when an InputAction fires (tap, hold threshold, pulse, chord)." },
            ParamDoc { name_zh: "死区 / 轴缩放 / 反转", name_en: "Deadzone / Scale / Invert", range: "0~0.5 / ±10 / Bool", default_val: "0.15 / 1.0", desc_zh: "消除手柄摇杆漂移并调整视角或移动轴向灵敏度。", desc_en: "Filters analog stick drift and scales/inverts axis response." },
        ],
        tips_zh: &[
            "Luau 脚本通过 ctx.input.action_value(...) 直接读取增强输入动作，天然兼容键鼠与手柄。",
        ],
        tips_en: &[
            "Luau scripts read InputActions via ctx.input.action_value(...) seamlessly across keyboard and gamepad.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::Timeline,
        category: ToolDocCategory::AnimAudioInput,
        title_zh: "动画时间轴",
        title_en: "Anim Timeline",
        tagline_zh: "骨骼与关键帧动画轨道编辑器、曲线插值预览与编辑态实时姿态试播。",
        tagline_en: "Skeletal & keyframe animation track editor with curve interpolation and live Edit-mode pose scrubbing.",
        overview_zh: "用于检视与编辑实体的骨骼动画片段、关键帧变换、动画混合权重与触发事件点；拖动时间指针可在编辑态直接实时驱动 3D 视口内的蒙皮高斯姿态。",
        overview_en: "Scrubs skeletal clips, edits keyframes and easing curves, and previews skinned Gaussian poses directly in Edit mode.",
        diagram_caption_zh: "图解：骨骼位移/旋转/缩放关键帧菱形节点 + 红色时间指针实时拖拽预览。",
        diagram_caption_en: "Schematic: Bone position/rotation/scale keyframe diamonds + live scrubbing playhead.",
        workflow_zh: &[
            "选中带骨骼或动画组件的实体，在时间轴选择目标动画片段。",
            "拖动红色播放头或点击播放预览蒙皮高斯变形效果。",
            "增删关键帧并切换线性/贝塞尔缓动曲线精调动作节奏。",
        ],
        workflow_en: &[
            "Select an animated/skinned entity and pick a clip in Timeline.",
            "Drag the playhead or hit Play to inspect live Edit-mode deformation.",
            "Insert/move keyframes and adjust interpolation tangents.",
        ],
        params: &[
            ParamDoc { name_zh: "播放时间 / 总时长", name_en: "Current Time / Duration", range: "0.0 ~ Duration (s)", default_val: "0.0 s", desc_zh: "当前预览游标位置，支持循环或单次播放。", desc_en: "Current scrub cursor position in seconds." },
            ParamDoc { name_zh: "播放速率", name_en: "Playback Speed", range: "0.1x ~ 4.0x", default_val: "1.0x", desc_zh: "慢放检查动作细节或快进核对衔接。", desc_en: "Time-scale multiplier for animation preview." },
            ParamDoc { name_zh: "插值曲线模式", name_en: "Interpolation", range: "Step / Linear / Cubic", default_val: "Cubic", desc_zh: "控制关键帧之间的过渡平滑度；像素风逐帧感推荐 Step 阶跃。", desc_en: "Easing mode between keys (use Step for snappy pixel-art stop-motion)." },
        ],
        tips_zh: &[
            "退出预览或进入 Play 模式时会自动重置骨骼预览状态，不会污染原静态绑定姿态。",
        ],
        tips_en: &[
            "Clearing preview or entering Play automatically restores the rest bind pose cleanly.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::Sequencer,
        category: ToolDocCategory::AnimAudioInput,
        title_zh: "定序器",
        title_en: "Sequencer",
        tagline_zh: "多轨道实时过场动画（Cutscene）导演工具：运镜切镜、实体变换、音频、后处理与脚本事件。",
        tagline_en: "Multi-track real-time cinematic Sequencer for camera cuts, actor transforms, audio cues, post-process, and script events.",
        overview_zh: "以电影级多轨道时间线编排开场动画、BOSS 登场与剧情演出，支持编辑态拖条实时接管视口相机预览成片效果。",
        overview_en: "Authors in-engine cutscenes combining camera cuts, entity animation tracks, sound cues, post-process ramps, and Luau triggers.",
        diagram_caption_zh: "图解：相机切镜 / 变换动画 / 事件触发 / 音频多轨道协同 + 时间指针实时运镜预览。",
        diagram_caption_en: "Schematic: Multi-track Camera Cut / Transform / Event / Audio lanes with live scrub preview.",
        workflow_zh: &[
            "新建或选中带 SequencerComp 的过场实体，添加相机切镜、实体移动与音频轨道。",
            "在时间轴上打关键帧，拖动播放头即可在视口实时预览运镜与后期转场。",
            "勾选「进入运行态自动播放」或通过 Luau 脚本按剧情节点触发。",
        ],
        workflow_en: &[
            "Create or select a Sequencer entity and add Camera, Transform, Event, and Audio tracks.",
            "Author keyframes and scrub the playhead for instant viewport camera preview.",
            "Enable Auto-Play on start or trigger playback from Luau scripts.",
        ],
        params: &[
            ParamDoc { name_zh: "帧率 (FPS) / 总时长", name_en: "Frame Rate / Length", range: "24~60 FPS / 0.5~600s", default_val: "30 FPS / 10s", desc_zh: "时间标尺吸附粒度与过场总长度。", desc_en: "Timeline snap frame rate and total sequence duration." },
            ParamDoc { name_zh: "自动播放 / 循环", name_en: "Auto Play / Loop", range: "Bool / Bool", default_val: "false / false", desc_zh: "控制进入 Play 模式时是否自动启动及播完是否循环。", desc_en: "Controls auto-start on Play entry and looping behavior." },
            ParamDoc { name_zh: "相机混合时长", name_en: "Camera Blend Time", range: "0.0 ~ 5.0 s", default_val: "0.35 s", desc_zh: "切镜或退出过场交还角色相机时的平滑过渡时间。", desc_en: "Smooth transition duration between camera cuts." },
        ],
        tips_zh: &[
            "预览完毕可点击「还原编辑视图」立即释放过场预览相机控制权。",
        ],
        tips_en: &[
            "Click Reset Preview to immediately return viewport camera control after scrubbing.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::ContentBrowser,
        category: ToolDocCategory::AssetsAndDiagnostics,
        title_zh: "内容浏览器",
        title_en: "Content Browser",
        tagline_zh: "工程虚拟文件系统（res://）全资产浏览、过滤、导入、拖放实例化与资源管理。",
        tagline_en: "Project VFS (res://) asset browser supporting filtering, drag-drop instantiation, import, and folder bookmarks.",
        overview_zh: "以缩略图网格或列表方式浏览工程内所有场景、预制体、Luau 脚本、3DGS 模型（.spxg2/.ply/.glb）、贴图、VFX 配方、音频与文档，支持 Ctrl+Space 随时以底部抽屉呼出。",
        overview_en: "Browse scenes, prefabs, Luau scripts, 3DGS/mesh models, textures, VFX recipes, audio, and docs with drag-to-viewport spawning and Ctrl+Space quick drawer.",
        diagram_caption_zh: "图解：工程 res:// 目录树 → 类型彩色标签过滤 → 拖拽至视口/属性面板直接绑定或生成。",
        diagram_caption_en: "Schematic: Project res:// tree -> color-coded asset filters -> drag-drop into Viewport or Inspector.",
        workflow_zh: &[
            "按顶部彩色类型标签（场景/预制体/脚本/模型/特效/音频）快速筛查目标资产。",
            "双击资产在「资产查看器」中预览详情；将模型或预制体直接拖进视口即可落地生成。",
            "点击「导入」可导入外部 GLB/OBJ/PLY/SKP 模型并自动转换为高斯点云资产。",
        ],
        workflow_en: &[
            "Filter assets by color-coded type pills or instant filename search.",
            "Double-click to inspect in Asset Viewer, or drag models/prefabs directly into Viewport.",
            "Use Import to ingest external GLB/OBJ/PLY/SKP assets and convert to 3DGS.",
        ],
        params: &[
            ParamDoc { name_zh: "资产类型过滤", name_en: "Asset Kind Filter", range: "11 Asset Types", default_val: "All", desc_zh: "按场景、预制体、脚本、模型/高斯、纹理、VFX、定序器、音频、输入、文档过滤。", desc_en: "Filters directory view by asset category." },
            ParamDoc { name_zh: "缩略图尺寸滑条", name_en: "Thumbnail Size", range: "48 ~ 160 px", default_val: "84 px", desc_zh: "调节网格卡片大小，或切换紧凑列表视图。", desc_en: "Adjusts tile preview scale or switches to compact list view." },
            ParamDoc { name_zh: "收藏夹快捷路径", name_en: "Favorite Folders", range: "Path List", default_val: "scenes/scripts/whiteboxes", desc_zh: "一键直达高频工作目录。", desc_en: "Pinned sidebar shortcuts to frequently accessed directories." },
        ],
        tips_zh: &[
            "在任意位置按 Ctrl+Space 即可像 UE5 一样从底部滑出浮动内容抽屉，选完自动收起。",
            "外部替换贴图、模型、脚本、音频或特效文件后，直接按 Ctrl+R 即可热刷新全部工程资产与缩略图，无需重启引擎。",
        ],
        tips_en: &[
            "Press Ctrl+Space anywhere to toggle the floating UE5-style Content Drawer.",
            "Press Ctrl+R at any time (Unity-style Refresh) to reload externally modified models, textures, scripts, audio, VFX, and thumbnails without restarting Studio.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::AssetViewer,
        category: ToolDocCategory::AssetsAndDiagnostics,
        title_zh: "资产查看器",
        title_en: "Asset Viewer",
        tagline_zh: "多格式资产检视器：3DGS 旋转转盘、音频波形频谱、Luau 脚本代码、Markdown 文档与依赖关系。",
        tagline_en: "Unified asset inspector with 3DGS interactive turntable, audio waveform/spectrum, Luau/RON source, and dependency links.",
        overview_zh: "在内容浏览器双击任意资产即可在此打开多页签检视，支持 3D 点云交互旋转、音频试听、元数据与关联场景一键跳转。",
        overview_en: "Multi-tab previewer for 3DGS splat models, prefabs, audio waveforms, textures, RON/JSON data, Luau scripts, and Markdown docs.",
        diagram_caption_zh: "图解：多格式解码（SPXG2/PLY/GLB/WAV/Luau）→ 3D 转盘/波形/代码预览 → 依赖与关联场景跳转。",
        diagram_caption_en: "Schematic: Multi-format decode -> 3D turntable / waveform / text viewer -> related scene links.",
        workflow_zh: &[
            "在内容浏览器或场景列表双击资产/文档图标即可打开对应检视页签。",
            "预览 3DGS 或预制体时可拖拽旋转转盘、切换背景与包围盒参考。",
            "查看底部关联资产栏可一键跳转到引用了该资源的场景。",
        ],
        workflow_en: &[
            "Double-click any asset in Content Browser or Scene List to open an inspection tab.",
            "Orbit 3DGS/prefab turntable models, toggle ground grid/bounds, or audition audio waveforms.",
            "Click related-asset pills to jump directly to scenes referencing this asset.",
        ],
        params: &[
            ParamDoc { name_zh: "转盘背景 / 网格 / 包围盒", name_en: "Turntable BG / Grid / Bounds", range: "Dark/Checker/Light", default_val: "Dark / Grid On", desc_zh: "切换 3D 资产预览底色并检查模型轴心与包围盒尺寸。", desc_en: "Controls 3D turntable backdrop, reference grid, and AABB wireframe." },
            ParamDoc { name_zh: "自动旋转", name_en: "Auto Rotate", range: "Bool", default_val: "false", desc_zh: "开启后以恒定角速度展示资产 360° 轮廓。", desc_en: "Continuously orbits the previewed 3D asset." },
            ParamDoc { name_zh: "点数与显存估算", name_en: "Splat Count & VRAM", range: "Read-Only", default_val: "Auto", desc_zh: "显示资产总高斯点数与预计 GPU 显存占用，便于资产体量管控。", desc_en: "Reports total splat count and estimated GPU memory footprint." },
        ],
        tips_zh: &[
            "支持同时打开多个资产页签横向对比点数、颜色或脚本内容。",
        ],
        tips_en: &[
            "Open multiple asset tabs simultaneously to compare splat budgets, materials, or scripts.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::RenderDebugger,
        category: ToolDocCategory::AssetsAndDiagnostics,
        title_zh: "渲染调试器",
        title_en: "Render Debugger",
        tagline_zh: "47 种 GPU 缓冲区调试视图、RenderGraph 通道耗时、Splat 显存池与绑定缓存诊断台。",
        tagline_en: "47 GPU debug views, RenderGraph pass diagnostics, splat pool stats, and bind-group cache telemetry.",
        overview_zh: "面向渲染程序与技术美术的底层诊断面板，实时展示每帧各渲染 Pass 的执行统计、显存池利用率以及一键切换深度/法线/过绘/化学场/阴影等 47 种中间缓冲。",
        overview_en: "Technical graphics diagnostic panel surfacing RenderGraph pass statistics, GPU pool utilization, bind cache hit rates, and all 47 debug buffer views.",
        diagram_caption_zh: "图解：47 种中间缓冲视图（法线/深度/过绘/化学场）+ RenderGraph Pass 统计 + 显存池核验。",
        diagram_caption_en: "Schematic: 47 debug buffer views + RenderGraph pass telemetry + Splat pool & bind-cache stats.",
        workflow_zh: &[
            "画面出现阴影异常、穿插或掉帧时，切换 Overdraw（过绘）或 Normal/Depth 视图快速定位根因。",
            "检查 RenderGraph 统计与绑定缓存命中率，确认无每帧重复创建管线或资源泄漏。",
        ],
        workflow_en: &[
            "Switch to Overdraw, Depth, Normals, or ChemistryField views to isolate rendering artifacts.",
            "Monitor RenderGraph pass counts and bind-cache hit rates to verify zero pipeline churn.",
        ],
        params: &[
            ParamDoc { name_zh: "调试视图模式", name_en: "DebugView", range: "47 Modes (Alt+1..6 快捷)", default_val: "Final", desc_zh: "涵盖 Final、Albedo、Normal、Depth、Roughness、Overdraw、Lighting、ChemistryField 等全管线缓冲。", desc_en: "Selects any intermediate GPU pass output for live inspection." },
            ParamDoc { name_zh: "GPU 显存池统计", name_en: "Pool Stats", range: "Read-Only", default_val: "Live", desc_zh: "显示静态基准高斯数、实时叠加动态高斯数与缓冲容量占比。", desc_en: "Displays base splat count, live overlay splats, and GPU pool utilization." },
            ParamDoc { name_zh: "BindGroup 缓存命中率", name_en: "Bind Cache Hit Rate", range: "0 ~ 100%", default_val: ">99%", desc_zh: "正常稳态渲染应接近 100%；若持续下降说明存在资源重建抖动。", desc_en: "Should remain near 100% in steady frames." },
        ],
        tips_zh: &[
            "视口内按 Alt+1~6 可快速在常用调试视图间盲切，定位 Overdraw 与法线极快。",
        ],
        tips_en: &[
            "Press Alt+1..6 in Viewport to rapidly cycle common debug visualization views.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::Profiler,
        category: ToolDocCategory::AssetsAndDiagnostics,
        title_zh: "性能剖析",
        title_en: "Profiler",
        tagline_zh: "实时帧时间曲线、16.6ms 预算占比拆解与 CPU/GPU 子系统热点剖析器。",
        tagline_en: "Real-time frame-time graph, 16.6ms budget breakdown, and per-subsystem CPU/GPU hotspot profiler.",
        overview_zh: "按帧记录 ECS、物理仿真、元素系统、VFX、3DGS 排序光栅化、后期处理与 UI 耗时，帮助快速识别掉帧峰值与内存增长。",
        overview_en: "Tracks per-frame timings across ECS, Physics, Elemental, VFX, 3DGS Sort/Raster, Post-Process, and UI to pinpoint frame-time spikes.",
        diagram_caption_zh: "图解：单帧各子系统耗时堆叠条与 16.6ms（60 FPS）性能警戒线。",
        diagram_caption_en: "Schematic: Stacked per-subsystem frame-time budget against the 16.6ms (60 FPS) threshold.",
        workflow_zh: &[
            "保持 Profiler 打开并操作场景或进入 Play 模式，观察帧时间曲线是否突破 16.6ms 线。",
            "点击暂停捕获冻结尖峰帧，逐项对比 CPU 仿真与 GPU 光栅化耗时占比。",
        ],
        workflow_en: &[
            "Watch the live rolling frame graph during Edit or Play to catch spikes over 16.6ms.",
            "Pause capture on any hitch frame to inspect subsystem breakdown.",
        ],
        params: &[
            ParamDoc { name_zh: "采样暂停 / 清空", name_en: "Pause / Clear Capture", range: "Toggle", default_val: "Live", desc_zh: "冻结历史波形方便细查单帧尖峰热点。", desc_en: "Freezes rolling profiler history for frame inspection." },
            ParamDoc { name_zh: "子系统耗时分解", name_en: "Subsystem Timings", range: "ms / %", default_val: "Live", desc_zh: "细分脚本、物理、音频、VFX、GPU 渲染与编辑器 UI 毫秒数。", desc_en: "Milliseconds spent per engine subsystem." },
        ],
        tips_zh: &[
            "务必在 Release 编译产物下评估最终帧率（Debug 模式下 CPU 仿真会慢 5~10 倍）。",
        ],
        tips_en: &[
            "Always benchmark final performance in Release builds (Debug CPU simulation is 5–10× slower).",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::ConsoleAndHistory,
        category: ToolDocCategory::AssetsAndDiagnostics,
        title_zh: "输出日志",
        title_en: "Output Log & History",
        tagline_zh: "引擎全子系统结构化日志流、原子命令历史栈（Undo/Redo）与检查点回滚。",
        tagline_en: "Structured engine log viewer, atomic CommandBus Undo/Redo history stack, and named checkpoints.",
        overview_zh: "汇集来自渲染、资产加载、Luau 脚本、元素系统、音频与 IPC 的全部结构化日志，同时展示可精确回退的编辑命令历史与命名快照检查点。",
        overview_en: "Aggregates structured logs by severity/category alongside the atomic Undo/Redo command history and named rollback checkpoints.",
        diagram_caption_zh: "图解：分级分类结构化日志流 + 原子 CommandBus 撤销重做栈 + 命名检查点回滚。",
        diagram_caption_en: "Schematic: Filtered structured log stream + atomic Undo/Redo stack + named checkpoints.",
        workflow_zh: &[
            "用级别按钮（Info / Warn / Error）与关键字快速筛查脚本报错或资产缺失警告。",
            "在大改动前输入检查点名称点击「创建检查点」，随时可一键无损回滚到该里程碑。",
        ],
        workflow_en: &[
            "Filter by severity (Info/Warn/Error) and search keywords to catch script or asset warnings.",
            "Create named Checkpoints before major edits to roll back cleanly in one click.",
        ],
        params: &[
            ParamDoc { name_zh: "日志级别过滤", name_en: "Severity Filter", range: "Info / Warn / Error", default_val: "All", desc_zh: "按严重程度过滤控制台输出，错误条目以醒目红色高亮。", desc_en: "Filters log stream by severity level." },
            ParamDoc { name_zh: "命名检查点", name_en: "Named Checkpoint", range: "String Label", default_val: "Checkpoint", desc_zh: "保存当前文档命令栈位置标签，便于大型地编实验随时撤回。", desc_en: "Tags a CommandBus revision for 1-click rollback." },
        ],
        tips_zh: &[
            "Luau 脚本内 print(...) 与运行时异常均会带文件名和行号输出在此面板。",
        ],
        tips_en: &[
            "Luau print() calls and runtime stack traces appear here with script path and line numbers.",
        ],
    },
    ToolDocSpec {
        tab: EditorTab::AgentPipeline,
        category: ToolDocCategory::AssetsAndDiagnostics,
        title_zh: "智能体测试台",
        title_en: "Agent Harness",
        tagline_zh: "独立外置 Agent 自动化测试与 IPC 远程编排窗口入口。",
        tagline_en: "External AI Agent automation harness launcher connected over SplaX local JSON-RPC IPC.",
        overview_zh: "已迁移为独立外置进程 splax-harness，通过本地 HTTP/JSON-RPC 接口与 Studio 实时通信，避免阻塞主编辑器渲染线程。",
        overview_en: "Runs as a separate `splax-harness` process communicating with Studio over local IPC without stalling editor frames.",
        diagram_caption_zh: "图解：Studio IPC 服务端 ↔ 外置 splax-harness 进程 ↔ 自动化场景验证与截图回传。",
        diagram_caption_en: "Schematic: Studio IPC server <-> external splax-harness <-> automated scene verification.",
        workflow_zh: &[
            "通过顶部菜单「工具 -> 启动外置智能体测试台」独立拉起。",
        ],
        workflow_en: &[
            "Launch via Tools -> Launch External Agent Harness.",
        ],
        params: &[
            ParamDoc { name_zh: "本地 IPC 地址", name_en: "IPC Endpoint", range: "127.0.0.1:PORT/rpc", default_val: "Auto Port", desc_zh: "菜单栏右上角实时展示当前 Studio 监听的本地 RPC 端口。", desc_en: "Displayed in the top-right menu bar." },
        ],
        tips_zh: &[
            "外置测试台与 Studio 共享原子命令总线，智能体执行的每一步操作都可在编辑器内 Ctrl+Z 撤销。",
        ],
        tips_en: &[
            "Every IPC command executed by the external harness is undoable inside Studio via Ctrl+Z.",
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_editor_tab_has_complete_illustrated_documentation() {
        for &tab in EditorTab::ALL {
            let doc = tool_doc_for(tab);
            assert_eq!(doc.tab, tab, "Missing ToolDocSpec entry for {tab:?}");
            assert!(!doc.title_zh.is_empty(), "Empty zh title for {tab:?}");
            assert!(!doc.title_en.is_empty(), "Empty en title for {tab:?}");
            assert!(!doc.overview_zh.is_empty(), "Empty zh overview for {tab:?}");
            assert!(!doc.workflow_zh.is_empty(), "Empty workflow for {tab:?}");
            assert!(!doc.params.is_empty(), "Empty parameter table for {tab:?}");
            assert!(!doc.tips_zh.is_empty(), "Empty tips for {tab:?}");
        }
    }

    #[test]
    fn tool_docs_window_renders_all_23_schematics_without_panic() {
        let ctx = egui::Context::default();
        let mut state = ToolDocsState::default();
        for &tab in EditorTab::ALL {
            state.open_for_tab(tab);
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            let _ = ctx.run(raw, |ctx| {
                let _ = draw_tool_docs_window(ctx, &mut state);
            });
            assert!(state.open);
        }
    }
}
