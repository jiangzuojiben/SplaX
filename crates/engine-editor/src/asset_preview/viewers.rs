//! Dedicated UE5-style visual viewers & light in-place editors for all 10 Content asset categories.

use super::{
    ActiveAudition, AssetPreviewActions, AudioPreviewData, BinaryInfoData, ContactsPreviewData,
    ImageChannelMode, ImagePreviewData, InputPreviewData, MarkdownPreviewData, MarkdownViewMode,
    Mesh3DPreviewData, MiniParticle, PrefabPreviewData, PreviewPayload, ScenePreviewData,
    ScriptPreviewData, SequencePreviewData, TextDataPreviewData, VfxPreviewData,
};
use crate::content_browser::{AssetKind, classify_asset_path};
use crate::i18n::{component_display_title, t, tf};
use crate::icons::{self, IconKind};
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Rect, Sense, Stroke, TextFormat, Ui, Vec2, pos2, vec2,
};
use engine_cinematics::SequenceTrack;
use engine_ecs::components::EntityId;
use engine_runtime::host::EngineHost;
use engine_script::{RelatedAssetAction, RelatedAssetLink};

/// Dispatch `PreviewPayload` to its specialized visual viewer.
#[allow(clippy::too_many_arguments)]
pub fn draw_payload(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    rel_path: &str,
    payload: &mut PreviewPayload,
    markdown_cache: &mut egui_commonmark::CommonMarkCache,
    related_assets: &[RelatedAssetLink],
    active_audition: Option<&ActiveAudition>,
    compact_mode: bool,
) -> AssetPreviewActions {
    let mut actions = AssetPreviewActions::default();
    let writable = host.project.vfs.project_root().is_some();
    let is_playing = host.mode.is_playing();
    let kind = classify_asset_path(rel_path);
    let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);

    // ── Header Bar: Asset Icon + Name + Type Tag + Related Links + [Open in Viewer] ──
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        icons::draw_inline_icon(ui, 15.0, kind.icon(), kind.color());
        ui.label(
            egui::RichText::new(file_name)
                .strong()
                .size(if compact_mode { 12.5 } else { 14.0 })
                .color(theme::TEXT_PRIMARY),
        );
        ui.label(
            egui::RichText::new(kind.short_tag())
                .size(10.0)
                .strong()
                .color(kind.color()),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if compact_mode
                && icons::icon_label_button(
                    ui,
                    IconKind::Preview,
                    theme::ACCENT_BLUE,
                    t("preview.viewer.viewer") /* Viewer */,
                    false,
                )
                .on_hover_text(t("preview.viewer.open_full_size_dockable_asset") /* Open full-size in dockable Asset Viewer tab */)
                .clicked()
            {
                actions.open_in_viewer = Some(rel_path.to_string());
            }
            if ui
                .small_button(t("preview.viewer.copy_uri") /* Copy URI */)
                .on_hover_text(tf("preview.viewer.copy_res_rel_path", &[("rel_path", &rel_path)]) /* Copy res://{rel_path} */)
                .clicked()
            {
                ui.ctx().copy_text(format!("res://{rel_path}"));
                actions.status_message = Some(tf("preview.viewer.copied_res_rel_path", &[("rel_path", &rel_path)]) /* Copied res://{rel_path} */);
            }
            for link in related_assets.iter().rev() {
                let target_kind = classify_asset_path(&link.path);
                let (icon, color) = match link.action {
                    RelatedAssetAction::LoadScene => (IconKind::Scene, theme::CAT_SCENE),
                    RelatedAssetAction::View => (target_kind.icon(), target_kind.color()),
                };
                if icons::icon_label_button(ui, icon, color, &link.label, false)
                    .on_hover_text(format!("res://{}", link.path))
                    .clicked()
                {
                    match link.action {
                        RelatedAssetAction::LoadScene => {
                            actions.open_scene_uri = Some(format!("res://{}", link.path));
                        }
                        RelatedAssetAction::View => {
                            actions.open_in_viewer = Some(link.path.clone());
                        }
                    }
                }
            }
        });
    });

    ui.label(
        egui::RichText::new(format!("res://{rel_path}"))
            .size(10.5)
            .monospace()
            .color(theme::TEXT_MUTED),
    );
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt(("asset_preview_scroll", rel_path, compact_mode))
        .show(ui, |ui| match payload {
            PreviewPayload::Image(data) => {
                draw_image_viewer(ui, rel_path, data, is_playing, compact_mode, &mut actions);
            }
            PreviewPayload::Mesh3D(data) => {
                draw_mesh3d_viewer(ui, host, rel_path, data, is_playing, compact_mode, &mut actions);
            }
            PreviewPayload::Prefab(data) => {
                draw_prefab_viewer(
                    ui,
                    rel_path,
                    data,
                    writable,
                    is_playing,
                    compact_mode,
                    &mut actions,
                );
            }
            PreviewPayload::Scene(data) => {
                draw_scene_viewer(ui, rel_path, data, compact_mode, &mut actions);
            }
            PreviewPayload::Script(data) => {
                draw_script_viewer(
                    ui,
                    host,
                    selected_entity,
                    rel_path,
                    data,
                    writable,
                    is_playing,
                    compact_mode,
                    &mut actions,
                );
            }
            PreviewPayload::Audio(data) => {
                draw_audio_viewer(
                    ui,
                    rel_path,
                    data,
                    active_audition,
                    is_playing,
                    compact_mode,
                    &mut actions,
                );
            }
            PreviewPayload::Vfx(data) => {
                draw_vfx_viewer(
                    ui,
                    rel_path,
                    data,
                    writable,
                    is_playing,
                    compact_mode,
                    &mut actions,
                );
            }
            PreviewPayload::Contacts(data) => {
                draw_contacts_viewer(ui, rel_path, data, writable, compact_mode, &mut actions);
            }
            PreviewPayload::Sequence(data) => {
                draw_sequence_viewer(
                    ui,
                    rel_path,
                    data,
                    writable,
                    is_playing,
                    compact_mode,
                    &mut actions,
                );
            }
            PreviewPayload::Input(data) => {
                draw_input_viewer(ui, rel_path, data, writable, compact_mode, &mut actions);
            }
            PreviewPayload::Markdown(data) => {
                draw_markdown_viewer(
                    ui,
                    rel_path,
                    data,
                    markdown_cache,
                    writable,
                    compact_mode,
                    &mut actions,
                );
            }
            PreviewPayload::TextData(data) => {
                draw_text_data_viewer(ui, rel_path, data, writable, compact_mode, &mut actions);
            }
            PreviewPayload::BinaryInfo(info) => {
                draw_binary_info_viewer(ui, info);
            }
            PreviewPayload::Error(err) => {
                ui.colored_label(theme::ERROR_RED, err.as_str());
            }
        });

    actions
}

// ─────────────────────────── 1. Image / Sprite Viewer ───────────────────────────

fn draw_image_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut ImagePreviewData,
    is_playing: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    // Controls row: Nearest/Linear, Channels, Zoom, Pixel Grid
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui
            .selectable_label(data.nearest_filter, t("preview.viewer.pixel") /* Pixel */)
            .on_hover_text(t("preview.viewer.nearest_neighbor_crisp_pixel_art") /* Nearest-neighbor crisp pixel art filtering */)
            .clicked()
        {
            data.nearest_filter = true;
        }
        if ui
            .selectable_label(!data.nearest_filter, t("common.smooth") /* Smooth */)
            .on_hover_text(t("preview.viewer.bilinear_smooth_filtering") /* Bilinear smooth filtering */)
            .clicked()
        {
            data.nearest_filter = false;
        }
        ui.separator();
        for &ch in ImageChannelMode::ALL {
            if ui.selectable_label(data.channel == ch, ch.label()).clicked() {
                data.channel = ch;
            }
        }
        ui.separator();
        ui.add(
            egui::DragValue::new(&mut data.zoom)
                .speed(0.1)
                .range(0.25..=24.0)
                .suffix("x"),
        );
        if ui.small_button(t("preview.viewer.fit") /* Fit */).clicked() {
            let max_dim = data.width.max(data.height).max(1) as f32;
            let box_dim = if compact { 210.0 } else { 360.0 };
            data.zoom = (box_dim / max_dim).clamp(0.25, 16.0);
        }
        ui.checkbox(&mut data.show_pixel_grid, t("preview.viewer.grid") /* Grid */);
    });

    ui.add_space(4.0);

    // Canvas
    let canvas_h = if compact { 210.0 } else { 380.0 };
    let canvas_w = ui.available_width().max(180.0);
    let (canvas_rect, resp) = ui.allocate_exact_size(vec2(canvas_w, canvas_h), Sense::click_and_drag());

    // Checkerboard transparency background
    paint_checkerboard(ui.painter(), canvas_rect, 10.0);
    ui.painter().rect_stroke(
        canvas_rect,
        CornerRadius::same(4),
        Stroke::new(1.0, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );

    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.5 {
            let factor = if scroll > 0.0 { 1.15 } else { 1.0 / 1.15 };
            data.zoom = (data.zoom * factor).clamp(0.25, 24.0);
        }
    }

    let tex_id = data.ensure_texture(ui.ctx(), rel_path).id();
    let draw_w = (data.width as f32 * data.zoom).min(canvas_rect.width() - 8.0);
    let aspect = data.width.max(1) as f32 / data.height.max(1) as f32;
    let (fit_w, fit_h) = if draw_w / aspect > canvas_rect.height() - 8.0 {
        let h = canvas_rect.height() - 8.0;
        (h * aspect, h)
    } else {
        (draw_w, draw_w / aspect)
    };
    let img_rect = Rect::from_center_size(canvas_rect.center(), vec2(fit_w.max(4.0), fit_h.max(4.0)));
    ui.painter().image(
        tex_id,
        img_rect,
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        Color32::WHITE,
    );

    // Pixel grid overlay when sufficiently zoomed
    let px_step_x = img_rect.width() / data.width.max(1) as f32;
    let px_step_y = img_rect.height() / data.height.max(1) as f32;
    if (data.show_pixel_grid || px_step_x >= 10.0) && px_step_x >= 5.0 && data.width <= 128 && data.height <= 128 {
        let grid_stroke = Stroke::new(0.6, Color32::from_rgba_unmultiplied(255, 255, 255, 36));
        for gx in 1..data.width {
            let x = img_rect.left() + gx as f32 * px_step_x;
            ui.painter().line_segment([pos2(x, img_rect.top()), pos2(x, img_rect.bottom())], grid_stroke);
        }
        for gy in 1..data.height {
            let y = img_rect.top() + gy as f32 * px_step_y;
            ui.painter().line_segment([pos2(img_rect.left(), y), pos2(img_rect.right(), y)], grid_stroke);
        }
    }

    // Hover pixel eyedropper readout
    let mut hover_sample: Option<(u32, u32, [u8; 4])> = None;
    if let Some(ptr) = resp.hover_pos() {
        if img_rect.contains(ptr) {
            let px = (((ptr.x - img_rect.left()) / img_rect.width()) * data.width as f32).floor() as i32;
            let py = (((ptr.y - img_rect.top()) / img_rect.height()) * data.height as f32).floor() as i32;
            if px >= 0 && px < data.width as i32 && py >= 0 && py < data.height as i32 {
                let idx = ((py as usize) * (data.width as usize) + (px as usize)) * 4;
                if idx + 3 < data.rgba.len() {
                    hover_sample = Some((
                        px as u32,
                        py as u32,
                        [data.rgba[idx], data.rgba[idx + 1], data.rgba[idx + 2], data.rgba[idx + 3]],
                    ));
                }
            }
        }
    }

    ui.add_space(5.0);
    // Metadata pills
    draw_meta_grid(ui, ("img_meta", rel_path), &[
        (t("preview.viewer.dimensions") /* Dimensions */, format!("{} × {} px", data.width, data.height)),
        (t("preview.viewer.format") /* Format */, data.format_label.clone()),
        (
            t("preview.viewer.alpha") /* Alpha */,
            if data.has_transparency {
                let pct = data.transparent_ratio * 100.0;
                tf("preview.viewer.pct_transparent", &[("pct", &format!("{:.0}", pct))]) /* {pct}% transparent */
            } else {
                t("preview.viewer.opaque") /* Opaque */.into()
            },
        ),
    ]);
    if let Some((px, py, [r, g, b, a])) = hover_sample {
        ui.horizontal(|ui| {
            let (sw, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
            ui.painter().rect_filled(sw, CornerRadius::same(2), Color32::from_rgba_unmultiplied(r, g, b, a));
            ui.label(
                egui::RichText::new(format!("({px}, {py})  #{r:02X}{g:02X}{b:02X}{a:02X}"))
                    .monospace()
                    .size(11.0)
                    .color(theme::TEXT_SECONDARY),
            );
        });
    }

    ui.add_space(6.0);
    ui.add_enabled_ui(!is_playing, |ui| {
        if icons::icon_label_button(
            ui,
            IconKind::Cube,
            theme::CAT_IMAGE,
            t("preview.viewer.spawn_2_5d_extruded_sprite") /* Spawn 2.5D Extruded Sprite */,
            false,
        )
        .on_hover_text(t("preview.viewer.create_new_spriteextrudecomp_entity_from") /* Create a new SpriteExtrudeComp entity from this image */)
        .clicked()
        {
            actions.spawn_sprite_uri = Some(format!("res://{rel_path}"));
        }
    });
}

// ─────────────────────────── 2. 3D / 3DGS / Voxel / Volume Viewer ───────────────────────────

fn draw_mesh3d_viewer(
    ui: &mut Ui,
    host: &EngineHost,
    rel_path: &str,
    data: &mut Mesh3DPreviewData,
    is_playing: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    draw_turntable_widget(ui, rel_path, data, compact);

    ui.add_space(5.0);
    let sz = data.model.bounds_size();
    let fmt_display = if data.model.format_label == "Prefab Baked Splats" {
        t("preview.viewer.prefab_baked_splats") /* Prefab Baked Splats */.to_string()
    } else if let Some(rest) = data.model.format_label.strip_prefix("Volume .cvol ") {
        tf("preview.viewer.volume_cvol_rest", &[("rest", &rest)]) /* Volume .cvol {rest} */
    } else {
        data.model.format_label.clone()
    };
    draw_meta_grid(ui, ("mesh_meta", rel_path), &[
        (t("preview.viewer.format") /* Format */, fmt_display),
        (t("preview.viewer.splats_cells") /* Splats / Cells */, format!("{}", data.model.total_splats)),
        (t("preview.viewer.bounds_w_h_d") /* Bounds (W×H×D) */, format!("{:.2} × {:.2} × {:.2}", sz.x, sz.y, sz.z)),
        (
            t("preview.viewer.gpu_footprint") /* GPU Footprint */,
            format!("{:.1} KB", data.model.estimated_memory_bytes() as f64 / 1024.0),
        ),
    ]);

    ui.add_space(6.0);
    if let Some(root) = host.project.vfs.project_root() {
        let full_path = root.join(rel_path);
        ui.add_enabled_ui(!is_playing, |ui| {
            if icons::icon_label_button(
                ui,
                IconKind::Import,
                theme::CAT_MESH,
                t("preview.viewer.import_into_scene") /* Import Into Scene */,
                false,
            )
            .clicked()
            {
                actions.import_3d_path = Some(full_path);
            }
        });
    }
}

fn draw_turntable_widget(
    ui: &mut Ui,
    cache_key: &str,
    data: &mut Mesh3DPreviewData,
    compact: bool,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.toggle_value(&mut data.cam.auto_rotate, t("preview.viewer.spin") /* Spin */);
        ui.toggle_value(&mut data.cam.show_grid, t("preview.viewer.grid") /* Grid */);
        ui.toggle_value(&mut data.cam.show_bounds, t("preview.viewer.aabb") /* AABB */);
        if ui
            .small_button(tf("preview.viewer.bg_label", &[("label", &data.cam.bg.label())]) /* BG: {label} */)
            .clicked()
        {
            data.cam.bg = data.cam.bg.next();
        }
        if ui.small_button(t("common.reset") /* Reset */).clicked() {
            data.cam = super::turntable::TurntableCamera::default();
        }
    });
    ui.add_space(4.0);

    if data.cam.auto_rotate {
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.05);
        data.cam.yaw += dt * 0.9;
        ui.ctx().request_repaint();
    }

    let side = if compact {
        ui.available_width().clamp(160.0, 260.0)
    } else {
        ui.available_width().clamp(220.0, 380.0)
    };
    let render_px = if compact { 200u32 } else { 288u32 };
    let tex_id = data.ensure_texture(ui.ctx(), cache_key, render_px).id();

    let (rect, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click_and_drag());
    if resp.dragged() {
        let delta = resp.drag_delta();
        data.cam.yaw += delta.x * 0.014;
        data.cam.pitch = (data.cam.pitch + delta.y * 0.012).clamp(-1.35, 1.35);
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.5 {
            data.cam.zoom = (data.cam.zoom * if scroll > 0.0 { 1.12 } else { 0.89 }).clamp(0.3, 3.5);
        }
    }

    ui.painter().image(
        tex_id,
        rect,
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        pos2(rect.left() + 6.0, rect.bottom() - 6.0),
        Align2::LEFT_BOTTOM,
        t("preview.viewer.drag_orbit_scroll_zoom") /* Drag to orbit · Scroll to zoom */,
        FontId::proportional(10.0),
        Color32::from_rgba_unmultiplied(220, 228, 240, 165),
    );
}

// ─────────────────────────── 3. Prefab Viewer ───────────────────────────

fn draw_prefab_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut PrefabPreviewData,
    writable: bool,
    is_playing: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal(|ui| {
        ui.add_enabled_ui(!is_playing, |ui| {
            if icons::icon_label_button(
                ui,
                IconKind::Prefab,
                theme::CAT_PREFAB,
                t("preview.viewer.spawn_in_scene") /* Spawn in Scene */,
                false,
            )
            .clicked()
            {
                actions.spawn_prefab_uri = Some(format!("res://{rel_path}"));
            }
        });
        ui.toggle_value(&mut data.show_raw, t("preview.viewer.raw_source") /* Raw Source */);
    });
    ui.add_space(4.0);

    if data.show_raw {
        draw_editable_code_block(
            ui,
            rel_path,
            &data.raw_text,
            &mut data.editing,
            &mut data.edit_draft,
            writable,
            if rel_path.ends_with(".json") { CodeSyntax::Json } else { CodeSyntax::Ron },
            compact,
            actions,
        );
        return;
    }

    if let Some(ref mut tt) = data.turntable {
        draw_turntable_widget(ui, rel_path, tt, compact);
        ui.add_space(5.0);
    }

    let bp = &data.blueprint;
    if !data.parts.is_empty() {
        ui.strong(&bp.name);
        super::draw_prefab_parts(ui, &data.parts);
        if bp.components.is_empty() {
            return;
        }
    }
    draw_meta_grid(ui, ("prefab_meta", rel_path), &[
        (t("preview.viewer.name") /* Name */, bp.name.clone()),
        (
            t("preview.viewer.active") /* Active */,
            if bp.active {
                t("preview.viewer.yes") /* Yes */.into()
            } else {
                t("preview.viewer.no") /* No */.into()
            },
        ),
        (
            t("preview.viewer.tags") /* Tags */,
            if bp.tags.is_empty() {
                "—".into()
            } else {
                bp.tags.join(", ")
            },
        ),
        (
            t("preview.viewer.scale") /* Scale */,
            format!(
                "({:.2}, {:.2}, {:.2})",
                bp.transform.scale[0], bp.transform.scale[1], bp.transform.scale[2]
            ),
        ),
    ]);

    ui.add_space(5.0);
    ui.label(
        egui::RichText::new(tf("preview.viewer.components_components_count", &[("components_count", &bp.components.len())]) /* Components ({components_count}) */)
        .strong()
        .size(11.5)
        .color(theme::TEXT_SECONDARY),
    );
    ui.horizontal_wrapped(|ui| {
        for key in bp.components.keys() {
            let (ic, col) = icons::component_icon_and_color(key);
            let comp_label = {
                let localized = component_display_title(key, "");
                if localized.is_empty() {
                    key.as_str()
                } else {
                    localized
                }
            };
            egui::Frame::new()
                .fill(theme::BG_CARD)
                .stroke(Stroke::new(1.0, col.gamma_multiply(0.55)))
                .corner_radius(CornerRadius::same(3))
                .inner_margin(egui::Margin::symmetric(5, 2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        icons::draw_inline_icon(ui, 11.0, ic, col);
                        ui.label(
                            egui::RichText::new(comp_label)
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                    });
                });
        }
    });
}

// ─────────────────────────── 4. Scene Viewer ───────────────────────────

fn draw_scene_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut ScenePreviewData,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal(|ui| {
        if icons::icon_label_button(
            ui,
            IconKind::Scene,
            theme::CAT_SCENE,
            t("preview.viewer.open_scene") /* Open Scene */,
            false,
        )
        .clicked()
        {
            actions.open_scene_uri = Some(format!("res://{rel_path}"));
        }
        ui.toggle_value(&mut data.show_raw, t("preview.viewer.raw_source") /* Raw Source */);
    });
    ui.add_space(4.0);

    if data.show_raw {
        draw_readonly_highlighted_code(ui, &data.raw_text, CodeSyntax::Ron, if compact { 260.0 } else { 440.0 });
        return;
    }

    draw_meta_grid(ui, ("scene_meta", rel_path), &[
        (t("preview.viewer.scene_name") /* Scene Name */, data.doc.meta.name.clone()),
        (t("preview.viewer.entities") /* Entities */, format!("{}", data.entity_count)),
        (t("preview.viewer.schema") /* Schema */, format!("v{}", data.doc.schema_version)),
    ]);

    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(t("preview.viewer.component_breakdown") /* Component Breakdown */)
            .strong()
            .size(11.5)
            .color(theme::TEXT_SECONDARY),
    );
    let max_c = data.category_counts.iter().map(|(_, c, _)| *c).max().unwrap_or(1).max(1);
    for (label, count, color) in &data.category_counts {
        if *count == 0 {
            continue;
        }
        let cat_lbl = scene_category_label(*label);
        ui.horizontal(|ui| {
            ui.add_sized([74.0, 14.0], egui::Label::new(egui::RichText::new(cat_lbl).size(11.0).color(theme::TEXT_MUTED)));
            let bar_w = (ui.available_width() - 36.0).max(40.0);
            let (rect, _) = ui.allocate_exact_size(vec2(bar_w, 10.0), Sense::hover());
            ui.painter().rect_filled(rect, CornerRadius::same(2), theme::BG_INPUT);
            let fill_w = rect.width() * (*count as f32 / max_c as f32);
            ui.painter().rect_filled(
                Rect::from_min_size(rect.min, vec2(fill_w.max(4.0), rect.height())),
                CornerRadius::same(2),
                *color,
            );
            ui.label(egui::RichText::new(format!("{count}")).size(11.0).color(theme::TEXT_PRIMARY));
        });
    }

    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(t("preview.viewer.scene_entities") /* Scene Entities */)
            .strong()
            .size(11.5)
            .color(theme::TEXT_SECONDARY),
    );
    egui::Frame::new()
        .fill(theme::BG_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::same(5))
        .show(ui, |ui| {
            for ent in data.doc.entities.iter().take(60) {
                ui.horizontal(|ui| {
                    let comps: Vec<&str> = ent.components.keys().map(String::as_str).take(3).collect();
                    let col = if ent.active { theme::TEXT_PRIMARY } else { theme::TEXT_MUTED };
                    ui.label(egui::RichText::new(&ent.name).size(11.5).color(col));
                    if !comps.is_empty() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(comps.join(" · "))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                    }
                });
            }
            if data.doc.entities.len() > 60 {
                let extra = data.doc.entities.len() - 60;
                ui.weak(tf("preview.viewer.extra_more_entities", &[("extra", &extra)]) /* ... +{extra} more entities */);
            }
        });
}

fn scene_category_label(en: &'static str) -> &'static str {
    match en {
        "Geometry" => t("preview.viewer.geometry") /* Geometry */,
        "Lights" => t("preview.viewer.lights") /* Lights */,
        "Cameras" => t("preview.viewer.cameras") /* Cameras */,
        "Physics" => t("preview.viewer.physics") /* Physics */,
        "Scripts/GAS" => t("preview.viewer.scripts_gas") /* Scripts/GAS */,
        "Audio" => t("common.audio") /* Audio */,
        "VFX/Seq" => t("preview.viewer.vfx_seq") /* VFX/Seq */,
        _ => en,
    }
}

// ─────────────────────────── 5. Luau Script Viewer & Editor ───────────────────────────

#[allow(clippy::too_many_arguments)]
fn draw_script_viewer(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    rel_path: &str,
    data: &mut ScriptPreviewData,
    writable: bool,
    is_playing: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        if ui.button(t("preview.viewer.check_syntax") /* Check Syntax */).clicked() {
            let src = if data.editing {
                data.edit_draft.as_str()
            } else {
                data.raw_text.as_str()
            };
            let res = host.scripts.check_syntax(src, &format!("res://{rel_path}"));
            match &res {
                Ok(()) => {
                    actions.status_message = Some(tf("preview.viewer.luau_syntax_ok_res_rel", &[("rel_path", &rel_path)]) /* Luau syntax OK: res://{rel_path} */);
                }
                Err(e) => {
                    actions.status_message = Some(tf("preview.viewer.luau_syntax_error_e", &[("e", &e)]) /* Luau syntax error: {e} */);
                }
            }
            data.syntax_status = Some(res);
        }

        if let Some(eid) = selected_entity {
            ui.add_enabled_ui(!is_playing, |ui| {
                let attach_lbl = tf("preview.viewer.attach_to_eid", &[("eid", &eid.0)]) /* Attach to #{eid} */;
                if icons::icon_label_button(
                    ui,
                    IconKind::Script,
                    theme::CAT_SCRIPT,
                    &attach_lbl,
                    false,
                )
                .clicked()
                {
                    actions.attach_script_uri = Some(format!("res://{rel_path}"));
                }
            });
        }

        if ui.small_button(t("preview.viewer.reload_scripts") /* Reload Scripts */).clicked() {
            actions.reload_scripts = true;
        }
    });

    if let Some(ref st) = data.syntax_status {
        ui.add_space(3.0);
        match st {
            Ok(()) => {
                ui.colored_label(
                    theme::PLAY_GREEN,
                    t("preview.viewer.syntax_ok_valid_luau_module") /* Syntax OK — valid Luau module */,
                );
            }
            Err(err) => {
                ui.colored_label(
                    theme::ERROR_RED,
                    tf("preview.viewer.syntax_error_err", &[("err", &err)]) /* Syntax Error: {err} */,
                );
            }
        }
    }

    ui.add_space(4.0);
    draw_editable_code_block(
        ui,
        rel_path,
        &data.raw_text,
        &mut data.editing,
        &mut data.edit_draft,
        writable,
        CodeSyntax::Luau,
        compact,
        actions,
    );
}

// ─────────────────────────── 6. Audio Waveform & Live Audition Viewer ───────────────────────────

fn draw_audio_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut AudioPreviewData,
    active_audition: Option<&ActiveAudition>,
    is_playing: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    let this_playing = active_audition
        .map(|a| a.rel_path == rel_path)
        .unwrap_or(false);

    if data.is_soundbank {
        draw_meta_grid(ui, ("bnk_meta", rel_path), &[
            (
                t("preview.viewer.type") /* Type */,
                t("preview.viewer.wwise_soundbank_bnk") /* Wwise SoundBank (.bnk) */.to_string(),
            ),
            (
                t("preview.viewer.size") /* Size */,
                format!("{:.1} KB", data.file_bytes as f64 / 1024.0),
            ),
        ]);
        ui.add_space(6.0);
        ui.weak(t("preview.viewer.wwise_soundbank_binary_manage_banks") /* Wwise SoundBank binary. Manage banks and event mappings in Audio Mixer. */);
        return;
    }

    // Transport bar
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        if this_playing {
            if icons::icon_label_button(
                ui,
                IconKind::Stop,
                theme::ERROR_RED,
                t("preview.viewer.stop") /* Stop */,
                true,
            )
            .clicked()
            {
                actions.stop_audio = true;
            }
        } else if icons::icon_label_button(
            ui,
            IconKind::Play,
            theme::PLAY_GREEN,
            t("preview.viewer.play") /* Play */,
            false,
        )
        .clicked()
        {
            actions.play_audio = Some((
                rel_path.to_string(),
                data.looping,
                data.volume_db,
                data.duration_sec,
            ));
        }
        ui.checkbox(&mut data.looping, t("common.loop") /* Loop */);
        ui.label(
            egui::RichText::new(t("preview.viewer.vol") /* Vol */)
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        ui.add(
            egui::Slider::new(&mut data.volume_db, -36.0..=6.0)
                .suffix(" dB")
                .show_value(true),
        );
    });

    ui.add_space(5.0);

    // Waveform canvas
    let wave_h = if compact { 96.0 } else { 150.0 };
    let wave_w = ui.available_width().max(160.0);
    let (rect, _) = ui.allocate_exact_size(vec2(wave_w, wave_h), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(4), theme::BG_INPUT);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );

    let mid_y = rect.center().y;
    ui.painter().line_segment(
        [pos2(rect.left() + 2.0, mid_y), pos2(rect.right() - 2.0, mid_y)],
        Stroke::new(1.0, theme::BORDER_SUBTLE),
    );

    if !data.waveform_peaks.is_empty() {
        let bins = data.waveform_peaks.len() as f32;
        let step = (rect.width() - 8.0) / bins;
        let half_h = rect.height() * 0.44;
        for (i, &(lo, hi)) in data.waveform_peaks.iter().enumerate() {
            let x = rect.left() + 4.0 + (i as f32 + 0.5) * step;
            let y_top = mid_y - hi * half_h;
            let y_bot = mid_y - lo * half_h;
            ui.painter().line_segment(
                [pos2(x, y_top), pos2(x, y_bot.max(y_top + 1.0))],
                Stroke::new((step * 0.85).clamp(1.0, 3.5), theme::CAT_AUDIO),
            );
        }
    }

    // Live playhead scrubber when auditioning
    if let Some(aud) = active_audition {
        if aud.rel_path == rel_path && data.duration_sec > 0.001 {
            let elapsed = aud.started_at.elapsed().as_secs_f32();
            let t = if aud.looping {
                (elapsed % data.duration_sec) / data.duration_sec
            } else {
                (elapsed / data.duration_sec).clamp(0.0, 1.0)
            };
            let px = rect.left() + 4.0 + t * (rect.width() - 8.0);
            ui.painter().line_segment(
                [pos2(px, rect.top() + 2.0), pos2(px, rect.bottom() - 2.0)],
                Stroke::new(2.0, theme::PAUSE_AMBER),
            );
            ui.ctx().request_repaint();
        }
    }

    ui.add_space(5.0);
    draw_meta_grid(ui, ("aud_meta", rel_path), &[
        (t("preview.viewer.format") /* Format */, data.format_label.clone()),
        (t("preview.viewer.duration") /* Duration */, format!("{:.2} s", data.duration_sec)),
        (t("preview.viewer.sample_rate") /* Sample Rate */, format!("{} Hz", data.sample_rate)),
        (t("preview.viewer.peak_rms") /* Peak / RMS */, format!("{:.1} dB / {:.1} dB", data.peak_db, data.rms_db)),
    ]);

    ui.add_space(6.0);
    ui.add_enabled_ui(!is_playing, |ui| {
        if icons::icon_label_button(
            ui,
            IconKind::Audio,
            theme::CAT_AUDIO,
            t("preview.viewer.spawn_audiosource_entity") /* Spawn AudioSource Entity */,
            false,
        )
        .clicked()
        {
            actions.spawn_audio_uri = Some(format!("res://{rel_path}"));
        }
    });
}

// ─────────────────────────── 7. VFX Recipe & Contact Matrix Viewer ───────────────────────────

fn draw_vfx_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut VfxPreviewData,
    writable: bool,
    is_playing: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(!is_playing, |ui| {
            if icons::icon_label_button(
                ui,
                IconKind::Vfx,
                theme::CAT_VFX,
                t("preview.viewer.spawn_vfx_emitter") /* Spawn VFX Emitter */,
                false,
            )
            .clicked()
            {
                actions.spawn_vfx_uri = Some(format!("res://{rel_path}"));
            }
        });
        ui.toggle_value(&mut data.show_raw, t("preview.viewer.raw_ron") /* Raw RON */);
    });
    ui.add_space(4.0);

    if data.show_raw {
        draw_editable_code_block(
            ui,
            rel_path,
            &data.raw_text,
            &mut data.editing,
            &mut data.edit_draft,
            writable,
            CodeSyntax::Ron,
            compact,
            actions,
        );
        return;
    }

    // 2D Live Particle Mini-Simulation Canvas
    ui.horizontal(|ui| {
        if ui
            .small_button(if data.sim_paused {
                t("preview.viewer.resume") /* Resume */
            } else {
                t("preview.viewer.pause") /* Pause */
            })
            .clicked()
        {
            data.sim_paused = !data.sim_paused;
        }
        if ui.small_button(t("preview.viewer.replay_burst") /* Replay Burst */).clicked() {
            data.particles.clear();
            data.sim_time = 0.0;
            data.spawn_acc = 0.0;
        }
        let n_p = data.particles.len();
        ui.weak(tf("preview.viewer.n_p_live_particles", &[("n_p", &n_p)]) /* {n_p} live particles */);
    });
    ui.add_space(3.0);

    let dt = if data.sim_paused {
        0.0
    } else {
        ui.ctx().request_repaint();
        ui.input(|i| i.stable_dt).clamp(0.0, 0.04)
    };
    step_vfx_mini_sim(data, dt);

    let sim_h = if compact { 130.0 } else { 210.0 };
    let sim_w = ui.available_width().max(160.0);
    let (rect, _) = ui.allocate_exact_size(vec2(sim_w, sim_h), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(4), theme::BG_VOID);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );
    let origin = pos2(rect.center().x, rect.bottom() - rect.height() * 0.28);
    ui.painter().circle_stroke(origin, 4.0, Stroke::new(1.0, theme::BORDER_STRONG));

    let scale_px = rect.height() * 0.24;
    if let Some(layer) = data.recipe.layers.first() {
        for p in &data.particles {
            let t = (p.age / p.life.max(0.05)).clamp(0.0, 1.0);
            let [r, g, b, _a] = layer.appearance.color_over_life.eval_rgba8(t);
            let alpha = (layer.appearance.alpha_over_life.eval(t).clamp(0.0, 1.0) * 255.0) as u8;
            let sz = (p.size * layer.appearance.size_over_life.eval(t).max(0.1) * 28.0).clamp(1.5, 14.0);
            let pos = pos2(origin.x + p.x * scale_px, origin.y - p.y * scale_px);
            if rect.contains(pos) {
                ui.painter().rect_filled(
                    Rect::from_center_size(pos, Vec2::splat(sz)),
                    CornerRadius::same(1),
                    Color32::from_rgba_unmultiplied(r, g, b, alpha),
                );
            }
        }
    }

    // Color-over-life & Size/Speed curve strips for each layer
    ui.add_space(6.0);
    for layer in &data.recipe.layers {
        egui::Frame::new()
            .fill(theme::BG_CARD)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(&layer.name);
                    let rate = layer.emission.rate_over_time;
                    let bursts = layer.emission.bursts.len();
                    let grav = layer.kinematics.gravity_mult;
                    ui.weak(tf("preview.viewer.rate_rate_s_bursts_bursts", &[("rate", &format!("{:.0}", rate)), ("bursts", &bursts), ("grav", &format!("{:.1}", grav))]) /* rate {rate}/s · bursts {bursts} · g={grav} */);
                });
                // Gradient bar
                let gw = ui.available_width().max(80.0);
                let (gr, _) = ui.allocate_exact_size(vec2(gw, 14.0), Sense::hover());
                let segs = 32;
                for i in 0..segs {
                    let t = i as f32 / (segs - 1) as f32;
                    let [r, g, b, a] = layer.appearance.color_over_life.eval_rgba8(t);
                    let x0 = gr.left() + (i as f32 / segs as f32) * gr.width();
                    let x1 = gr.left() + ((i + 1) as f32 / segs as f32) * gr.width();
                    ui.painter().rect_filled(
                        Rect::from_min_max(pos2(x0, gr.top()), pos2(x1, gr.bottom())),
                        CornerRadius::ZERO,
                        Color32::from_rgba_unmultiplied(r, g, b, a),
                    );
                }
                ui.painter().rect_stroke(gr, CornerRadius::same(2), Stroke::new(1.0, theme::BORDER_SUBTLE), egui::StrokeKind::Inside);

                // Compact size & alpha curve preview
                ui.add_space(3.0);
                draw_mini_curve_strip(
                    ui,
                    t("preview.viewer.size_alpha") /* Size & Alpha */,
                    &layer.appearance.size_over_life,
                    &layer.appearance.alpha_over_life,
                );
            });
        ui.add_space(4.0);
    }
}

fn step_vfx_mini_sim(data: &mut VfxPreviewData, dt: f32) {
    if dt <= 0.0 {
        return;
    }
    let Some(layer) = data.recipe.layers.first() else {
        return;
    };
    let prev_t = data.sim_time;
    data.sim_time += dt;
    let cycle = layer.emission.duration.max(0.8);
    if data.sim_time > cycle {
        data.sim_time %= cycle;
    }

    let mut spawn_count = 0usize;
    if prev_t == 0.0 || data.sim_time < prev_t {
        for b in &layer.emission.bursts {
            spawn_count += (b.count_max.max(b.count_min) as usize).min(48);
        }
    }
    if layer.emission.rate_over_time > 0.0 {
        data.spawn_acc += layer.emission.rate_over_time * dt;
        while data.spawn_acc >= 1.0 {
            data.spawn_acc -= 1.0;
            spawn_count += 1;
        }
    }

    let mut rng = data.rng_state;
    let mut next_rand = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32) / ((1u32 << 24) as f32)
    };

    for _ in 0..spawn_count.min(32) {
        if data.particles.len() >= 180 {
            break;
        }
        let ang = std::f32::consts::FRAC_PI_2 + (next_rand() - 0.5) * 1.65;
        let spd_lo = layer.kinematics.speed_range[0];
        let spd_hi = layer.kinematics.speed_range[1].max(spd_lo);
        let spd = (spd_lo + (spd_hi - spd_lo) * next_rand()).clamp(0.4, 6.0);
        let life_lo = layer.kinematics.lifetime_range[0].max(0.15);
        let life_hi = layer.kinematics.lifetime_range[1].max(life_lo);
        let life = life_lo + (life_hi - life_lo) * next_rand();
        let x0 = (next_rand() - 0.5) * 0.16;
        let seed_val = (next_rand() * 1_000_000.0) as u32;
        data.particles.push(MiniParticle {
            x: x0,
            y: 0.0,
            vx: ang.cos() * spd * 0.45,
            vy: ang.sin() * spd * 0.45,
            age: 0.0,
            life,
            size: layer.appearance.base_size.clamp(0.06, 0.45),
            seed: seed_val,
        });
    }
    data.rng_state = rng;

    let grav = -3.8 * layer.kinematics.gravity_mult;
    let drag = (1.0 - layer.kinematics.drag.clamp(0.0, 5.0) * dt).clamp(0.5, 1.0);
    for p in &mut data.particles {
        p.age += dt;
        p.vy += grav * dt;
        p.vx *= drag;
        p.vy *= drag;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
    }
    data.particles.retain(|p| p.age < p.life);
}

fn draw_mini_curve_strip(
    ui: &mut Ui,
    label: &str,
    curve_a: &engine_curve::Curve1D,
    curve_b: &engine_curve::Curve1D,
) {
    let w = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(vec2(w, 34.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(2), theme::BG_INPUT);
    ui.painter().rect_stroke(rect, CornerRadius::same(2), Stroke::new(1.0, theme::BORDER_SUBTLE), egui::StrokeKind::Inside);

    let mut pts_a = Vec::with_capacity(24);
    let mut pts_b = Vec::with_capacity(24);
    for i in 0..24 {
        let u = i as f32 / 23.0;
        let x = rect.left() + 3.0 + u * (rect.width() - 6.0);
        let ya = rect.bottom() - 3.0 - curve_a.eval(u).clamp(0.0, 1.5) / 1.5 * (rect.height() - 6.0);
        let yb = rect.bottom() - 3.0 - curve_b.eval(u).clamp(0.0, 1.0) * (rect.height() - 6.0);
        pts_a.push(pos2(x, ya));
        pts_b.push(pos2(x, yb));
    }
    ui.painter().add(egui::Shape::line(pts_a, Stroke::new(1.5, theme::CAT_VFX)));
    ui.painter().add(egui::Shape::line(pts_b, Stroke::new(1.2, theme::ACCENT_BLUE)));
    ui.painter().text(
        pos2(rect.left() + 4.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(9.5),
        theme::TEXT_MUTED,
    );
}

fn draw_contacts_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut ContactsPreviewData,
    writable: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal(|ui| {
        ui.strong(&data.matrix.name);
        let n_rules = data.matrix.rules.len();
        ui.weak(tf("preview.viewer.n_rules_rules", &[("n_rules", &n_rules)]) /* ({n_rules} rules) */);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.toggle_value(&mut data.show_raw, t("preview.viewer.raw_ron") /* Raw RON */);
        });
    });
    ui.add_space(4.0);

    if data.show_raw {
        draw_editable_code_block(
            ui,
            rel_path,
            &data.raw_text,
            &mut data.editing,
            &mut data.edit_draft,
            writable,
            CodeSyntax::Ron,
            compact,
            actions,
        );
        return;
    }

    egui::Grid::new(("contacts_matrix_grid", rel_path))
        .striped(true)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            for h in [
                t("preview.viewer.surface_pair") /* Surface Pair */,
                t("preview.viewer.vfx") /* VFX */,
                t("common.audio") /* Audio */,
                t("preview.viewer.rumble") /* Rumble */,
            ] {
                ui.label(egui::RichText::new(h).strong().size(11.0).color(theme::TEXT_MUTED));
            }
            ui.end_row();
            for rule in &data.matrix.rules {
                ui.label(
                    egui::RichText::new(format!("{} × {}", rule.surface_a, rule.surface_b))
                        .size(11.0)
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                ui.label(
                    egui::RichText::new(rule.vfx_recipe.as_deref().unwrap_or("—"))
                        .size(10.5)
                        .color(theme::CAT_VFX),
                );
                ui.label(
                    egui::RichText::new(rule.audio_event.as_deref().unwrap_or("—"))
                        .size(10.5)
                        .color(theme::CAT_AUDIO),
                );
                let rumble_str = rule
                    .rumble
                    .map(|r| format!("{:.1}/{:.1} ({:.2}s)", r[0], r[1], r[2]))
                    .unwrap_or_else(|| "—".into());
                ui.label(egui::RichText::new(rumble_str).size(10.5).color(theme::TEXT_SECONDARY));
                ui.end_row();
            }
        });
}

// ─────────────────────────── 8. Sequence Multi-Track Timeline Viewer ───────────────────────────

fn draw_sequence_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut SequencePreviewData,
    writable: bool,
    is_playing: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal_wrapped(|ui| {
        if icons::icon_label_button(
            ui,
            IconKind::Sequence,
            theme::CAT_SEQUENCE,
            t("preview.viewer.open_sequencer") /* Open Sequencer */,
            false,
        )
        .clicked()
        {
            actions.focus_sequencer = true;
        }
        ui.add_enabled_ui(!is_playing, |ui| {
            if ui
                .small_button(t("preview.viewer.spawn_sequencer") /* + Spawn Sequencer */)
                .clicked()
            {
                actions.spawn_sequencer_uri = Some(format!("res://{rel_path}"));
            }
        });
        ui.toggle_value(&mut data.show_raw, t("preview.viewer.raw_ron") /* Raw RON */);
    });
    ui.add_space(4.0);

    if data.show_raw {
        draw_editable_code_block(
            ui,
            rel_path,
            &data.raw_text,
            &mut data.editing,
            &mut data.edit_draft,
            writable,
            CodeSyntax::Ron,
            compact,
            actions,
        );
        return;
    }

    let seq = &data.asset;
    draw_meta_grid(ui, ("seq_meta", rel_path), &[
        (t("preview.viewer.name") /* Name */, seq.name.clone()),
        (t("preview.viewer.duration") /* Duration */, format!("{:.2} s @ {:.0} fps", seq.duration, seq.fps)),
        (t("preview.viewer.tracks") /* Tracks */, format!("{}", seq.tracks.len())),
        (
            t("preview.viewer.loop_mode") /* Loop Mode */,
            sequence_loop_mode_label(seq.loop_mode).to_string(),
        ),
    ]);

    ui.add_space(6.0);
    let dur = seq.duration.max(0.1);
    for track in &seq.tracks {
        let (col, times) = sequence_track_color_and_times(track);
        ui.horizontal(|ui| {
            ui.add_sized(
                [92.0, 18.0],
                egui::Label::new(
                    egui::RichText::new(track.name())
                        .size(11.0)
                        .color(theme::TEXT_PRIMARY),
                )
                .truncate(),
            );
            let lane_w = ui.available_width().max(70.0);
            let (rect, _) = ui.allocate_exact_size(vec2(lane_w, 16.0), Sense::hover());
            ui.painter().rect_filled(rect, CornerRadius::same(2), theme::BG_INPUT);
            ui.painter().rect_stroke(rect, CornerRadius::same(2), Stroke::new(1.0, theme::BORDER_SUBTLE), egui::StrokeKind::Inside);
            for t in times {
                let u = (t / dur).clamp(0.0, 1.0);
                let cx = rect.left() + 4.0 + u * (rect.width() - 8.0);
                let cy = rect.center().y;
                let diamond = vec![
                    pos2(cx, cy - 4.0),
                    pos2(cx + 4.0, cy),
                    pos2(cx, cy + 4.0),
                    pos2(cx - 4.0, cy),
                ];
                ui.painter().add(egui::Shape::convex_polygon(diamond, col, Stroke::NONE));
            }
        });
    }
}

fn sequence_loop_mode_label(mode: engine_cinematics::SequenceLoopMode) -> &'static str {
    match mode {
        engine_cinematics::SequenceLoopMode::Once => t("preview.viewer.once") /* Once */,
        engine_cinematics::SequenceLoopMode::Loop => t("preview.viewer.loop") /* Loop */,
        engine_cinematics::SequenceLoopMode::PingPong => t("preview.viewer.pingpong") /* PingPong */,
    }
}

fn sequence_track_color_and_times(track: &SequenceTrack) -> (Color32, Vec<f32>) {
    match track {
        SequenceTrack::CameraCut { segments, .. } => {
            (theme::CAT_SCENE, segments.iter().map(|s| s.start).collect())
        }
        SequenceTrack::Transform { keys, .. } => {
            (theme::CAT_MESH, keys.iter().map(|k| k.time).collect())
        }
        SequenceTrack::SkeletalAnim { segments, .. } => {
            (theme::CAT_GAMEPLAY, segments.iter().map(|s| s.start).collect())
        }
        SequenceTrack::LightingAndStyle { keys, .. } => {
            (theme::CAT_LIGHT, keys.iter().map(|k| k.time).collect())
        }
        SequenceTrack::AudioRtpc { curve, .. } => {
            (theme::CAT_AUDIO, curve.keys.iter().map(|k| k.time).collect())
        }
        SequenceTrack::VfxAndVolume { events, .. } => {
            (theme::CAT_VFX, events.iter().map(|e| e.time).collect())
        }
        SequenceTrack::AudioEvent { events, .. } => {
            (theme::CAT_AUDIO, events.iter().map(|e| e.time).collect())
        }
        SequenceTrack::EventMarker { markers, .. } => {
            (theme::CAT_SCRIPT, markers.iter().map(|m| m.time).collect())
        }
        SequenceTrack::SubSequence { segments, .. } => {
            (theme::CAT_SEQUENCE, segments.iter().map(|s| s.start).collect())
        }
    }
}

// ─────────────────────────── 9. Enhanced Input Config Viewer ───────────────────────────

fn draw_input_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut InputPreviewData,
    writable: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal(|ui| {
        if icons::icon_label_button(
            ui,
            IconKind::Input,
            theme::CAT_INPUT,
            t("preview.viewer.open_input_debugger") /* Open Input Debugger */,
            false,
        )
        .clicked()
        {
            actions.focus_input_panel = true;
        }
        ui.toggle_value(&mut data.show_raw, t("preview.viewer.raw_ron") /* Raw RON */);
    });
    ui.add_space(4.0);

    if data.show_raw {
        draw_editable_code_block(
            ui,
            rel_path,
            &data.raw_text,
            &mut data.editing,
            &mut data.edit_draft,
            writable,
            CodeSyntax::Ron,
            compact,
            actions,
        );
        return;
    }

    draw_meta_grid(ui, ("input_meta", rel_path), &[
        (t("preview.viewer.actions") /* Actions */, format!("{}", data.asset.actions.len())),
        (t("preview.viewer.contexts") /* Contexts */, format!("{}", data.asset.contexts.len())),
        (t("preview.viewer.schemes") /* Schemes */, format!("{}", data.asset.control_schemes.len())),
    ]);

    ui.add_space(6.0);
    for (ctx_name, ctx) in &data.asset.contexts {
        egui::Frame::new()
            .fill(theme::BG_CARD)
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(ctx_name);
                    let prio = ctx.default_priority;
                    let n_map = ctx.mappings.len();
                    ui.weak(tf("preview.viewer.prio_prio_n_map_bindings", &[("prio", &prio), ("n_map", &n_map)]) /* prio {prio} · {n_map} bindings */);
                });
                ui.separator();
                for m in &ctx.mappings {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(&m.action)
                                .strong()
                                .size(11.0)
                                .color(theme::CAT_INPUT),
                        );
                        ui.label(
                            egui::RichText::new(format!("{:?}", m.source))
                                .size(10.5)
                                .monospace()
                                .color(theme::TEXT_SECONDARY),
                        );
                    });
                }
            });
        ui.add_space(4.0);
    }
}

// ─────────────────────────── 10. Markdown Document Viewer & Editor ───────────────────────────

#[allow(clippy::too_many_arguments)]
fn draw_markdown_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut MarkdownPreviewData,
    markdown_cache: &mut egui_commonmark::CommonMarkCache,
    writable: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    let dirty = data.mode == MarkdownViewMode::Edit && data.edit_draft != data.raw_text;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        if ui
            .selectable_label(data.mode == MarkdownViewMode::Rendered, t("preview.viewer.preview") /* Preview */)
            .clicked()
        {
            data.mode = MarkdownViewMode::Rendered;
        }
        if ui
            .selectable_label(data.mode == MarkdownViewMode::Raw, t("preview.viewer.raw") /* Raw */)
            .clicked()
        {
            data.mode = MarkdownViewMode::Raw;
        }
        if writable {
            if ui
                .selectable_label(data.mode == MarkdownViewMode::Edit, t("preview.viewer.edit") /* Edit */)
                .clicked()
            {
                data.mode = MarkdownViewMode::Edit;
            }
            if data.mode == MarkdownViewMode::Edit {
                let save_clicked = ui
                    .add_enabled(dirty, egui::Button::new(t("common.save") /* Save */))
                    .clicked();
                let ctrl_s = ui.input(|i| {
                    (i.modifiers.ctrl || i.modifiers.command) && i.key_pressed(egui::Key::S)
                });
                if (save_clicked || (ctrl_s && dirty)) && dirty {
                    actions.save_text_file = Some((rel_path.to_string(), data.edit_draft.clone()));
                }
                if dirty && ui.small_button(t("preview.viewer.revert") /* Revert */).clicked() {
                    data.edit_draft = data.raw_text.clone();
                }
            }
        } else {
            ui.weak(t("preview.viewer.read_only_splaxpak") /* Read-only (.splaxpak) */);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let n_lines = data.raw_text.lines().count();
            ui.weak(tf("preview.viewer.n_lines_lines", &[("n_lines", &n_lines)]) /* {n_lines} lines */);
        });
    });
    ui.add_space(5.0);

    match data.mode {
        MarkdownViewMode::Rendered => {
            let cmd_len_before = ui.ctx().output(|o| o.commands.len());
            egui::Frame::new()
                .fill(theme::BG_CARD)
                .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(egui::Margin::symmetric(
                    if compact { 8 } else { 14 },
                    if compact { 8 } else { 12 },
                ))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui_commonmark::CommonMarkViewer::new().show(
                        ui,
                        markdown_cache,
                        &data.raw_text,
                    );
                });

            // Intercept internal project links (`res://...` or relative paths) so Studio handles them natively
            let mut intercepted_url: Option<String> = None;
            ui.ctx().output_mut(|o| {
                let mut idx = cmd_len_before;
                while idx < o.commands.len() {
                    let is_internal = match &o.commands[idx] {
                        egui::OutputCommand::OpenUrl(open) => {
                            let u = open.url.trim();
                            u.starts_with("res://")
                                || (!u.starts_with("http://")
                                    && !u.starts_with("https://")
                                    && !u.starts_with("mailto:")
                                    && !u.starts_with('#'))
                        }
                        _ => false,
                    };
                    if is_internal {
                        if let egui::OutputCommand::OpenUrl(open) = o.commands.remove(idx) {
                            intercepted_url = Some(open.url);
                        }
                    } else {
                        idx += 1;
                    }
                }
            });

            if let Some(url) = intercepted_url {
                if let Some(target_rel) = resolve_markdown_project_link(rel_path, &url) {
                    if classify_asset_path(&target_rel) == AssetKind::Scene {
                        actions.open_scene_uri = Some(format!("res://{target_rel}"));
                    } else {
                        actions.open_in_viewer = Some(target_rel);
                    }
                }
            }
        }
        MarkdownViewMode::Raw => {
            let max_h = if compact {
                260.0
            } else {
                ui.available_height().max(340.0)
            };
            draw_readonly_highlighted_code(ui, &data.raw_text, CodeSyntax::Plain, max_h);
        }
        MarkdownViewMode::Edit => {
            if writable {
                let max_h = if compact {
                    260.0
                } else {
                    ui.available_height().max(340.0)
                };
                egui::ScrollArea::vertical()
                    .id_salt(("md_edit_scroll", rel_path))
                    .max_height(max_h)
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut data.edit_draft)
                                .font(egui::TextStyle::Monospace)
                                .desired_width(f32::INFINITY)
                                .desired_rows(if compact { 14 } else { 32 })
                                .code_editor(),
                        );
                    });
            }
        }
    }
}

fn resolve_markdown_project_link(current_doc_rel: &str, raw_url: &str) -> Option<String> {
    let trimmed = raw_url.trim();
    let without_frag = trimmed.split('#').next().unwrap_or(trimmed).trim();
    if without_frag.is_empty() {
        return None;
    }
    if let Some(rest) = without_frag.strip_prefix("res://") {
        return normalize_rel_segments(rest);
    }
    let parent = match current_doc_rel.rsplit_once('/') {
        Some((p, _)) => p,
        None => "",
    };
    let combined = if parent.is_empty() {
        without_frag.to_string()
    } else {
        format!("{parent}/{without_frag}")
    };
    normalize_rel_segments(&combined)
}

fn normalize_rel_segments(path: &str) -> Option<String> {
    let normalized = path.replace('\\', "/");
    let mut stack: Vec<&str> = Vec::new();
    for seg in normalized.split('/') {
        match seg {
            "" | "." => continue,
            ".." => {
                stack.pop()?;
            }
            other => stack.push(other),
        }
    }
    if stack.is_empty() {
        None
    } else {
        Some(stack.join("/"))
    }
}

// ─────────────────────────── 11. Generic Data / Config / Shader / Text Viewer ───────────────────────────

fn draw_text_data_viewer(
    ui: &mut Ui,
    rel_path: &str,
    data: &mut TextDataPreviewData,
    writable: bool,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(&data.format_label)
                .strong()
                .size(11.0)
                .color(theme::CAT_DATA),
        );
        let n_lines = data.raw_text.lines().count();
        ui.weak(tf("preview.viewer.n_lines_lines", &[("n_lines", &n_lines)]) /* {n_lines} lines */);
        if let Some(ref st) = data.validation_status {
            match st {
                Ok(()) => {
                    ui.colored_label(theme::PLAY_GREEN, t("preview.viewer.valid") /* Valid */);
                }
                Err(e) => {
                    ui.colored_label(theme::ERROR_RED, t("preview.viewer.parse_error") /* Parse Error */)
                        .on_hover_text(e);
                }
            }
        }
    });
    ui.add_space(4.0);
    let syntax = match data.format_label.as_str() {
        "JSON" | "LUAURC" => CodeSyntax::Json,
        "WGSL" => CodeSyntax::Wgsl,
        "RON" => CodeSyntax::Ron,
        _ => CodeSyntax::Plain,
    };
    draw_editable_code_block(
        ui,
        rel_path,
        &data.raw_text,
        &mut data.editing,
        &mut data.edit_draft,
        writable,
        syntax,
        compact,
        actions,
    );
}

fn draw_binary_info_viewer(ui: &mut Ui, info: &BinaryInfoData) {
    ui.label(
        egui::RichText::new(tf("preview.viewer.binary_asset_size_bytes_bytes", &[("size_bytes", &info.size_bytes)]) /* Binary Asset ({size_bytes} bytes) */)
        .strong()
        .color(theme::TEXT_SECONDARY),
    );
    ui.add_space(4.0);
    egui::Frame::new()
        .fill(theme::BG_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::same(6))
        .show(ui, |ui| {
            if info.size_bytes as usize > super::MAX_PREVIEW_FILE_BYTES {
                let mb = info.size_bytes as f64 / (1024.0 * 1024.0);
                ui.label(
                    egui::RichText::new(tf("preview.viewer.file_too_large_live_preview", &[("mb", &format!("{:.1}", mb))]) /* File too large for live preview ({mb} MB > 32 MB limit) */)
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
                );
            } else {
                ui.label(
                    egui::RichText::new(&info.hex_head)
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            }
        });
}

// ─────────────────────────── Shared UI & Syntax Highlighter Helpers ───────────────────────────

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CodeSyntax {
    Luau,
    Ron,
    Json,
    Wgsl,
    Plain,
}

#[allow(clippy::too_many_arguments)]
fn draw_editable_code_block(
    ui: &mut Ui,
    rel_path: &str,
    raw_text: &str,
    editing: &mut bool,
    edit_draft: &mut String,
    writable: bool,
    syntax: CodeSyntax,
    compact: bool,
    actions: &mut AssetPreviewActions,
) {
    let dirty = *editing && edit_draft != raw_text;
    ui.horizontal(|ui| {
        if writable {
            if ui.selectable_label(!*editing, t("preview.viewer.view") /* View */).clicked() {
                *editing = false;
            }
            if ui.selectable_label(*editing, t("preview.viewer.edit") /* Edit */).clicked() {
                *editing = true;
            }
            if *editing {
                let save_clicked = ui
                    .add_enabled(dirty, egui::Button::new(t("common.save") /* Save */))
                    .clicked();
                let ctrl_s = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command) && i.key_pressed(egui::Key::S));
                if (save_clicked || (ctrl_s && dirty)) && dirty {
                    actions.save_text_file = Some((rel_path.to_string(), edit_draft.clone()));
                }
                if dirty && ui.small_button(t("preview.viewer.revert") /* Revert */).clicked() {
                    *edit_draft = raw_text.to_string();
                }
            }
        } else {
            ui.weak(t("preview.viewer.read_only_splaxpak") /* Read-only (.splaxpak) */);
        }
    });
    ui.add_space(3.0);

    let max_h = if compact {
        240.0
    } else {
        ui.available_height().max(340.0)
    };
    if *editing && writable {
        egui::ScrollArea::vertical()
            .id_salt(("code_edit_scroll", rel_path))
            .max_height(max_h)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(edit_draft)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .desired_rows(if compact { 14 } else { 26 })
                        .code_editor(),
                );
            });
    } else {
        draw_readonly_highlighted_code(ui, raw_text, syntax, max_h);
    }
}

fn draw_readonly_highlighted_code(ui: &mut Ui, text: &str, syntax: CodeSyntax, max_h: f32) {
    egui::Frame::new()
        .fill(theme::BG_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::same(6))
        .show(ui, |ui| {
            egui::ScrollArea::both()
                .max_height(max_h)
                .show(ui, |ui| {
                    let job = highlight_code_job(text, syntax);
                    ui.label(job);
                });
        });
}

fn highlight_code_job(text: &str, syntax: CodeSyntax) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let font = FontId::monospace(11.5);
    let fmt = |color: Color32| TextFormat {
        font_id: font.clone(),
        color,
        ..Default::default()
    };

    let kw_col = Color32::from_rgb(198, 120, 221);
    let str_col = Color32::from_rgb(152, 195, 121);
    let num_col = Color32::from_rgb(209, 154, 102);
    let cmt_col = Color32::from_rgb(106, 115, 130);
    let num_gutter = Color32::from_rgb(86, 94, 108);

    let luau_kw = [
        "local", "function", "end", "if", "then", "else", "elseif", "for", "while", "do",
        "return", "and", "or", "not", "true", "false", "nil", "type", "export", "in", "break",
        "continue", "repeat", "until",
    ];
    let wgsl_kw = [
        "fn", "let", "var", "struct", "return", "if", "else", "for", "while", "uniform",
        "storage", "read", "read_write", "vec2", "vec3", "vec4", "mat4x4", "f32", "u32", "i32",
    ];

    for (line_no, line) in text.lines().take(500).enumerate() {
        job.append(&format!("{:>3}  ", line_no + 1), 0.0, fmt(num_gutter));
        let trimmed = line.trim_start();
        let is_comment = match syntax {
            CodeSyntax::Luau => trimmed.starts_with("--"),
            CodeSyntax::Ron | CodeSyntax::Wgsl => trimmed.starts_with("//"),
            _ => false,
        };
        if is_comment {
            job.append(line, 0.0, fmt(cmt_col));
            job.append("\n", 0.0, fmt(theme::TEXT_PRIMARY));
            continue;
        }

        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            // Inline comment
            if syntax == CodeSyntax::Luau && b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
                job.append(&line[i..], 0.0, fmt(cmt_col));
                break;
            }
            if matches!(syntax, CodeSyntax::Ron | CodeSyntax::Wgsl)
                && b == b'/'
                && i + 1 < bytes.len()
                && bytes[i + 1] == b'/'
            {
                job.append(&line[i..], 0.0, fmt(cmt_col));
                break;
            }
            // String literal
            if b == b'"' || (syntax == CodeSyntax::Luau && b == b'\'') {
                let quote = b;
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == quote {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                job.append(&line[start..i], 0.0, fmt(str_col));
                continue;
            }
            // Number
            if b.is_ascii_digit() {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_') {
                    i += 1;
                }
                job.append(&line[start..i], 0.0, fmt(num_col));
                continue;
            }
            // Identifier / Keyword
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                let is_kw = match syntax {
                    CodeSyntax::Luau => luau_kw.contains(&word),
                    CodeSyntax::Wgsl => wgsl_kw.contains(&word),
                    CodeSyntax::Ron | CodeSyntax::Json => {
                        matches!(word, "true" | "false" | "null" | "Some" | "None")
                    }
                    CodeSyntax::Plain => false,
                };
                job.append(word, 0.0, fmt(if is_kw { kw_col } else { theme::TEXT_PRIMARY }));
                continue;
            }
            // UTF-8 safe single character advance
            let ch = line[i..].chars().next().unwrap();
            let next = i + ch.len_utf8();
            job.append(&line[i..next], 0.0, fmt(theme::TEXT_SECONDARY));
            i = next;
        }
        job.append("\n", 0.0, fmt(theme::TEXT_PRIMARY));
    }

    if text.lines().count() > 500 {
        let omitted = text.lines().count() - 500;
        job.append(
            &tf("preview.viewer.omitted_more_lines_preview_switch", &[("omitted", &omitted)]) /* ... ({omitted} more lines omitted in preview; switch to Edit to inspect full file)\n */,
            0.0,
            fmt(cmt_col),
        );
    }
    job
}

fn draw_meta_grid(ui: &mut Ui, id: (&str, &str), rows: &[(&str, String)]) {
    egui::Frame::new()
        .fill(theme::BG_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::same(6))
        .show(ui, |ui| {
            egui::Grid::new(id)
                .num_columns(2)
                .spacing([12.0, 3.0])
                .show(ui, |ui| {
                    for (k, v) in rows {
                        ui.label(egui::RichText::new(*k).size(11.0).color(theme::TEXT_MUTED));
                        ui.label(egui::RichText::new(v).size(11.0).color(theme::TEXT_PRIMARY));
                        ui.end_row();
                    }
                });
        });
}

fn paint_checkerboard(painter: &egui::Painter, rect: Rect, cell: f32) {
    let cols = (rect.width() / cell).ceil() as i32;
    let rows = (rect.height() / cell).ceil() as i32;
    let dark = Color32::from_rgb(30, 33, 40);
    let light = Color32::from_rgb(44, 48, 56);
    for y in 0..rows {
        for x in 0..cols {
            let min = pos2(rect.left() + x as f32 * cell, rect.top() + y as f32 * cell);
            let max = pos2((min.x + cell).min(rect.right()), (min.y + cell).min(rect.bottom()));
            painter.rect_filled(
                Rect::from_min_max(min, max),
                CornerRadius::ZERO,
                if (x + y) % 2 == 0 { dark } else { light },
            );
        }
    }
}
