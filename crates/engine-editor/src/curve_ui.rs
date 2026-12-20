//! Reusable Studio `egui` editors for `engine_curve::Curve1D` and `engine_curve::ColorGradient`
//! (shared across Spline Inspector, M2 VFX Studio, and M3 Sequencer).

use crate::i18n::t;
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use engine_curve::{ColorGradient, Curve1D, CurveKey, GradientStop, KeyInterp};

/// Interactive 2D `Curve1D` editor widget with draggable keyframes, double-click insert,
/// right-click delete, and quick curve presets. Returns `true` when modified.
pub fn draw_curve1d_editor(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash,
    curve: &mut Curve1D,
    height: f32,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        if ui.small_button(t("curve.const_1") /* Const 1 */).clicked() {
            *curve = Curve1D::constant(1.0);
            changed = true;
        }
        if ui.small_button(t("curve.linear_1_0") /* Linear 1→0 */).clicked() {
            *curve = Curve1D::linear(1.0, 0.0);
            changed = true;
        }
        if ui.small_button(t("curve.fadeout") /* FadeOut */).clicked() {
            *curve = Curve1D::fade_out();
            changed = true;
        }
        if ui.small_button(t("curve.bell") /* Bell */).clicked() {
            *curve = Curve1D::bell(1.0);
            changed = true;
        }
    });

    let avail_w = ui.available_width().max(140.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, height.max(54.0)), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, Color32::from_rgb(20, 24, 32));
    painter.rect_stroke(
        rect,
        3.0,
        Stroke::new(1.0, Color32::from_rgb(56, 66, 84)),
        egui::StrokeKind::Inside,
    );

    // Subtle grid lines
    let grid_col = Color32::from_rgba_unmultiplied(90, 105, 130, 55);
    for i in 1..4 {
        let f = i as f32 / 4.0;
        let x = rect.min.x + rect.width() * f;
        let y = rect.min.y + rect.height() * f;
        painter.line_segment([Pos2::new(x, rect.min.y), Pos2::new(x, rect.max.y)], Stroke::new(1.0, grid_col));
        painter.line_segment([Pos2::new(rect.min.x, y), Pos2::new(rect.max.x, y)], Stroke::new(1.0, grid_col));
    }

    let t_min = curve.keys.first().map(|k| k.time).unwrap_or(0.0).min(0.0);
    let t_max = curve.keys.last().map(|k| k.time).unwrap_or(1.0).max(t_min + 1.0);
    let mut v_min = curve.clamp_min.unwrap_or(0.0);
    let mut v_max = curve.clamp_max.unwrap_or(1.0);
    for k in &curve.keys {
        v_min = v_min.min(k.value);
        v_max = v_max.max(k.value);
    }
    if (v_max - v_min).abs() < 0.25 {
        v_max = v_min + 1.0;
    }

    let to_screen = |t: f32, v: f32| -> Pos2 {
        let u = ((t - t_min) / (t_max - t_min).max(1e-5)).clamp(0.0, 1.0);
        let vn = ((v - v_min) / (v_max - v_min).max(1e-5)).clamp(0.0, 1.0);
        Pos2::new(
            rect.min.x + 6.0 + u * (rect.width() - 12.0).max(1.0),
            rect.max.y - 6.0 - vn * (rect.height() - 12.0).max(1.0),
        )
    };
    let from_screen = |p: Pos2| -> (f32, f32) {
        let u = ((p.x - (rect.min.x + 6.0)) / (rect.width() - 12.0).max(1.0)).clamp(0.0, 1.0);
        let vn = (((rect.max.y - 6.0) - p.y) / (rect.height() - 12.0).max(1.0)).clamp(0.0, 1.0);
        (t_min + u * (t_max - t_min), v_min + vn * (v_max - v_min))
    };

    // Sample polyline
    let samples = curve.sample_uniform(48);
    let pts: Vec<Pos2> = samples.iter().map(|&(t, v)| to_screen(t, v)).collect();
    if pts.len() >= 2 {
        painter.add(egui::Shape::line(pts, Stroke::new(1.8, Color32::from_rgb(95, 225, 255))));
    }

    // Draggable control knobs
    let mut drag_idx: Option<usize> = ui.data(|d| d.get_temp(ui.make_persistent_id(&id_salt)));
    if resp.drag_started() {
        if let Some(pointer) = resp.interact_pointer_pos() {
            let mut best = None;
            let mut best_d = 12.0f32;
            for (i, k) in curve.keys.iter().enumerate() {
                let d = to_screen(k.time, k.value).distance(pointer);
                if d < best_d {
                    best_d = d;
                    best = Some(i);
                }
            }
            drag_idx = best;
        }
    }
    if resp.dragged() {
        if let (Some(idx), Some(pointer)) = (drag_idx, resp.interact_pointer_pos()) {
            if let Some(k) = curve.keys.get_mut(idx) {
                let (nt, nv) = from_screen(pointer);
                k.time = nt;
                k.value = nv;
                changed = true;
            }
        }
    }
    if resp.drag_stopped() {
        drag_idx = None;
        curve.sanitize();
    }
    ui.data_mut(|d| d.insert_temp(ui.make_persistent_id(&id_salt), drag_idx));

    // Double-click to add keyframe, secondary-click to remove nearest keyframe
    if resp.double_clicked() {
        if let Some(pointer) = resp.interact_pointer_pos() {
            let (nt, nv) = from_screen(pointer);
            curve.keys.push(CurveKey {
                time: nt,
                value: nv,
                in_tangent: 0.0,
                out_tangent: 0.0,
                interp: KeyInterp::EaseInOut,
            });
            curve.sanitize();
            changed = true;
        }
    } else if resp.secondary_clicked() && curve.keys.len() > 2 {
        if let Some(pointer) = resp.interact_pointer_pos() {
            let mut best = None;
            let mut best_d = 12.0f32;
            for (i, k) in curve.keys.iter().enumerate() {
                let d = to_screen(k.time, k.value).distance(pointer);
                if d < best_d {
                    best_d = d;
                    best = Some(i);
                }
            }
            if let Some(i) = best {
                curve.keys.remove(i);
                curve.sanitize();
                changed = true;
            }
        }
    }

    for (i, k) in curve.keys.iter().enumerate() {
        let p = to_screen(k.time, k.value);
        let col = if drag_idx == Some(i) {
            Color32::from_rgb(255, 220, 80)
        } else {
            Color32::from_rgb(240, 245, 255)
        };
        painter.circle_filled(p, 4.0, col);
        painter.circle_stroke(p, 4.0, Stroke::new(1.0, Color32::from_rgb(20, 24, 32)));
    }
    resp.on_hover_text(t("curve.drag_keyframe_double_click_add") /* Drag keyframe · Double-click: add keyframe · Right-click: delete */);
    changed
}

/// Compact RGBA `ColorGradient` preview & stop editor. Returns `true` when modified.
pub fn draw_color_gradient_editor(ui: &mut egui::Ui, grad: &mut ColorGradient) -> bool {
    let mut changed = false;
    let avail_w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, 18.0), Sense::hover());
    let painter = ui.painter_at(rect);
    let steps = 32usize;
    let dx = rect.width() / steps as f32;
    for i in 0..steps {
        let t = (i as f32 + 0.5) / steps as f32;
        let [r, g, b, a] = grad.eval_rgba8(t);
        let cell = Rect::from_min_size(
            Pos2::new(rect.min.x + i as f32 * dx, rect.min.y),
            Vec2::new(dx + 0.5, rect.height()),
        );
        painter.rect_filled(cell, 0.0, Color32::from_rgba_unmultiplied(r, g, b, a));
    }
    painter.rect_stroke(
        rect,
        2.0,
        Stroke::new(1.0, Color32::from_rgb(70, 80, 98)),
        egui::StrokeKind::Inside,
    );

    let mut remove_idx: Option<usize> = None;
    let can_remove = grad.stops.len() > 2;
    for (i, stop) in grad.stops.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            changed |= ui
                .add(egui::DragValue::new(&mut stop.time).speed(0.01).range(0.0..=1.0).prefix("t:"))
                .changed();
            let mut c = Color32::from_rgba_unmultiplied(
                stop.color[0],
                stop.color[1],
                stop.color[2],
                stop.color[3],
            );
            if ui.color_edit_button_srgba(&mut c).changed() {
                stop.color = c.to_array();
                changed = true;
            }
            if can_remove && ui.small_button("×").clicked() {
                remove_idx = Some(i);
            }
        });
    }
    if let Some(i) = remove_idx {
        grad.stops.remove(i);
        changed = true;
    }
    if ui.small_button(t("curve.stop") /* + Stop */).clicked() {
        grad.stops.push(GradientStop::new(0.5, [255, 200, 90, 255]));
        grad.sanitize();
        changed = true;
    }
    if changed {
        grad.sanitize();
    }
    changed
}
