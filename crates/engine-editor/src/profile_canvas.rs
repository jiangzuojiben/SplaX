//! Embedded interactive 2D Profile / Lathe / Polygon Node Canvas (`egui`)
//! for authoring `SdfShape::LatheProfile`, `SdfShape::ExtrudePolygon`, and `SweepProfile::Polygon2D`.

use crate::i18n::t;
use egui::{Color32, CornerRadius, Pos2, Sense, Stroke, Ui, pos2, vec2};

/// Mode of the 2D profile editor canvas.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProfileCanvasMode {
    /// Closed 2D polygon loop in `[-range, range]²` (for `ExtrudePolygon` & `SweepProfile::Polygon2D`).
    ClosedPolygon,
    /// Open half-profile `(radius >= 0, height)` revolved around the vertical Y axis (for `LatheProfile`).
    LatheHalfProfile,
}

/// Interactive 2D vector profile canvas embedded inside the Studio Inspector.
///
/// Controls:
/// - **Drag vertex**: move control point (hold `Shift` to snap to 0.05 grid)
/// - **Click empty canvas**: append a new vertex (or insert on nearest segment)
/// - **Right-click vertex**: delete vertex (when > min_points)
///
/// Returns `true` whenever `points` was modified.
pub fn draw_profile_canvas_2d(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash,
    points: &mut Vec<[f32; 2]>,
    mode: ProfileCanvasMode,
    range: f32,
) -> bool {
    let mut changed = false;
    let range = range.clamp(0.25, 10.0);
    let min_pts = match mode {
        ProfileCanvasMode::ClosedPolygon => 3,
        ProfileCanvasMode::LatheHalfProfile => 2,
    };

    let avail_w = ui.available_width().clamp(160.0, 280.0);
    let canvas_size = vec2(avail_w, avail_w * 0.78);
    let (rect, resp) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    // Background & border
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(20, 23, 30));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_rgb(56, 64, 80)),
        egui::StrokeKind::Inside,
    );

    let to_screen = |p: [f32; 2]| -> Pos2 {
        let nx = match mode {
            ProfileCanvasMode::ClosedPolygon => (p[0] / range) * 0.45 + 0.5,
            ProfileCanvasMode::LatheHalfProfile => (p[0] / range) * 0.78 + 0.14,
        };
        let ny = 0.5 - (p[1] / range) * 0.45;
        pos2(rect.left() + nx * rect.width(), rect.top() + ny * rect.height())
    };
    let from_screen = |s: Pos2, snap: bool| -> [f32; 2] {
        let nx = (s.x - rect.left()) / rect.width().max(1.0);
        let ny = (s.y - rect.top()) / rect.height().max(1.0);
        let mut x = match mode {
            ProfileCanvasMode::ClosedPolygon => ((nx - 0.5) / 0.45) * range,
            ProfileCanvasMode::LatheHalfProfile => (((nx - 0.14) / 0.78) * range).max(0.02),
        };
        let mut y = ((0.5 - ny) / 0.45) * range;
        if snap {
            x = (x * 20.0).round() / 20.0;
            y = (y * 20.0).round() / 20.0;
        }
        [x.clamp(-range, range), y.clamp(-range, range)]
    };

    // Subtle grid lines & axes
    let grid_col = Color32::from_rgba_unmultiplied(110, 125, 150, 32);
    for k in -4..=4 {
        let v = k as f32 * (range * 0.25);
        let p0 = to_screen([v, -range]);
        let p1 = to_screen([v, range]);
        if p0.x >= rect.left() && p0.x <= rect.right() {
            painter.line_segment([pos2(p0.x, rect.top()), pos2(p1.x, rect.bottom())], Stroke::new(1.0, grid_col));
        }
        let h0 = to_screen([-range, v]);
        if h0.y >= rect.top() && h0.y <= rect.bottom() {
            painter.line_segment([pos2(rect.left(), h0.y), pos2(rect.right(), h0.y)], Stroke::new(1.0, grid_col));
        }
    }
    let origin = to_screen([0.0, 0.0]);
    let axis_col = match mode {
        ProfileCanvasMode::LatheHalfProfile => Color32::from_rgb(245, 190, 75),
        ProfileCanvasMode::ClosedPolygon => Color32::from_rgba_unmultiplied(150, 165, 190, 85),
    };
    painter.line_segment(
        [pos2(origin.x, rect.top()), pos2(origin.x, rect.bottom())],
        Stroke::new(1.3, axis_col),
    );
    painter.line_segment(
        [pos2(rect.left(), origin.y), pos2(rect.right(), origin.y)],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 165, 190, 65)),
    );

    // Persistent dragged vertex index in egui temp memory
    let drag_id = ui.make_persistent_id((id_salt, "profile_drag_idx"));
    let mut active_idx: Option<usize> = ui.ctx().data(|d| d.get_temp(drag_id));

    let pointer = ui.input(|i| i.pointer.hover_pos());
    let snap = ui.input(|i| i.modifiers.shift);
    let mut hovered_idx: Option<usize> = None;
    if let Some(pp) = pointer {
        if rect.contains(pp) {
            let mut best = 10.0f32;
            for (idx, &pt) in points.iter().enumerate() {
                let d = pp.distance(to_screen(pt));
                if d < best {
                    best = d;
                    hovered_idx = Some(idx);
                }
            }
        }
    }

    if resp.drag_started() {
        active_idx = hovered_idx;
    }
    if resp.dragged() {
        if let (Some(idx), Some(pp)) = (active_idx, ui.input(|i| i.pointer.interact_pos())) {
            if idx < points.len() {
                points[idx] = from_screen(pp, snap);
                changed = true;
            }
        }
    }
    if resp.drag_stopped() {
        active_idx = None;
    }

    // Left-click empty space adds a new vertex; right-click vertex deletes it
    if resp.clicked() && hovered_idx.is_none() && points.len() < 32 {
        if let Some(pp) = resp.interact_pointer_pos() {
            points.push(from_screen(pp, snap));
            changed = true;
        }
    }
    if resp.secondary_clicked() {
        if let Some(idx) = hovered_idx {
            if points.len() > min_pts && idx < points.len() {
                points.remove(idx);
                changed = true;
            }
        }
    }

    ui.ctx().data_mut(|d| {
        if let Some(idx) = active_idx {
            d.insert_temp(drag_id, idx);
        } else {
            d.remove::<usize>(drag_id);
        }
    });

    // Draw polyline / closed polygon
    if points.len() >= 2 {
        let mut screen_pts: Vec<Pos2> = points.iter().map(|&p| to_screen(p)).collect();
        if mode == ProfileCanvasMode::ClosedPolygon {
            screen_pts.push(screen_pts[0]);
        }
        painter.add(egui::Shape::line(
            screen_pts,
            Stroke::new(2.0, Color32::from_rgb(96, 205, 255)),
        ));
    }

    // Draw mirrored ghost silhouette for LatheHalfProfile
    if mode == ProfileCanvasMode::LatheHalfProfile && points.len() >= 2 {
        let ghost: Vec<Pos2> = points
            .iter()
            .map(|&p| {
                let s = to_screen(p);
                pos2(origin.x - (s.x - origin.x), s.y)
            })
            .collect();
        painter.add(egui::Shape::line(
            ghost,
            Stroke::new(1.1, Color32::from_rgba_unmultiplied(96, 205, 255, 75)),
        ));
    }

    // Draw draggable vertex handles
    for (idx, &pt) in points.iter().enumerate() {
        let sp = to_screen(pt);
        let hi = active_idx == Some(idx) || hovered_idx == Some(idx);
        let col = if hi {
            Color32::from_rgb(255, 224, 92)
        } else {
            Color32::from_rgb(235, 245, 255)
        };
        painter.circle_filled(sp, if hi { 5.2 } else { 3.8 }, col);
        painter.circle_stroke(sp, if hi { 5.2 } else { 3.8 }, Stroke::new(1.0, Color32::from_rgb(22, 26, 36)));
    }

    let hint = match mode {
        ProfileCanvasMode::ClosedPolygon => t("profiler.lmb_drag_move_click_add") /* LMB drag: move • Click: add • RMB: del • Shift: snap */,
        ProfileCanvasMode::LatheHalfProfile => t("profiler.yellow_y_axis_lmb_drag") /* Yellow = Y-axis • LMB drag: move • Click: add • RMB: del */,
    };
    ui.small(egui::RichText::new(hint).color(Color32::from_rgb(150, 160, 178)));

    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_canvas_modes_are_distinct() {
        assert_ne!(ProfileCanvasMode::ClosedPolygon, ProfileCanvasMode::LatheHalfProfile);
    }
}
