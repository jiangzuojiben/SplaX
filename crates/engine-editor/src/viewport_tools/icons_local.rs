//! Self-contained vector micro-icons for the Viewport Level-Design Tool Rail.
//! Keeps `crates/engine-editor/src/icons.rs` untouched until REQ-12 unifies icon sets.

use crate::icons::{self, IconKind};
use egui::{Color32, CornerRadius, Painter, Rect, Stroke, pos2, vec2};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RailIcon {
    ChevronLeft,
    ChevronRight,
    RaySnap,
    Stamp,
    SnapGround,
    NormalAlign,
    Magnet,
    LevelUpright,
    Randomize,
    Settings,
}

pub fn paint_rail_icon(painter: &Painter, rect: Rect, icon: RailIcon, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height());
    let r = s * 0.42;
    let stroke = Stroke::new((s * 0.11).clamp(1.2, 2.0), color);
    let thin = Stroke::new((s * 0.09).clamp(1.0, 1.6), color);

    match icon {
        RailIcon::Settings => icons::paint_icon(painter, rect, IconKind::Settings, color),
        RailIcon::ChevronLeft => {
            painter.line_segment([pos2(c.x + r * 0.35, c.y - r * 0.65), pos2(c.x - r * 0.35, c.y)], stroke);
            painter.line_segment([pos2(c.x - r * 0.35, c.y), pos2(c.x + r * 0.35, c.y + r * 0.65)], stroke);
        }
        RailIcon::ChevronRight => {
            painter.line_segment([pos2(c.x - r * 0.35, c.y - r * 0.65), pos2(c.x + r * 0.35, c.y)], stroke);
            painter.line_segment([pos2(c.x + r * 0.35, c.y), pos2(c.x - r * 0.35, c.y + r * 0.65)], stroke);
        }
        RailIcon::RaySnap => {
            // Target reticle + incoming ray arrow
            painter.circle_stroke(pos2(c.x + r * 0.15, c.y + r * 0.20), r * 0.52, thin);
            painter.circle_filled(pos2(c.x + r * 0.15, c.y + r * 0.20), r * 0.17, color);
            painter.line_segment(
                [pos2(c.x - r * 0.85, c.y - r * 0.85), pos2(c.x - r * 0.10, c.y - r * 0.05)],
                stroke,
            );
        }
        RailIcon::Stamp => {
            // Stamp handle + base plate + ground line
            painter.circle_filled(pos2(c.x, c.y - r * 0.55), r * 0.28, color);
            painter.line_segment([pos2(c.x, c.y - r * 0.30), pos2(c.x, c.y + r * 0.22)], stroke);
            let plate = Rect::from_center_size(pos2(c.x, c.y + r * 0.38), vec2(r * 1.45, r * 0.36));
            painter.rect_filled(plate, CornerRadius::same(1), color);
            painter.line_segment(
                [pos2(c.x - r * 0.85, c.y + r * 0.78), pos2(c.x + r * 0.85, c.y + r * 0.78)],
                thin,
            );
        }
        RailIcon::SnapGround => {
            // Downward arrow onto horizontal floor line
            painter.line_segment([pos2(c.x, c.y - r * 0.82), pos2(c.x, c.y + r * 0.35)], stroke);
            painter.line_segment([pos2(c.x - r * 0.42, c.y - r * 0.05), pos2(c.x, c.y + r * 0.38)], stroke);
            painter.line_segment([pos2(c.x + r * 0.42, c.y - r * 0.05), pos2(c.x, c.y + r * 0.38)], stroke);
            painter.line_segment(
                [pos2(c.x - r * 0.82, c.y + r * 0.76), pos2(c.x + r * 0.82, c.y + r * 0.76)],
                stroke,
            );
        }
        RailIcon::NormalAlign => {
            // Sloped surface + perpendicular normal arrow
            painter.line_segment(
                [pos2(c.x - r * 0.82, c.y + r * 0.75), pos2(c.x + r * 0.82, c.y + r * 0.15)],
                stroke,
            );
            painter.line_segment(
                [pos2(c.x, c.y + r * 0.45), pos2(c.x - r * 0.34, c.y - r * 0.65)],
                stroke,
            );
            painter.line_segment(
                [pos2(c.x - r * 0.34, c.y - r * 0.65), pos2(c.x - r * 0.65, c.y - r * 0.25)],
                thin,
            );
            painter.line_segment(
                [pos2(c.x - r * 0.34, c.y - r * 0.65), pos2(c.x + r * 0.05, c.y - r * 0.42)],
                thin,
            );
        }
        RailIcon::Magnet => {
            // U-shaped horseshoe magnet
            painter.line_segment([pos2(c.x - r * 0.55, c.y - r * 0.68), pos2(c.x - r * 0.55, c.y + r * 0.25)], stroke);
            painter.line_segment([pos2(c.x + r * 0.55, c.y - r * 0.68), pos2(c.x + r * 0.55, c.y + r * 0.25)], stroke);
            painter.line_segment([pos2(c.x - r * 0.55, c.y + r * 0.25), pos2(c.x - r * 0.25, c.y + r * 0.68)], stroke);
            painter.line_segment([pos2(c.x - r * 0.25, c.y + r * 0.68), pos2(c.x + r * 0.25, c.y + r * 0.68)], stroke);
            painter.line_segment([pos2(c.x + r * 0.25, c.y + r * 0.68), pos2(c.x + r * 0.55, c.y + r * 0.25)], stroke);
            painter.line_segment([pos2(c.x - r * 0.72, c.y - r * 0.40), pos2(c.x - r * 0.38, c.y - r * 0.40)], thin);
            painter.line_segment([pos2(c.x + r * 0.38, c.y - r * 0.40), pos2(c.x + r * 0.72, c.y - r * 0.40)], thin);
        }
        RailIcon::LevelUpright => {
            // Upright vertical axis + balanced horizon bar
            painter.line_segment([pos2(c.x - r * 0.80, c.y + r * 0.55), pos2(c.x + r * 0.80, c.y + r * 0.55)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.55), pos2(c.x, c.y - r * 0.75)], stroke);
            painter.line_segment([pos2(c.x - r * 0.35, c.y - r * 0.38), pos2(c.x, c.y - r * 0.75)], thin);
            painter.line_segment([pos2(c.x + r * 0.35, c.y - r * 0.38), pos2(c.x, c.y - r * 0.75)], thin);
        }
        RailIcon::Randomize => {
            // Die face with 3 diagonal pips
            let box_r = Rect::from_center_size(c, vec2(r * 1.55, r * 1.55));
            painter.rect_stroke(box_r, CornerRadius::same(2), thin, egui::StrokeKind::Inside);
            painter.circle_filled(pos2(c.x - r * 0.38, c.y - r * 0.38), r * 0.16, color);
            painter.circle_filled(c, r * 0.16, color);
            painter.circle_filled(pos2(c.x + r * 0.38, c.y + r * 0.38), r * 0.16, color);
        }
    }
}
