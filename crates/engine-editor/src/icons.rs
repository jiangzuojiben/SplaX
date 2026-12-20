//! Crisp `egui::Painter` vector icon library for SplaX Studio.
//!
//! Eliminates all OS font Emoji fallback tofu boxes (`□`) by drawing razor-sharp geometric
//! icons aligned to pixel bounds for toolbars, tabs, Outliner rows, Content Browser cards, and Inspector headers.

use egui::emath::GuiRounding as _;
use egui::{Color32, CornerRadius, Painter, Rect, Response, Sense, Stroke, Ui, Vec2, pos2, vec2};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum IconKind {
    Play,
    Pause,
    Step,
    Stop,
    Save,
    Undo,
    Redo,
    Plus,
    Folder,
    FolderOpen,
    Scene,
    Prefab,
    Script,
    Mesh3D,
    Audio,
    Vfx,
    Sequence,
    Input,
    Doc,
    Data,
    FileGeneric,
    Eye,
    EyeOff,
    Search,
    Camera,
    Light,
    Cube,
    Terrain,
    Volume,
    Physics,
    Character,
    Spline,
    Settings,
    Grid,
    List,
    Trash,
    Pin,
    Build,
    Select,
    Paint,
    Chem,
    Destruct,
    Reset,
    Star,
    StarFilled,
    Log,
    Profiler,
    Import,
    Image,
    Preview,
    // Level-design viewport quick tools & hierarchy navigation
    RaySnap,
    SnapGround,
    NormalAlign,
    GizmoMove,
    GizmoRotate,
    GizmoScale,
    Randomize,
    LevelUpright,
    Stamp,
    Duplicate,
    Magnet,
    ChevronLeft,
    ChevronRight,
    TriangleRight,
    TriangleDown,
    EmptyNode,
    GroupNode,
    ExpandAll,
    CollapseAll,
}

impl IconKind {
    pub const ALL: &'static [IconKind] = &[
        IconKind::Play,
        IconKind::Pause,
        IconKind::Step,
        IconKind::Stop,
        IconKind::Save,
        IconKind::Undo,
        IconKind::Redo,
        IconKind::Plus,
        IconKind::Folder,
        IconKind::FolderOpen,
        IconKind::Scene,
        IconKind::Prefab,
        IconKind::Script,
        IconKind::Mesh3D,
        IconKind::Audio,
        IconKind::Vfx,
        IconKind::Sequence,
        IconKind::Input,
        IconKind::Doc,
        IconKind::Data,
        IconKind::FileGeneric,
        IconKind::Eye,
        IconKind::EyeOff,
        IconKind::Search,
        IconKind::Camera,
        IconKind::Light,
        IconKind::Cube,
        IconKind::Terrain,
        IconKind::Volume,
        IconKind::Physics,
        IconKind::Character,
        IconKind::Spline,
        IconKind::Settings,
        IconKind::Grid,
        IconKind::List,
        IconKind::Trash,
        IconKind::Pin,
        IconKind::Build,
        IconKind::Select,
        IconKind::Paint,
        IconKind::Chem,
        IconKind::Destruct,
        IconKind::Reset,
        IconKind::Star,
        IconKind::StarFilled,
        IconKind::Log,
        IconKind::Profiler,
        IconKind::Import,
        IconKind::Image,
        IconKind::Preview,
        IconKind::RaySnap,
        IconKind::SnapGround,
        IconKind::NormalAlign,
        IconKind::GizmoMove,
        IconKind::GizmoRotate,
        IconKind::GizmoScale,
        IconKind::Randomize,
        IconKind::LevelUpright,
        IconKind::Stamp,
        IconKind::Duplicate,
        IconKind::Magnet,
        IconKind::ChevronLeft,
        IconKind::ChevronRight,
        IconKind::TriangleRight,
        IconKind::TriangleDown,
        IconKind::EmptyNode,
        IconKind::GroupNode,
        IconKind::ExpandAll,
        IconKind::CollapseAll,
    ];
}

/// Paint a crisp vector icon centered inside `rect`.
pub fn paint_icon(painter: &Painter, rect: Rect, kind: IconKind, color: Color32) {
    let c = rect.center().round_to_pixels(painter.pixels_per_point());
    let s = rect.width().min(rect.height());
    let r = s * 0.42;
    let stroke = Stroke::new((s * 0.11).clamp(1.2, 2.2), color);
    let thin = Stroke::new((s * 0.09).clamp(1.0, 1.8), color);

    match kind {
        IconKind::Play => {
            let pts = vec![
                pos2(c.x - r * 0.65, c.y - r * 0.85),
                pos2(c.x + r * 0.90, c.y),
                pos2(c.x - r * 0.65, c.y + r * 0.85),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        IconKind::Pause => {
            let bw = r * 0.45;
            let bh = r * 1.5;
            painter.rect_filled(
                Rect::from_center_size(pos2(c.x - r * 0.42, c.y), vec2(bw, bh)),
                1.0,
                color,
            );
            painter.rect_filled(
                Rect::from_center_size(pos2(c.x + r * 0.42, c.y), vec2(bw, bh)),
                1.0,
                color,
            );
        }
        IconKind::Step => {
            let pts = vec![
                pos2(c.x - r * 0.80, c.y - r * 0.72),
                pos2(c.x + r * 0.35, c.y),
                pos2(c.x - r * 0.80, c.y + r * 0.72),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
            painter.rect_filled(
                Rect::from_center_size(pos2(c.x + r * 0.62, c.y), vec2(r * 0.35, r * 1.4)),
                1.0,
                color,
            );
        }
        IconKind::Stop => {
            painter.rect_filled(
                Rect::from_center_size(c, vec2(r * 1.45, r * 1.45)),
                2.0,
                color,
            );
        }
        IconKind::Save => {
            let outer = Rect::from_center_size(c, vec2(r * 1.65, r * 1.65));
            painter.rect_stroke(outer, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            let top_slot = Rect::from_min_max(
                pos2(outer.left() + r * 0.35, outer.top()),
                pos2(outer.right() - r * 0.35, outer.top() + r * 0.65),
            );
            painter.rect_filled(top_slot, 1.0, color);
            let bot_slot = Rect::from_min_max(
                pos2(outer.left() + r * 0.30, outer.bottom() - r * 0.60),
                pos2(outer.right() - r * 0.30, outer.bottom()),
            );
            painter.rect_stroke(bot_slot, CornerRadius::same(1), thin, egui::StrokeKind::Inside);
        }
        IconKind::Undo => {
            painter.line_segment([pos2(c.x - r * 0.75, c.y - r * 0.25), pos2(c.x + r * 0.55, c.y - r * 0.25)], stroke);
            painter.line_segment([pos2(c.x + r * 0.55, c.y - r * 0.25), pos2(c.x + r * 0.55, c.y + r * 0.55)], stroke);
            painter.line_segment([pos2(c.x - r * 0.75, c.y - r * 0.25), pos2(c.x - r * 0.25, c.y - r * 0.75)], stroke);
            painter.line_segment([pos2(c.x - r * 0.75, c.y - r * 0.25), pos2(c.x - r * 0.25, c.y + r * 0.25)], stroke);
        }
        IconKind::Redo => {
            painter.line_segment([pos2(c.x + r * 0.75, c.y - r * 0.25), pos2(c.x - r * 0.55, c.y - r * 0.25)], stroke);
            painter.line_segment([pos2(c.x - r * 0.55, c.y - r * 0.25), pos2(c.x - r * 0.55, c.y + r * 0.55)], stroke);
            painter.line_segment([pos2(c.x + r * 0.75, c.y - r * 0.25), pos2(c.x + r * 0.25, c.y - r * 0.75)], stroke);
            painter.line_segment([pos2(c.x + r * 0.75, c.y - r * 0.25), pos2(c.x + r * 0.25, c.y + r * 0.25)], stroke);
        }
        IconKind::Plus => {
            painter.line_segment([pos2(c.x - r * 0.75, c.y), pos2(c.x + r * 0.75, c.y)], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 0.75), pos2(c.x, c.y + r * 0.75)], stroke);
        }
        IconKind::Folder | IconKind::FolderOpen => {
            let tab = Rect::from_min_max(
                pos2(c.x - r * 0.90, c.y - r * 0.72),
                pos2(c.x - r * 0.05, c.y - r * 0.30),
            );
            let body = Rect::from_min_max(
                pos2(c.x - r * 0.90, c.y - r * 0.42),
                pos2(c.x + r * 0.92, c.y + r * 0.72),
            );
            painter.rect_filled(tab, CornerRadius::same(2), color);
            if kind == IconKind::FolderOpen {
                painter.rect_stroke(body, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
                painter.line_segment([pos2(body.left() + 2.0, c.y), pos2(body.right() - 2.0, c.y)], thin);
            } else {
                painter.rect_filled(body, CornerRadius::same(2), color);
            }
        }
        IconKind::Scene => {
            let box_r = Rect::from_center_size(c, vec2(r * 1.75, r * 1.35));
            painter.rect_stroke(box_r, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            let mtn = vec![
                pos2(box_r.left() + r * 0.2, box_r.bottom() - r * 0.2),
                pos2(c.x - r * 0.2, c.y - r * 0.15),
                pos2(c.x + r * 0.15, c.y + r * 0.25),
                pos2(c.x + r * 0.45, c.y - r * 0.05),
                pos2(box_r.right() - r * 0.2, box_r.bottom() - r * 0.2),
            ];
            painter.add(egui::Shape::line(mtn, thin));
        }
        IconKind::Prefab | IconKind::Cube | IconKind::Mesh3D => {
            // Isometric hexagon cube
            let top = pos2(c.x, c.y - r * 0.90);
            let ur = pos2(c.x + r * 0.80, c.y - r * 0.45);
            let lr = pos2(c.x + r * 0.80, c.y + r * 0.45);
            let bot = pos2(c.x, c.y + r * 0.90);
            let ll = pos2(c.x - r * 0.80, c.y + r * 0.45);
            let ul = pos2(c.x - r * 0.80, c.y - r * 0.45);
            painter.add(egui::Shape::closed_line(vec![top, ur, lr, bot, ll, ul], stroke));
            painter.line_segment([ul, c], thin);
            painter.line_segment([ur, c], thin);
            painter.line_segment([c, bot], thin);
        }
        IconKind::Script => {
            // `< >` code chevrons
            painter.line_segment([pos2(c.x - r * 0.35, c.y - r * 0.55), pos2(c.x - r * 0.82, c.y)], stroke);
            painter.line_segment([pos2(c.x - r * 0.82, c.y), pos2(c.x - r * 0.35, c.y + r * 0.55)], stroke);
            painter.line_segment([pos2(c.x + r * 0.35, c.y - r * 0.55), pos2(c.x + r * 0.82, c.y)], stroke);
            painter.line_segment([pos2(c.x + r * 0.82, c.y), pos2(c.x + r * 0.35, c.y + r * 0.55)], stroke);
            painter.line_segment([pos2(c.x + r * 0.14, c.y - r * 0.65), pos2(c.x - r * 0.14, c.y + r * 0.65)], thin);
        }
        IconKind::Audio => {
            let bars = [(-0.65, 0.35), (-0.22, 0.82), (0.22, 0.55), (0.65, 0.72)];
            for (ox, h) in bars {
                painter.line_segment(
                    [pos2(c.x + r * ox, c.y - r * h), pos2(c.x + r * ox, c.y + r * h)],
                    stroke,
                );
            }
        }
        IconKind::Vfx => {
            // 4-point spark star
            painter.line_segment([pos2(c.x, c.y - r * 0.90), pos2(c.x, c.y + r * 0.90)], stroke);
            painter.line_segment([pos2(c.x - r * 0.90, c.y), pos2(c.x + r * 0.90, c.y)], stroke);
            painter.line_segment([pos2(c.x - r * 0.50, c.y - r * 0.50), pos2(c.x + r * 0.50, c.y + r * 0.50)], thin);
            painter.line_segment([pos2(c.x + r * 0.50, c.y - r * 0.50), pos2(c.x - r * 0.50, c.y + r * 0.50)], thin);
        }
        IconKind::Sequence => {
            let film = Rect::from_center_size(c, vec2(r * 1.75, r * 1.35));
            painter.rect_stroke(film, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment([pos2(film.left(), c.y - r * 0.25), pos2(film.right(), c.y - r * 0.25)], thin);
            painter.line_segment([pos2(c.x - r * 0.3, film.top()), pos2(c.x - r * 0.1, c.y - r * 0.25)], thin);
            painter.line_segment([pos2(c.x + r * 0.25, film.top()), pos2(c.x + r * 0.45, c.y - r * 0.25)], thin);
        }
        IconKind::Input => {
            let body = Rect::from_center_size(c, vec2(r * 1.80, r * 1.15));
            painter.rect_stroke(body, CornerRadius::same(4), stroke, egui::StrokeKind::Inside);
            painter.line_segment([pos2(c.x - r * 0.55, c.y), pos2(c.x - r * 0.15, c.y)], thin);
            painter.line_segment([pos2(c.x - r * 0.35, c.y - r * 0.20), pos2(c.x - r * 0.35, c.y + r * 0.20)], thin);
            painter.circle_filled(pos2(c.x + r * 0.32, c.y - r * 0.12), r * 0.14, color);
            painter.circle_filled(pos2(c.x + r * 0.54, c.y + r * 0.12), r * 0.14, color);
        }
        IconKind::Doc => {
            // Document page with folded top-right corner & heading/body lines
            let page = Rect::from_center_size(c, vec2(r * 1.40, r * 1.72));
            let fold = r * 0.44;
            let outline = vec![
                pos2(page.left(), page.top()),
                pos2(page.right() - fold, page.top()),
                pos2(page.right(), page.top() + fold),
                pos2(page.right(), page.bottom()),
                pos2(page.left(), page.bottom()),
            ];
            painter.add(egui::Shape::closed_line(outline, stroke));
            painter.line_segment(
                [
                    pos2(page.right() - fold, page.top()),
                    pos2(page.right() - fold, page.top() + fold),
                ],
                thin,
            );
            painter.line_segment(
                [
                    pos2(page.right() - fold, page.top() + fold),
                    pos2(page.right(), page.top() + fold),
                ],
                thin,
            );
            painter.line_segment(
                [
                    pos2(page.left() + r * 0.28, c.y - r * 0.14),
                    pos2(page.right() - r * 0.28, c.y - r * 0.14),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    pos2(page.left() + r * 0.28, c.y + r * 0.22),
                    pos2(page.right() - r * 0.28, c.y + r * 0.22),
                ],
                thin,
            );
            painter.line_segment(
                [
                    pos2(page.left() + r * 0.28, c.y + r * 0.52),
                    pos2(c.x + r * 0.16, c.y + r * 0.52),
                ],
                thin,
            );
        }
        IconKind::Data | IconKind::FileGeneric => {
            let page = Rect::from_center_size(c, vec2(r * 1.35, r * 1.70));
            painter.rect_stroke(page, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment([pos2(page.left() + r * 0.28, c.y - r * 0.22), pos2(page.right() - r * 0.28, c.y - r * 0.22)], thin);
            painter.line_segment([pos2(page.left() + r * 0.28, c.y + r * 0.15), pos2(page.right() - r * 0.28, c.y + r * 0.15)], thin);
            painter.line_segment([pos2(page.left() + r * 0.28, c.y + r * 0.48), pos2(c.x + r * 0.10, c.y + r * 0.48)], thin);
        }
        IconKind::Eye | IconKind::EyeOff => {
            let pts = vec![
                pos2(c.x - r * 0.90, c.y),
                pos2(c.x - r * 0.40, c.y - r * 0.52),
                pos2(c.x + r * 0.40, c.y - r * 0.52),
                pos2(c.x + r * 0.90, c.y),
                pos2(c.x + r * 0.40, c.y + r * 0.52),
                pos2(c.x - r * 0.40, c.y + r * 0.52),
            ];
            painter.add(egui::Shape::closed_line(pts, thin));
            painter.circle_filled(c, r * 0.26, color);
            if kind == IconKind::EyeOff {
                painter.line_segment([pos2(c.x - r * 0.78, c.y + r * 0.70), pos2(c.x + r * 0.78, c.y - r * 0.70)], stroke);
            }
        }
        IconKind::Search => {
            let lc = pos2(c.x - r * 0.18, c.y - r * 0.18);
            painter.circle_stroke(lc, r * 0.56, stroke);
            painter.line_segment([pos2(lc.x + r * 0.40, lc.y + r * 0.40), pos2(c.x + r * 0.85, c.y + r * 0.85)], stroke);
        }
        IconKind::Camera => {
            let body = Rect::from_center_size(pos2(c.x - r * 0.18, c.y), vec2(r * 1.15, r * 1.0));
            painter.rect_stroke(body, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            let lens = vec![
                pos2(body.right(), c.y - r * 0.15),
                pos2(c.x + r * 0.88, c.y - r * 0.48),
                pos2(c.x + r * 0.88, c.y + r * 0.48),
                pos2(body.right(), c.y + r * 0.15),
            ];
            painter.add(egui::Shape::closed_line(lens, thin));
        }
        IconKind::Light => {
            painter.circle_filled(c, r * 0.36, color);
            for i in 0..8 {
                let a = (i as f32) * std::f32::consts::FRAC_PI_4;
                let (sa, ca) = a.sin_cos();
                painter.line_segment(
                    [pos2(c.x + ca * r * 0.56, c.y + sa * r * 0.56), pos2(c.x + ca * r * 0.90, c.y + sa * r * 0.90)],
                    thin,
                );
            }
        }
        IconKind::Terrain => {
            let pts = vec![
                pos2(c.x - r * 0.92, c.y + r * 0.65),
                pos2(c.x - r * 0.25, c.y - r * 0.65),
                pos2(c.x + r * 0.15, c.y + r * 0.08),
                pos2(c.x + r * 0.48, c.y - r * 0.32),
                pos2(c.x + r * 0.92, c.y + r * 0.65),
            ];
            painter.add(egui::Shape::line(pts, stroke));
        }
        IconKind::Volume => {
            painter.circle_stroke(pos2(c.x - r * 0.30, c.y + r * 0.15), r * 0.42, thin);
            painter.circle_stroke(pos2(c.x + r * 0.28, c.y + r * 0.15), r * 0.42, thin);
            painter.circle_stroke(pos2(c.x, c.y - r * 0.22), r * 0.48, stroke);
        }
        IconKind::Physics => {
            painter.circle_stroke(c, r * 0.72, stroke);
            painter.circle_filled(pos2(c.x + r * 0.22, c.y - r * 0.20), r * 0.18, color);
        }
        IconKind::Character => {
            painter.circle_stroke(pos2(c.x, c.y - r * 0.45), r * 0.34, stroke);
            painter.line_segment([pos2(c.x - r * 0.62, c.y + r * 0.75), pos2(c.x - r * 0.42, c.y + r * 0.05)], stroke);
            painter.line_segment([pos2(c.x + r * 0.62, c.y + r * 0.75), pos2(c.x + r * 0.42, c.y + r * 0.05)], stroke);
            painter.line_segment([pos2(c.x - r * 0.42, c.y + r * 0.05), pos2(c.x + r * 0.42, c.y + r * 0.05)], stroke);
        }
        IconKind::Spline => {
            let pts = vec![
                pos2(c.x - r * 0.80, c.y + r * 0.55),
                pos2(c.x - r * 0.25, c.y - r * 0.55),
                pos2(c.x + r * 0.25, c.y + r * 0.45),
                pos2(c.x + r * 0.80, c.y - r * 0.55),
            ];
            painter.add(egui::Shape::line(pts.clone(), stroke));
            painter.circle_filled(pts[0], r * 0.18, color);
            painter.circle_filled(pts[3], r * 0.18, color);
        }
        IconKind::Settings => {
            painter.circle_stroke(c, r * 0.45, stroke);
            for i in 0..6 {
                let a = (i as f32) * std::f32::consts::FRAC_PI_3;
                let (sa, ca) = a.sin_cos();
                painter.line_segment(
                    [pos2(c.x + ca * r * 0.52, c.y + sa * r * 0.52), pos2(c.x + ca * r * 0.86, c.y + sa * r * 0.86)],
                    stroke,
                );
            }
        }
        IconKind::Grid => {
            let g = r * 0.62;
            for oy in [-0.46, 0.46] {
                for ox in [-0.46, 0.46] {
                    painter.rect_filled(
                        Rect::from_center_size(pos2(c.x + r * ox, c.y + r * oy), vec2(g, g)),
                        1.0,
                        color,
                    );
                }
            }
        }
        IconKind::List => {
            for oy in [-0.52, 0.0, 0.52] {
                painter.line_segment([pos2(c.x - r * 0.80, c.y + r * oy), pos2(c.x + r * 0.80, c.y + r * oy)], stroke);
            }
        }
        IconKind::Trash => {
            painter.line_segment([pos2(c.x - r * 0.72, c.y - r * 0.52), pos2(c.x + r * 0.72, c.y - r * 0.52)], stroke);
            let bin = Rect::from_min_max(pos2(c.x - r * 0.52, c.y - r * 0.48), pos2(c.x + r * 0.52, c.y + r * 0.76));
            painter.rect_stroke(bin, CornerRadius::same(1), thin, egui::StrokeKind::Inside);
        }
        IconKind::Pin => {
            painter.circle_filled(pos2(c.x, c.y - r * 0.30), r * 0.42, color);
            painter.line_segment([pos2(c.x, c.y + r * 0.08), pos2(c.x, c.y + r * 0.85)], stroke);
        }
        IconKind::Build => {
            let bx = Rect::from_center_size(c, vec2(r * 1.55, r * 1.35));
            painter.rect_stroke(bx, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment([pos2(bx.left(), c.y - r * 0.15), pos2(bx.right(), c.y - r * 0.15)], thin);
            painter.line_segment([pos2(c.x, bx.top()), pos2(c.x, c.y - r * 0.15)], thin);
        }
        IconKind::Select => {
            let pts = vec![
                pos2(c.x - r * 0.52, c.y - r * 0.82),
                pos2(c.x + r * 0.65, c.y + r * 0.10),
                pos2(c.x + r * 0.05, c.y + r * 0.18),
                pos2(c.x - r * 0.30, c.y + r * 0.75),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        IconKind::Paint => {
            painter.line_segment([pos2(c.x - r * 0.72, c.y + r * 0.72), pos2(c.x + r * 0.55, c.y - r * 0.55)], stroke);
            painter.circle_filled(pos2(c.x - r * 0.55, c.y + r * 0.55), r * 0.32, color);
        }
        IconKind::Chem => {
            let pts = vec![
                pos2(c.x - r * 0.25, c.y - r * 0.80),
                pos2(c.x + r * 0.25, c.y - r * 0.80),
                pos2(c.x + r * 0.78, c.y + r * 0.75),
                pos2(c.x - r * 0.78, c.y + r * 0.75),
            ];
            painter.add(egui::Shape::closed_line(pts, stroke));
        }
        IconKind::Destruct => {
            let pts = vec![
                pos2(c.x - r * 0.85, c.y - r * 0.25),
                pos2(c.x - r * 0.22, c.y - r * 0.75),
                pos2(c.x + r * 0.25, c.y - r * 0.15),
                pos2(c.x + r * 0.82, c.y - r * 0.55),
                pos2(c.x + r * 0.45, c.y + r * 0.72),
                pos2(c.x - r * 0.45, c.y + r * 0.65),
            ];
            painter.add(egui::Shape::closed_line(pts, stroke));
        }
        IconKind::Reset => {
            painter.circle_stroke(c, r * 0.58, thin);
            painter.circle_filled(pos2(c.x + r * 0.45, c.y - r * 0.35), r * 0.20, color);
        }
        IconKind::Star | IconKind::StarFilled => {
            let mut pts = Vec::with_capacity(10);
            for i in 0..10 {
                let rad = if i % 2 == 0 { r * 0.88 } else { r * 0.38 };
                let a = (i as f32) * std::f32::consts::PI / 5.0 - std::f32::consts::FRAC_PI_2;
                let (sa, ca) = a.sin_cos();
                pts.push(pos2(c.x + ca * rad, c.y + sa * rad));
            }
            if kind == IconKind::StarFilled {
                painter.add(egui::Shape::closed_line(pts.clone(), stroke));
                painter.circle_filled(c, r * 0.36, color);
            } else {
                painter.add(egui::Shape::closed_line(pts, thin));
            }
        }
        IconKind::Log => {
            let bx = Rect::from_center_size(c, vec2(r * 1.75, r * 1.40));
            painter.rect_stroke(bx, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment([pos2(bx.left() + r * 0.28, c.y - r * 0.25), pos2(bx.left() + r * 0.62, c.y)], thin);
            painter.line_segment([pos2(bx.left() + r * 0.62, c.y), pos2(bx.left() + r * 0.28, c.y + r * 0.25)], thin);
            painter.line_segment([pos2(c.x, c.y + r * 0.25), pos2(bx.right() - r * 0.28, c.y + r * 0.25)], thin);
        }
        IconKind::Profiler => {
            painter.line_segment([pos2(c.x - r * 0.85, c.y + r * 0.65), pos2(c.x + r * 0.85, c.y + r * 0.65)], thin);
            let pts = vec![
                pos2(c.x - r * 0.78, c.y + r * 0.35),
                pos2(c.x - r * 0.32, c.y - r * 0.40),
                pos2(c.x + r * 0.12, c.y + r * 0.15),
                pos2(c.x + r * 0.55, c.y - r * 0.62),
                pos2(c.x + r * 0.82, c.y - r * 0.10),
            ];
            painter.add(egui::Shape::line(pts, stroke));
        }
        IconKind::Import => {
            painter.line_segment([pos2(c.x, c.y - r * 0.80), pos2(c.x, c.y + r * 0.35)], stroke);
            painter.line_segment([pos2(c.x - r * 0.45, c.y - r * 0.05), pos2(c.x, c.y + r * 0.40)], stroke);
            painter.line_segment([pos2(c.x + r * 0.45, c.y - r * 0.05), pos2(c.x, c.y + r * 0.40)], stroke);
            painter.line_segment([pos2(c.x - r * 0.75, c.y + r * 0.72), pos2(c.x + r * 0.75, c.y + r * 0.72)], stroke);
        }
        IconKind::Image => {
            let bx = Rect::from_center_size(c, vec2(r * 1.75, r * 1.45));
            painter.rect_stroke(bx, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.circle_filled(pos2(bx.left() + r * 0.45, bx.top() + r * 0.42), r * 0.18, color);
            let mtn = vec![
                pos2(bx.left() + r * 0.18, bx.bottom() - r * 0.20),
                pos2(bx.left() + r * 0.65, bx.center().y - r * 0.05),
                pos2(bx.center().x + r * 0.05, bx.bottom() - r * 0.35),
                pos2(bx.right() - r * 0.45, bx.center().y - r * 0.22),
                pos2(bx.right() - r * 0.18, bx.bottom() - r * 0.20),
            ];
            painter.add(egui::Shape::line(mtn, thin));
        }
        IconKind::Preview => {
            let bx = Rect::from_center_size(c, vec2(r * 1.78, r * 1.42));
            painter.rect_stroke(bx, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [pos2(bx.center().x + r * 0.12, bx.top()), pos2(bx.center().x + r * 0.12, bx.bottom())],
                thin,
            );
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(bx.center().x + r * 0.18, bx.top() + r * 0.16),
                    pos2(bx.right() - r * 0.16, bx.bottom() - r * 0.16),
                ),
                CornerRadius::same(1),
                color.gamma_multiply(0.45),
            );
        }
        IconKind::RaySnap => {
            // Precision crosshair target with central dot (raycast snap placement)
            painter.circle_stroke(c, r * 0.62, stroke);
            painter.circle_filled(c, r * 0.18, color);
            painter.line_segment([pos2(c.x, c.y - r * 0.98), pos2(c.x, c.y - r * 0.44)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.44), pos2(c.x, c.y + r * 0.98)], stroke);
            painter.line_segment([pos2(c.x - r * 0.98, c.y), pos2(c.x - r * 0.44, c.y)], stroke);
            painter.line_segment([pos2(c.x + r * 0.44, c.y), pos2(c.x + r * 0.98, c.y)], stroke);
        }
        IconKind::SnapGround => {
            // Downward arrow snapping flush onto horizontal floor line
            painter.line_segment([pos2(c.x, c.y - r * 0.85), pos2(c.x, c.y + r * 0.36)], stroke);
            painter.line_segment([pos2(c.x - r * 0.44, c.y - r * 0.08), pos2(c.x, c.y + r * 0.38)], stroke);
            painter.line_segment([pos2(c.x + r * 0.44, c.y - r * 0.08), pos2(c.x, c.y + r * 0.38)], stroke);
            painter.line_segment([pos2(c.x - r * 0.85, c.y + r * 0.72), pos2(c.x + r * 0.85, c.y + r * 0.72)], stroke);
        }
        IconKind::NormalAlign => {
            // Sloped surface line with perpendicular normal vector arrow
            let p0 = pos2(c.x - r * 0.85, c.y + r * 0.72);
            let p1 = pos2(c.x + r * 0.85, c.y + r * 0.18);
            painter.line_segment([p0, p1], stroke);
            let mid = pos2(c.x, c.y + r * 0.45);
            let tip = pos2(c.x - r * 0.32, c.y - r * 0.78);
            painter.line_segment([mid, tip], stroke);
            painter.line_segment([tip, pos2(tip.x - r * 0.25, tip.y + r * 0.38)], stroke);
            painter.line_segment([tip, pos2(tip.x + r * 0.38, tip.y + r * 0.22)], stroke);
        }
        IconKind::GizmoMove => {
            // Classic 4-way Move arrows
            let tip = r * 0.92;
            let head = r * 0.30;
            painter.line_segment([pos2(c.x - tip, c.y), pos2(c.x + tip, c.y)], stroke);
            painter.line_segment([pos2(c.x, c.y - tip), pos2(c.x, c.y + tip)], stroke);
            painter.line_segment([pos2(c.x, c.y - tip), pos2(c.x - head, c.y - tip + head)], stroke);
            painter.line_segment([pos2(c.x, c.y - tip), pos2(c.x + head, c.y - tip + head)], stroke);
            painter.line_segment([pos2(c.x, c.y + tip), pos2(c.x - head, c.y + tip - head)], stroke);
            painter.line_segment([pos2(c.x, c.y + tip), pos2(c.x + head, c.y + tip - head)], stroke);
            painter.line_segment([pos2(c.x - tip, c.y), pos2(c.x - tip + head, c.y - head)], stroke);
            painter.line_segment([pos2(c.x - tip, c.y), pos2(c.x - tip + head, c.y + head)], stroke);
            painter.line_segment([pos2(c.x + tip, c.y), pos2(c.x + tip - head, c.y - head)], stroke);
            painter.line_segment([pos2(c.x + tip, c.y), pos2(c.x + tip - head, c.y + head)], stroke);
        }
        IconKind::GizmoRotate => {
            // Dual-arc 3D Rotate gizmo icon
            let segs = 12;
            let mut top_arc = Vec::with_capacity(segs + 1);
            let mut bot_arc = Vec::with_capacity(segs + 1);
            let rad = r * 0.78;
            for i in 0..=segs {
                let a1 = 0.25 + (std::f32::consts::PI - 0.55) * (i as f32 / segs as f32);
                top_arc.push(pos2(c.x + a1.cos() * rad, c.y - a1.sin() * rad));
                let a2 = std::f32::consts::PI + 0.25 + (std::f32::consts::PI - 0.55) * (i as f32 / segs as f32);
                bot_arc.push(pos2(c.x + a2.cos() * rad, c.y - a2.sin() * rad));
            }
            painter.add(egui::Shape::line(top_arc, stroke));
            painter.add(egui::Shape::line(bot_arc, stroke));
            let t_end = pos2(c.x + (std::f32::consts::PI - 0.30).cos() * rad, c.y - (std::f32::consts::PI - 0.30).sin() * rad);
            painter.line_segment([t_end, pos2(t_end.x - r * 0.05, t_end.y - r * 0.38)], stroke);
            painter.line_segment([t_end, pos2(t_end.x + r * 0.36, t_end.y - r * 0.06)], stroke);
            let b_end = pos2(c.x + (-0.30f32).cos() * rad, c.y - (-0.30f32).sin() * rad);
            painter.line_segment([b_end, pos2(b_end.x + r * 0.05, b_end.y + r * 0.38)], stroke);
            painter.line_segment([b_end, pos2(b_end.x - r * 0.36, b_end.y + r * 0.06)], stroke);
            painter.circle_filled(c, r * 0.16, color);
        }
        IconKind::GizmoScale => {
            // Scale gizmo icon (box + diagonal arrow to corner handle cube)
            let base = Rect::from_min_max(
                pos2(c.x - r * 0.84, c.y - r * 0.10),
                pos2(c.x + r * 0.08, c.y + r * 0.82),
            );
            painter.rect_stroke(base, CornerRadius::same(1), stroke, egui::StrokeKind::Inside);
            let tip = pos2(c.x + r * 0.72, c.y - r * 0.72);
            painter.line_segment([pos2(c.x - r * 0.10, c.y + r * 0.10), tip], stroke);
            let handle = Rect::from_center_size(tip, vec2(r * 0.48, r * 0.48));
            painter.rect_filled(handle, CornerRadius::same(1), color);
            painter.line_segment([pos2(c.x - r * 0.84, c.y - r * 0.74), pos2(c.x - r * 0.84, c.y - r * 0.24)], thin);
            painter.line_segment([pos2(c.x + r * 0.24, c.y + r * 0.82), pos2(c.x + r * 0.74, c.y + r * 0.82)], thin);
        }
        IconKind::Randomize => {
            // Die cube with 3 dots
            let bx = Rect::from_center_size(c, vec2(r * 1.62, r * 1.62));
            painter.rect_stroke(bx, CornerRadius::same(3), stroke, egui::StrokeKind::Inside);
            let dot = r * 0.16;
            painter.circle_filled(pos2(c.x - r * 0.36, c.y - r * 0.36), dot, color);
            painter.circle_filled(c, dot, color);
            painter.circle_filled(pos2(c.x + r * 0.36, c.y + r * 0.36), dot, color);
        }
        IconKind::LevelUpright => {
            // Horizontal spirit level + vertical upright arrow
            painter.line_segment([pos2(c.x - r * 0.85, c.y + r * 0.58), pos2(c.x + r * 0.85, c.y + r * 0.58)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.54), pos2(c.x, c.y - r * 0.78)], stroke);
            painter.line_segment([pos2(c.x - r * 0.38, c.y - r * 0.36), pos2(c.x, c.y - r * 0.80)], stroke);
            painter.line_segment([pos2(c.x + r * 0.38, c.y - r * 0.36), pos2(c.x, c.y - r * 0.80)], stroke);
        }
        IconKind::Stamp => {
            // Level stamp / brush head with base plate
            let knob = Rect::from_center_size(pos2(c.x, c.y - r * 0.45), vec2(r * 0.62, r * 0.62));
            painter.rect_stroke(knob, CornerRadius::same(3), stroke, egui::StrokeKind::Inside);
            painter.line_segment([pos2(c.x, c.y - r * 0.12), pos2(c.x, c.y + r * 0.30)], stroke);
            let base = Rect::from_min_max(
                pos2(c.x - r * 0.76, c.y + r * 0.28),
                pos2(c.x + r * 0.76, c.y + r * 0.68),
            );
            painter.rect_filled(base, CornerRadius::same(2), color);
            painter.line_segment([pos2(c.x - r * 0.88, c.y + r * 0.88), pos2(c.x + r * 0.88, c.y + r * 0.88)], thin);
        }
        IconKind::Duplicate => {
            // Overlapping rectangles
            let back = Rect::from_min_max(
                pos2(c.x - r * 0.78, c.y - r * 0.78),
                pos2(c.x + r * 0.26, c.y + r * 0.26),
            );
            let front = Rect::from_min_max(
                pos2(c.x - r * 0.26, c.y - r * 0.26),
                pos2(c.x + r * 0.78, c.y + r * 0.78),
            );
            painter.rect_stroke(back, CornerRadius::same(2), thin, egui::StrokeKind::Inside);
            painter.rect_stroke(front, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
        }
        IconKind::Magnet => {
            // U-shaped magnet
            let segs = 8;
            let mut pts = Vec::with_capacity(segs + 3);
            pts.push(pos2(c.x - r * 0.60, c.y - r * 0.76));
            pts.push(pos2(c.x - r * 0.60, c.y + r * 0.10));
            for i in 0..=segs {
                let a = std::f32::consts::PI + std::f32::consts::PI * (i as f32 / segs as f32);
                pts.push(pos2(c.x + a.cos() * r * 0.60, c.y + r * 0.10 - a.sin() * r * 0.60));
            }
            pts.push(pos2(c.x + r * 0.60, c.y - r * 0.76));
            painter.add(egui::Shape::line(pts, stroke));
            painter.line_segment([pos2(c.x - r * 0.76, c.y - r * 0.44), pos2(c.x - r * 0.44, c.y - r * 0.44)], thin);
            painter.line_segment([pos2(c.x + r * 0.44, c.y - r * 0.44), pos2(c.x + r * 0.76, c.y - r * 0.44)], thin);
        }
        IconKind::ChevronLeft => {
            painter.line_segment([pos2(c.x + r * 0.35, c.y - r * 0.65), pos2(c.x - r * 0.35, c.y)], stroke);
            painter.line_segment([pos2(c.x - r * 0.35, c.y), pos2(c.x + r * 0.35, c.y + r * 0.65)], stroke);
        }
        IconKind::ChevronRight => {
            painter.line_segment([pos2(c.x - r * 0.35, c.y - r * 0.65), pos2(c.x + r * 0.35, c.y)], stroke);
            painter.line_segment([pos2(c.x + r * 0.35, c.y), pos2(c.x - r * 0.35, c.y + r * 0.65)], stroke);
        }
        IconKind::TriangleRight => {
            let pts = vec![
                pos2(c.x - r * 0.36, c.y - r * 0.62),
                pos2(c.x + r * 0.56, c.y),
                pos2(c.x - r * 0.36, c.y + r * 0.62),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        IconKind::TriangleDown => {
            let pts = vec![
                pos2(c.x - r * 0.62, c.y - r * 0.34),
                pos2(c.x + r * 0.62, c.y - r * 0.34),
                pos2(c.x, c.y + r * 0.58),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        IconKind::EmptyNode => {
            // Crisp 3D Transform / Empty node pivot icon (3-axis tripod + center ring)
            painter.line_segment([pos2(c.x, c.y - r * 0.28), pos2(c.x, c.y - r * 0.90)], stroke);
            painter.line_segment([pos2(c.x + r * 0.24, c.y + r * 0.14), pos2(c.x + r * 0.80, c.y + r * 0.52)], stroke);
            painter.line_segment([pos2(c.x - r * 0.24, c.y + r * 0.14), pos2(c.x - r * 0.80, c.y + r * 0.52)], stroke);
            painter.circle_stroke(c, r * 0.30, thin);
        }
        IconKind::GroupNode => {
            // Hierarchy container / parent group icon (nested wireframe box)
            let outer = Rect::from_center_size(c, vec2(r * 1.62, r * 1.48));
            painter.rect_stroke(outer, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            let inner = Rect::from_min_max(
                pos2(outer.left() + r * 0.34, outer.top() + r * 0.38),
                pos2(outer.right() - r * 0.34, outer.bottom() - r * 0.34),
            );
            painter.rect_filled(inner, CornerRadius::same(1), color.gamma_multiply(0.32));
            painter.line_segment(
                [pos2(outer.left() + r * 0.28, outer.top() + r * 0.36), pos2(outer.right() - r * 0.28, outer.top() + r * 0.36)],
                thin,
            );
        }
        IconKind::ExpandAll => {
            // Stacked outward chevrons (expand tree)
            painter.line_segment([pos2(c.x - r * 0.58, c.y - r * 0.12), pos2(c.x, c.y - r * 0.68)], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 0.68), pos2(c.x + r * 0.58, c.y - r * 0.12)], stroke);
            painter.line_segment([pos2(c.x - r * 0.58, c.y + r * 0.12), pos2(c.x, c.y + r * 0.68)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.68), pos2(c.x + r * 0.58, c.y + r * 0.12)], stroke);
        }
        IconKind::CollapseAll => {
            // Inward chevrons (collapse tree)
            painter.line_segment([pos2(c.x - r * 0.58, c.y - r * 0.72), pos2(c.x, c.y - r * 0.16)], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 0.16), pos2(c.x + r * 0.58, c.y - r * 0.72)], stroke);
            painter.line_segment([pos2(c.x - r * 0.58, c.y + r * 0.72), pos2(c.x, c.y + r * 0.16)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.16), pos2(c.x + r * 0.58, c.y + r * 0.72)], stroke);
        }
    }
}

/// Draw a compact vector icon inline (non-interactive).
pub fn draw_inline_icon(ui: &mut Ui, size: f32, kind: IconKind, color: Color32) -> Rect {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    paint_icon(ui.painter(), rect, kind, color);
    rect
}

/// Draw an icon + text button with crisp vector graphics (zero emoji tofu boxes).
pub fn icon_label_button(
    ui: &mut Ui,
    kind: IconKind,
    icon_color: Color32,
    label: &str,
    selected: bool,
) -> Response {
    let font_id = egui::TextStyle::Button.resolve(ui.style());
    let galley = ui.painter().layout_no_wrap(
        label.to_string(),
        font_id,
        if selected {
            Color32::WHITE
        } else {
            ui.visuals().text_color()
        },
    );
    let icon_sz = 13.0;
    let pad = vec2(7.0, 3.0);
    let gap = if label.is_empty() { 0.0 } else { 5.0 };
    let desired = vec2(
        pad.x * 2.0 + icon_sz + gap + galley.size().x,
        (galley.size().y.max(icon_sz) + pad.y * 2.0).max(22.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let vis = ui.style().interact_selectable(&resp, selected);
        let fill = if selected {
            crate::theme::ACCENT_BLUE_DIM
        } else if resp.hovered() {
            crate::theme::BG_HOVER
        } else {
            crate::theme::BG_CARD
        };
        let stroke = if selected {
            Stroke::new(1.0, crate::theme::ACCENT_BLUE)
        } else {
            vis.bg_stroke
        };
        ui.painter().rect(rect, CornerRadius::same(3), fill, stroke, egui::StrokeKind::Inside);

        let icon_rect = Rect::from_center_size(
            pos2(rect.left() + pad.x + icon_sz * 0.5, rect.center().y),
            Vec2::splat(icon_sz),
        );
        paint_icon(ui.painter(), icon_rect, kind, icon_color);
        if !label.is_empty() {
            let text_pos = pos2(
                icon_rect.right() + gap,
                rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(text_pos, galley, Color32::WHITE);
        }
    }
    resp
}

/// Draw a small square icon-only button (e.g. eye toggle, reset, pin).
pub fn small_icon_button(ui: &mut Ui, kind: IconKind, color: Color32, size: f32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    if ui.is_rect_visible(rect) {
        if resp.hovered() {
            ui.painter().rect_filled(rect, CornerRadius::same(3), crate::theme::BG_HOVER);
        }
        paint_icon(ui.painter(), rect.shrink(2.5), kind, color);
    }
    resp
}

/// Map a ComponentInspector `type_id` to its crisp UE5 vector icon & category accent color.
pub fn component_icon_and_color(type_id: &str) -> (IconKind, Color32) {
    use crate::theme::*;
    match type_id {
        "transform" => (IconKind::Select, ACCENT_BLUE),
        "sdf" | "procedural_sdf" | "splat_asset" | "splat_asset_ref" | "csg_group"
        | "sprite_extrude" | "splat_paint_layer" | "material" | "pixel_material" => {
            (IconKind::Cube, CAT_MESH)
        }
        "directional_light" | "point_light" | "spot_light" | "rect_light" | "sky_light" => {
            (IconKind::Light, CAT_LIGHT)
        }
        "camera" | "virtual_camera" | "camera_brain" => (IconKind::Camera, CAT_SCENE),
        "sequencer" | "anim_player" | "skeleton" | "bone_socket" | "proc_anim"
        | "procedural_anim" => (IconKind::Sequence, CAT_SEQUENCE),
        "mpm_body" | "cloth" | "cloth_sheet" | "force_field" | "particle_volume"
        | "destructible_voxel" | "collider_layer" => (IconKind::Physics, CAT_PHYSICS),
        "terrain" | "pcg_world" | "environment_field" => (IconKind::Terrain, CAT_TERRAIN),
        "volume" => (IconKind::Volume, CAT_TERRAIN),
        "vfx_emitter" | "ribbon_trail" | "surface_material" => (IconKind::Vfx, CAT_VFX),
        "spline" | "spline_sweep" | "spline_follower" => (IconKind::Spline, CAT_VFX),
        "audio_source" | "audio_listener" | "audio_room" | "audio_bank" => {
            (IconKind::Audio, CAT_AUDIO)
        }
        "script" | "ability_system" | "custom_data" | "prefab_ref" => {
            (IconKind::Script, CAT_SCRIPT)
        }
        "character_controller" | "trigger_volume" | "nav_grid" | "nav_agent" => {
            (IconKind::Character, CAT_GAMEPLAY)
        }
        "ui_canvas" | "player_input" => (IconKind::Input, CAT_INPUT),
        _ => (IconKind::Data, CAT_DATA),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_vector_icons_paint_cleanly_without_panicking() {
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                for &kind in IconKind::ALL {
                    let rect = draw_inline_icon(ui, 16.0, kind, Color32::WHITE);
                    assert!(rect.width() >= 16.0 && rect.height() >= 16.0);
                }
            });
        });
        assert_eq!(IconKind::ALL.len(), 69);
    }

    #[test]
    fn component_icon_mapping_excludes_removed_element_entries() {
        assert_eq!(component_icon_and_color("elemental").0, IconKind::Data);
        assert_eq!(component_icon_and_color("element_brush").0, IconKind::Data);
        assert_eq!(component_icon_and_color("transform").0, IconKind::Select);
    }
}
