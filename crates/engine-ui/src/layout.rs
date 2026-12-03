use crate::font::{GLYPH_H, GLYPH_W, glyph_5x7};
use crate::{UiAnchor, UiCanvasComp, UiNode, UiNodeKind};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Pixel-space rectangle in top-left screen coordinates (`(0,0)` = top-left of viewport).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

/// Flattened, layout-resolved UI node ready for hit-testing and 2D quad batching.
#[derive(Clone, Debug)]
pub struct ComputedUiNode {
    pub id: String,
    pub kind: UiNodeKind,
    pub rect: UiRect,
    pub bg_color: [u8; 4],
    pub border_color: [u8; 4],
    pub border_width: f32,
    pub text: String,
    pub text_color: [u8; 4],
    pub font_scale: f32,
    pub value: f32,
    pub fill_color: [u8; 4],
    pub padding: [f32; 4],
    pub on_click_event: Option<String>,
    pub interactive: bool,
}

/// Event emitted when a user or CLI clicks an interactive UI node (`Button`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiClickEvent {
    pub canvas_entity: u64,
    pub node_id: String,
    pub event_name: Option<String>,
}

/// Compact 2D colored quad vertex for the lightweight UI Overlay RenderPass (0 storage buffers!).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct UiQuadVertex {
    pub pos_ndc: [f32; 2],
    pub color: [f32; 4],
}

fn resolve_anchor_rect(parent: UiRect, anchor: UiAnchor, pos: [f32; 2], size: [f32; 2]) -> UiRect {
    if anchor == UiAnchor::Stretch {
        return UiRect {
            x: parent.x + pos[0],
            y: parent.y + pos[1],
            w: (parent.w - pos[0] * 2.0).max(0.0),
            h: (parent.h - pos[1] * 2.0).max(0.0),
        };
    }
    let w = size[0].max(0.0);
    let h = size[1].max(0.0);
    let (ax, ay) = match anchor {
        UiAnchor::TopLeft => (parent.x, parent.y),
        UiAnchor::TopCenter => (parent.x + (parent.w - w) * 0.5, parent.y),
        UiAnchor::TopRight => (parent.x + parent.w - w, parent.y),
        UiAnchor::CenterLeft => (parent.x, parent.y + (parent.h - h) * 0.5),
        UiAnchor::Center => (
            parent.x + (parent.w - w) * 0.5,
            parent.y + (parent.h - h) * 0.5,
        ),
        UiAnchor::CenterRight => (parent.x + parent.w - w, parent.y + (parent.h - h) * 0.5),
        UiAnchor::BottomLeft => (parent.x, parent.y + parent.h - h),
        UiAnchor::BottomCenter => (parent.x + (parent.w - w) * 0.5, parent.y + parent.h - h),
        UiAnchor::BottomRight => (parent.x + parent.w - w, parent.y + parent.h - h),
        UiAnchor::Stretch => unreachable!(),
    };
    UiRect {
        x: (ax + pos[0]).round(),
        y: (ay + pos[1]).round(),
        w: w.round(),
        h: h.round(),
    }
}

/// Compute screen-space layout for every visible node in a `UiCanvasComp`.
/// `project_world(world_entity, world_offset)` returns `Some([screen_x, screen_y])` in logical pixels
/// when a `WorldAnchor` is in front of the active camera, or `None` to cull it cleanly.
pub fn compute_ui_layout<F>(
    canvas: &UiCanvasComp,
    viewport_w: u32,
    viewport_h: u32,
    mut project_world: F,
) -> Vec<ComputedUiNode>
where
    F: FnMut(Option<u64>, [f32; 3]) -> Option<[f32; 2]>,
{
    let mut out = Vec::new();
    if !canvas.enabled || viewport_w == 0 || viewport_h == 0 {
        return out;
    }
    let scale = canvas.pixel_scale.max(1) as f32;
    let vp_rect = UiRect {
        x: 0.0,
        y: 0.0,
        w: viewport_w as f32 / scale,
        h: viewport_h as f32 / scale,
    };
    layout_node_recursive(&canvas.root, vp_rect, scale, &mut project_world, &mut out);
    out
}

fn layout_node_recursive<F>(
    node: &UiNode,
    parent_rect: UiRect,
    scale: f32,
    project_world: &mut F,
    out: &mut Vec<ComputedUiNode>,
) where
    F: FnMut(Option<u64>, [f32; 3]) -> Option<[f32; 2]>,
{
    if !node.visible {
        return;
    }
    let rect = if node.kind == UiNodeKind::WorldAnchor {
        let Some([sx, sy]) = project_world(node.world_entity, node.world_offset) else {
            return;
        };
        let lx = sx / scale;
        let ly = sy / scale;
        UiRect {
            x: (lx - node.size[0] * 0.5 + node.pos[0]).round(),
            y: (ly - node.size[1] * 0.5 + node.pos[1]).round(),
            w: node.size[0].round(),
            h: node.size[1].round(),
        }
    } else {
        resolve_anchor_rect(parent_rect, node.anchor, node.pos, node.size)
    };

    let screen_rect = UiRect {
        x: rect.x * scale,
        y: rect.y * scale,
        w: rect.w * scale,
        h: rect.h * scale,
    };

    out.push(ComputedUiNode {
        id: node.id.clone(),
        kind: node.kind,
        rect: screen_rect,
        bg_color: node.bg_color,
        border_color: node.border_color,
        border_width: node.border_width * scale,
        text: node.text.clone(),
        text_color: node.text_color,
        font_scale: (node.font_scale * scale).max(1.0),
        value: node.value.clamp(0.0, 1.0),
        fill_color: node.fill_color,
        padding: [
            node.padding[0] * scale,
            node.padding[1] * scale,
            node.padding[2] * scale,
            node.padding[3] * scale,
        ],
        on_click_event: node.on_click_event.clone(),
        interactive: node.kind == UiNodeKind::Button || node.on_click_event.is_some(),
    });

    for child in &node.children {
        layout_node_recursive(child, rect, scale, project_world, out);
    }
}

/// Topmost interactive widget hit-test in viewport pixel coordinates.
pub fn hit_test_ui(nodes: &[ComputedUiNode], mouse_x: f32, mouse_y: f32) -> Option<String> {
    for node in nodes.iter().rev() {
        if node.interactive && node.rect.contains(mouse_x, mouse_y) {
            return Some(node.id.clone());
        }
    }
    None
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn rgba8_to_f32(c: [u8; 4]) -> [f32; 4] {
    [
        srgb_u8_to_linear(c[0]),
        srgb_u8_to_linear(c[1]),
        srgb_u8_to_linear(c[2]),
        c[3] as f32 / 255.0,
    ]
}

fn push_quad(
    verts: &mut Vec<UiQuadVertex>,
    indices: &mut Vec<u32>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    vw: f32,
    vh: f32,
    color: [f32; 4],
) {
    if w <= 0.0 || h <= 0.0 || color[3] <= 0.001 || vw <= 0.0 || vh <= 0.0 {
        return;
    }
    let x0 = (x / vw) * 2.0 - 1.0;
    let x1 = ((x + w) / vw) * 2.0 - 1.0;
    let y0 = 1.0 - (y / vh) * 2.0;
    let y1 = 1.0 - ((y + h) / vh) * 2.0;

    let base = verts.len() as u32;
    verts.push(UiQuadVertex {
        pos_ndc: [x0, y0],
        color,
    });
    verts.push(UiQuadVertex {
        pos_ndc: [x1, y0],
        color,
    });
    verts.push(UiQuadVertex {
        pos_ndc: [x1, y1],
        color,
    });
    verts.push(UiQuadVertex {
        pos_ndc: [x0, y1],
        color,
    });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_text_quads(
    verts: &mut Vec<UiQuadVertex>,
    indices: &mut Vec<u32>,
    text: &str,
    origin_x: f32,
    origin_y: f32,
    scale: f32,
    vw: f32,
    vh: f32,
    color: [f32; 4],
) {
    if text.is_empty() || color[3] <= 0.001 {
        return;
    }
    let px = scale.round().max(1.0);
    // Subtle crisp 1px pixel drop shadow for readability over bright splats
    let shadow = [0.05, 0.05, 0.08, (color[3] * 0.85).min(1.0)];
    for (line_idx, line) in text.lines().enumerate() {
        let base_y = origin_y + line_idx as f32 * (GLYPH_H as f32 + 2.0) * px;
        for (col_idx, ch) in line.chars().enumerate() {
            let base_x = origin_x + col_idx as f32 * (GLYPH_W as f32 + 1.0) * px;
            let rows = glyph_5x7(ch);
            for (r, &mask) in rows.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                for c in 0..GLYPH_W {
                    if (mask & (1 << (GLYPH_W - 1 - c))) != 0 {
                        let gx = base_x + c as f32 * px;
                        let gy = base_y + r as f32 * px;
                        push_quad(verts, indices, gx + px, gy + px, px, px, vw, vh, shadow);
                        push_quad(verts, indices, gx, gy, px, px, vw, vh, color);
                    }
                }
            }
        }
    }
}

/// Build NDC 2D quad vertex & index buffers for a list of laid-out UI nodes.
pub fn build_ui_quad_batch(
    nodes: &[ComputedUiNode],
    viewport_w: u32,
    viewport_h: u32,
    hovered_id: Option<&str>,
    pressed_id: Option<&str>,
) -> (Vec<UiQuadVertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let vw = viewport_w as f32;
    let vh = viewport_h as f32;
    if vw <= 0.0 || vh <= 0.0 {
        return (verts, indices);
    }

    for node in nodes {
        let r = node.rect;
        let is_hovered = hovered_id == Some(node.id.as_str());
        let is_pressed = pressed_id == Some(node.id.as_str());

        // 1. Background fill
        let mut bg = rgba8_to_f32(node.bg_color);
        if node.kind == UiNodeKind::Button {
            if is_pressed {
                bg[0] = (bg[0] * 0.72).clamp(0.0, 1.0);
                bg[1] = (bg[1] * 0.72).clamp(0.0, 1.0);
                bg[2] = (bg[2] * 0.72).clamp(0.0, 1.0);
            } else if is_hovered {
                bg[0] = (bg[0] * 1.25 + 0.06).clamp(0.0, 1.0);
                bg[1] = (bg[1] * 1.25 + 0.06).clamp(0.0, 1.0);
                bg[2] = (bg[2] * 1.25 + 0.06).clamp(0.0, 1.0);
            }
        }
        push_quad(&mut verts, &mut indices, r.x, r.y, r.w, r.h, vw, vh, bg);

        // 2. ProgressBar inner fill bar
        if node.kind == UiNodeKind::ProgressBar {
            let bw = node.border_width.max(0.0);
            let inner_x = r.x + bw + 1.0;
            let inner_y = r.y + bw + 1.0;
            let inner_w = ((r.w - (bw + 1.0) * 2.0).max(0.0)) * node.value.clamp(0.0, 1.0);
            let inner_h = (r.h - (bw + 1.0) * 2.0).max(0.0);
            push_quad(
                &mut verts,
                &mut indices,
                inner_x,
                inner_y,
                inner_w,
                inner_h,
                vw,
                vh,
                rgba8_to_f32(node.fill_color),
            );
        }

        // 3. Crisp pixel border (4 edge quads)
        if node.border_width > 0.0 && node.border_color[3] > 0 {
            let bw = node.border_width;
            let bc = rgba8_to_f32(node.border_color);
            push_quad(&mut verts, &mut indices, r.x, r.y, r.w, bw, vw, vh, bc);
            push_quad(
                &mut verts,
                &mut indices,
                r.x,
                r.y + r.h - bw,
                r.w,
                bw,
                vw,
                vh,
                bc,
            );
            push_quad(&mut verts, &mut indices, r.x, r.y, bw, r.h, vw, vh, bc);
            push_quad(
                &mut verts,
                &mut indices,
                r.x + r.w - bw,
                r.y,
                bw,
                r.h,
                vw,
                vh,
                bc,
            );
        }

        // 4. Pixel bitmap text
        if !node.text.is_empty() {
            let tc = rgba8_to_f32(node.text_color);
            let measured = crate::font::measure_text_px(&node.text, node.font_scale);
            let (tx, ty) = match node.kind {
                UiNodeKind::Button | UiNodeKind::WorldAnchor | UiNodeKind::ProgressBar => (
                    (r.x + (r.w - measured[0]) * 0.5).round(),
                    (r.y + (r.h - measured[1]) * 0.5).round(),
                ),
                _ => (
                    (r.x + node.padding[0]).round(),
                    (r.y + node.padding[1]).round(),
                ),
            };
            push_text_quads(
                &mut verts,
                &mut indices,
                &node.text,
                tx,
                ty,
                node.font_scale,
                vw,
                vh,
                tc,
            );
        }
    }

    (verts, indices)
}
