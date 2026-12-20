//! Pure-Rust Headless Pixel-Art Retained UI (`engine-ui`, L0 crate — zero wgpu/egui/mlua deps).
//! Renders identically in `splax-player`, `splax-studio` Play Viewport, and headless `splax render shot`!

pub mod font;
pub mod layout;

pub use font::{
    CachedGlyph, DEFAULT_FONT_LICENSE, DEFAULT_FONT_NAME, GLYPH_H, GLYPH_W, UiFontStyle,
    UiGlyphAtlas, default_font_bytes, default_ui_atlas, glyph_5x7, is_valid_cjk_font_bytes,
    measure_text_px, measure_text_px_legacy_5x7,
};
pub use layout::{
    ComputedUiNode, UiClickEvent, UiQuadVertex, UiRect, build_ui_quad_batch,
    build_ui_quad_batch_with_atlas, compute_ui_layout, hit_test_ui,
};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Anchor preset relative to parent rect (or viewport for root children).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum UiAnchor {
    #[default]
    TopLeft,
    TopCenter,
    TopRight,
    CenterLeft,
    Center,
    CenterRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
    Stretch,
}

/// Supported pixel-art retained UI widget primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum UiNodeKind {
    #[default]
    Panel,
    Label,
    Button,
    ProgressBar,
    Image,
    /// Projects a 3D world position (optionally attached to `world_entity`) to 2D screen coordinates.
    WorldAnchor,
}

/// Serializable retained UI tree node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UiNode {
    pub id: String,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub kind: UiNodeKind,
    #[serde(default)]
    pub anchor: UiAnchor,
    /// Local pixel offset from resolved anchor point (`[x, y]` in logical pixels).
    #[serde(default)]
    pub pos: [f32; 2],
    /// Logical pixel size `[width, height]`.
    #[serde(default = "default_node_size")]
    pub size: [f32; 2],
    /// Optional `[left, top, right, bottom]` inner padding in pixels.
    #[serde(default)]
    pub padding: [f32; 4],
    /// Background RGBA8 fill color (`alpha == 0` = transparent).
    #[serde(default = "default_bg_color")]
    pub bg_color: [u8; 4],
    /// Optional crisp pixel border RGBA8 color (`border_width > 0` & `alpha > 0`).
    #[serde(default = "default_border_color")]
    pub border_color: [u8; 4],
    #[serde(default = "default_border_width")]
    pub border_width: f32,
    /// Text string for `Label`, `Button`, or optional overlay label on `ProgressBar`/`Panel`.
    #[serde(default)]
    pub text: String,
    #[serde(default = "default_text_color")]
    pub text_color: [u8; 4],
    #[serde(default = "default_font_scale")]
    pub font_scale: f32,
    /// Font rasterization mode (`smooth` Smiley Sans default, `crisp_pixel`, or `legacy5x7`).
    #[serde(default)]
    pub font_style: UiFontStyle,
    /// Normalized fill `[0.0, 1.0]` for `ProgressBar`.
    #[serde(default = "default_one")]
    pub value: f32,
    /// Fill bar RGBA8 color for `ProgressBar`.
    #[serde(default = "default_fill_color")]
    pub fill_color: [u8; 4],
    /// Optional tint color for `Image` placeholder / swatch.
    #[serde(default)]
    pub image_uri: Option<String>,
    /// Optional semantic event topic emitted on button click (`ctx.bus` + `ctx.ui.was_clicked`).
    #[serde(default)]
    pub on_click_event: Option<String>,
    /// For `WorldAnchor`: optional entity ID whose world position anchors this node.
    #[serde(default)]
    pub world_entity: Option<u64>,
    /// For `WorldAnchor`: world-space offset added to `world_entity` (or absolute world position if `world_entity` is `None`).
    #[serde(default)]
    pub world_offset: [f32; 3],
    #[serde(default)]
    pub children: Vec<UiNode>,
}

fn default_true() -> bool {
    true
}
fn default_node_size() -> [f32; 2] {
    [160.0, 32.0]
}
fn default_bg_color() -> [u8; 4] {
    [18, 22, 34, 210]
}
fn default_border_color() -> [u8; 4] {
    [220, 232, 255, 255]
}
fn default_border_width() -> f32 {
    2.0
}
fn default_text_color() -> [u8; 4] {
    [245, 248, 255, 255]
}
fn default_font_scale() -> f32 {
    2.0
}
fn default_one() -> f32 {
    1.0
}
fn default_fill_color() -> [u8; 4] {
    [76, 224, 128, 255]
}

impl Default for UiNode {
    fn default() -> Self {
        Self {
            id: "node".to_string(),
            visible: true,
            kind: UiNodeKind::Panel,
            anchor: UiAnchor::TopLeft,
            pos: [0.0, 0.0],
            size: default_node_size(),
            padding: [6.0, 4.0, 6.0, 4.0],
            bg_color: default_bg_color(),
            border_color: default_border_color(),
            border_width: default_border_width(),
            text: String::new(),
            text_color: default_text_color(),
            font_scale: default_font_scale(),
            font_style: UiFontStyle::default(),
            value: 1.0,
            fill_color: default_fill_color(),
            image_uri: None,
            on_click_event: None,
            world_entity: None,
            world_offset: [0.0, 1.5, 0.0],
            children: Vec::new(),
        }
    }
}

impl UiNode {
    pub fn root_container() -> Self {
        Self {
            id: "root".to_string(),
            visible: true,
            kind: UiNodeKind::Panel,
            anchor: UiAnchor::Stretch,
            pos: [0.0, 0.0],
            size: [0.0, 0.0],
            padding: [0.0; 4],
            bg_color: [0, 0, 0, 0],
            border_color: [0, 0, 0, 0],
            border_width: 0.0,
            text: String::new(),
            text_color: default_text_color(),
            font_scale: 2.0,
            font_style: UiFontStyle::default(),
            value: 1.0,
            fill_color: default_fill_color(),
            image_uri: None,
            on_click_event: None,
            world_entity: None,
            world_offset: [0.0; 3],
            children: Vec::new(),
        }
    }

    pub fn panel(id: impl Into<String>, anchor: UiAnchor, pos: [f32; 2], size: [f32; 2]) -> Self {
        Self {
            id: id.into(),
            kind: UiNodeKind::Panel,
            anchor,
            pos,
            size,
            ..Default::default()
        }
    }

    pub fn label(
        id: impl Into<String>,
        text: impl Into<String>,
        anchor: UiAnchor,
        pos: [f32; 2],
    ) -> Self {
        let t = text.into();
        let measured = measure_text_px(&t, 2.0);
        Self {
            id: id.into(),
            kind: UiNodeKind::Label,
            anchor,
            pos,
            size: [measured[0].max(24.0) + 8.0, measured[1].max(16.0) + 6.0],
            bg_color: [0, 0, 0, 0],
            border_color: [0, 0, 0, 0],
            border_width: 0.0,
            text: t,
            ..Default::default()
        }
    }

    pub fn button(
        id: impl Into<String>,
        text: impl Into<String>,
        anchor: UiAnchor,
        pos: [f32; 2],
        size: [f32; 2],
    ) -> Self {
        Self {
            id: id.into(),
            kind: UiNodeKind::Button,
            anchor,
            pos,
            size,
            bg_color: [42, 62, 112, 235],
            border_color: [164, 210, 255, 255],
            border_width: 2.0,
            text: text.into(),
            ..Default::default()
        }
    }

    pub fn progress_bar(
        id: impl Into<String>,
        anchor: UiAnchor,
        pos: [f32; 2],
        size: [f32; 2],
        value: f32,
        fill_color: [u8; 4],
    ) -> Self {
        Self {
            id: id.into(),
            kind: UiNodeKind::ProgressBar,
            anchor,
            pos,
            size,
            bg_color: [28, 22, 32, 235],
            border_color: [220, 226, 240, 255],
            border_width: 2.0,
            value: value.clamp(0.0, 1.0),
            fill_color,
            ..Default::default()
        }
    }

    pub fn world_anchor(
        id: impl Into<String>,
        world_entity: Option<u64>,
        world_offset: [f32; 3],
        size: [f32; 2],
    ) -> Self {
        Self {
            id: id.into(),
            kind: UiNodeKind::WorldAnchor,
            anchor: UiAnchor::Center,
            pos: [0.0, 0.0],
            size,
            bg_color: [16, 20, 32, 215],
            border_color: [248, 212, 92, 255],
            border_width: 2.0,
            world_entity,
            world_offset,
            ..Default::default()
        }
    }

    pub fn find(&self, id: &str) -> Option<&UiNode> {
        if self.id == id {
            return Some(self);
        }
        for c in &self.children {
            if let Some(found) = c.find(id) {
                return Some(found);
            }
        }
        None
    }

    pub fn find_mut(&mut self, id: &str) -> Option<&mut UiNode> {
        if self.id == id {
            return Some(self);
        }
        for c in &mut self.children {
            if let Some(found) = c.find_mut(id) {
                return Some(found);
            }
        }
        None
    }

    pub fn remove_child_recursive(&mut self, id: &str) -> bool {
        if let Some(idx) = self.children.iter().position(|c| c.id == id) {
            self.children.remove(idx);
            return true;
        }
        for c in &mut self.children {
            if c.remove_child_recursive(id) {
                return true;
            }
        }
        false
    }

    pub fn node_count(&self) -> usize {
        1 + self.children.iter().map(UiNode::node_count).sum::<usize>()
    }
}

/// ECS Component representing a screen-space / world-anchored pixel-art UI Canvas.
/// Registered as `"ui_canvas"` via `UiPlugin`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UiCanvasComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Render draw order (higher draws on top).
    #[serde(default)]
    pub layer_order: i32,
    /// Optional integer pixel scale multiplier (`1` = native viewport pixels).
    #[serde(default = "default_pixel_scale")]
    pub pixel_scale: u32,
    /// Optional `DynamicTexturePool` slot name (e.g. `"crt_screen"`): when `Some`, renders this UI
    /// canvas offscreen into a reusable texture instead of compositing over the main viewport!
    #[serde(default)]
    pub render_target: Option<String>,
    /// Offscreen RTT dimensions `[width, height]` when `render_target` is `Some(_)`.
    #[serde(default = "default_ui_rtt_size")]
    pub render_target_size: [u32; 2],
    #[serde(default = "UiNode::root_container")]
    pub root: UiNode,
}

fn default_pixel_scale() -> u32 {
    1
}
fn default_ui_rtt_size() -> [u32; 2] {
    [256, 256]
}

impl Default for UiCanvasComp {
    fn default() -> Self {
        Self {
            enabled: true,
            layer_order: 0,
            pixel_scale: 1,
            render_target: None,
            render_target_size: default_ui_rtt_size(),
            root: UiNode::root_container(),
        }
    }
}

impl UiCanvasComp {
    pub fn find(&self, id: &str) -> Option<&UiNode> {
        self.root.find(id)
    }

    pub fn find_mut(&mut self, id: &str) -> Option<&mut UiNode> {
        self.root.find_mut(id)
    }

    pub fn insert_child(&mut self, parent_id: Option<&str>, node: UiNode) -> bool {
        match parent_id {
            Some(pid) if !pid.is_empty() => {
                if let Some(parent) = self.root.find_mut(pid) {
                    parent.children.push(node);
                    true
                } else {
                    false
                }
            }
            _ => {
                self.root.children.push(node);
                true
            }
        }
    }

    pub fn remove_node(&mut self, id: &str) -> bool {
        self.root.remove_child_recursive(id)
    }

    /// Flat inspection snapshot for CLI (`splax ui inspect`) and Luau (`ctx.ui.inspect()`).
    pub fn inspect_summary(&self) -> serde_json::Value {
        fn collect(node: &UiNode, out: &mut Vec<serde_json::Value>) {
            out.push(serde_json::json!({
                "id": node.id,
                "kind": node.kind,
                "visible": node.visible,
                "anchor": node.anchor,
                "pos": node.pos,
                "size": node.size,
                "text": node.text,
                "value": node.value,
                "on_click_event": node.on_click_event,
                "children_count": node.children.len(),
            }));
            for c in &node.children {
                collect(c, out);
            }
        }
        let mut nodes = Vec::new();
        collect(&self.root, &mut nodes);
        serde_json::json!({
            "enabled": self.enabled,
            "layer_order": self.layer_order,
            "pixel_scale": self.pixel_scale,
            "node_count": nodes.len(),
            "nodes": nodes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_layout_anchors_hit_test_and_quad_batch() {
        let mut canvas = UiCanvasComp::default();
        let mut hud = UiNode::panel("hud_panel", UiAnchor::TopLeft, [12.0, 12.0], [220.0, 88.0]);
        hud.children.push(UiNode::progress_bar(
            "hp_bar",
            UiAnchor::TopLeft,
            [10.0, 10.0],
            [180.0, 18.0],
            0.75,
            [72, 230, 118, 255],
        ));
        hud.children.push(UiNode::label(
            "score_lbl",
            "SCORE: 120",
            UiAnchor::TopLeft,
            [10.0, 36.0],
        ));
        let mut btn = UiNode::button(
            "play_btn",
            "ACTION",
            UiAnchor::BottomRight,
            [-16.0, -16.0],
            [110.0, 32.0],
        );
        btn.on_click_event = Some("ui.action".into());
        canvas.root.children.push(hud);
        canvas.root.children.push(btn);

        let laid_out = compute_ui_layout(&canvas, 640, 360, |_, _| None);
        assert!(laid_out.len() >= 4);

        let btn_node = laid_out.iter().find(|n| n.id == "play_btn").unwrap();
        // BottomRight anchor with offset (-16, -16) and size (110, 32) on 640x360 -> x = 640 - 110 - 16 = 514, y = 360 - 32 - 16 = 312
        assert!((btn_node.rect.x - 514.0).abs() < 1e-3);
        assert!((btn_node.rect.y - 312.0).abs() < 1e-3);

        // Hit-test inside button
        let hit = hit_test_ui(&laid_out, 550.0, 325.0);
        assert_eq!(hit.as_deref(), Some("play_btn"));
        // Hit-test empty center
        assert_eq!(hit_test_ui(&laid_out, 320.0, 200.0), None);

        // Quad batch generates valid triangles with finite NDC coords
        let (verts, indices) = build_ui_quad_batch(&laid_out, 640, 360, Some("play_btn"), None);
        assert!(!verts.is_empty());
        assert_eq!(indices.len() % 6, 0);
        assert!(verts.iter().all(|v| v.pos_ndc[0].is_finite() && v.pos_ndc[1].is_finite()));

        // Serde JSON roundtrip
        let json = serde_json::to_string(&canvas).unwrap();
        let back: UiCanvasComp = serde_json::from_str(&json).unwrap();
        assert_eq!(back, canvas);
    }

    #[test]
    fn world_anchor_hides_when_behind_camera_and_projects_when_visible() {
        let mut canvas = UiCanvasComp::default();
        let mut nameplate = UiNode::world_anchor("boss_tag", Some(7), [0.0, 2.0, 0.0], [120.0, 24.0]);
        nameplate.text = "GOLEM".into();
        canvas.root.children.push(nameplate);

        let hidden = compute_ui_layout(&canvas, 640, 360, |_, _| None);
        assert!(hidden.iter().all(|n| n.id != "boss_tag"));

        let visible = compute_ui_layout(&canvas, 640, 360, |ent, _| {
            if ent == Some(7) {
                Some([320.0, 120.0])
            } else {
                None
            }
        });
        let tag = visible.iter().find(|n| n.id == "boss_tag").unwrap();
        assert!((tag.rect.x - 260.0).abs() < 1e-3);
        assert!((tag.rect.y - 108.0).abs() < 1e-3);
    }

    #[test]
    fn smiley_sans_default_atlas_rasterizes_cjk_latin_smooth_crisp_and_legacy5x7() {
        assert!(!default_font_bytes().is_empty(), "Smiley Sans TTF must be embedded by default");
        let mut atlas = UiGlyphAtlas::new_default();
        assert!(atlas.has_truetype_font());
        let initial_gen = atlas.generation();

        // Reserved (0..2, 0..2) solid white block must be 255
        assert_eq!(atlas.pixels()[0], 255);
        assert_eq!(atlas.pixels()[1], 255);

        // Rasterize mixed Chinese + Latin string in both Smooth and CrispPixel styles
        let mut canvas = UiCanvasComp::default();
        let mut lbl_cjk = UiNode::label("cjk", "得意黑 SCORE: 25 英雄!", UiAnchor::TopLeft, [8.0, 8.0]);
        lbl_cjk.font_style = UiFontStyle::Smooth;
        let mut lbl_crisp = UiNode::label("crisp", "硬边像素 100%", UiAnchor::TopLeft, [8.0, 40.0]);
        lbl_crisp.font_style = UiFontStyle::CrispPixel;
        let mut lbl_legacy = UiNode::label("legacy", "LEGACY 5X7", UiAnchor::TopLeft, [8.0, 72.0]);
        lbl_legacy.font_style = UiFontStyle::Legacy5x7;
        canvas.root.children.push(lbl_cjk);
        canvas.root.children.push(lbl_crisp);
        canvas.root.children.push(lbl_legacy);

        let laid = compute_ui_layout(&canvas, 640, 360, |_, _| None);
        let (verts, indices) = build_ui_quad_batch_with_atlas(&laid, 640, 360, None, None, &mut atlas);
        assert!(!verts.is_empty());
        assert_eq!(indices.len() % 6, 0);
        assert!(
            atlas.generation() > initial_gen,
            "Rasterizing CJK & Latin glyphs must bump atlas generation"
        );
        // Verify Chinese glyph '得' produced actual non-zero coverage pixels inside the R8Unorm atlas
        let g_cjk = atlas.get_or_rasterize('得', 18.0, false).expect("CJK glyph '得'");
        assert!(g_cjk.size_px[0] > 4.0 && g_cjk.size_px[1] > 4.0);
        let non_white_cov = atlas.pixels()[4 * atlas.width() as usize..]
            .iter()
            .filter(|&&b| b > 0)
            .count();
        assert!(non_white_cov > 100, "Expected rasterized Smiley Sans coverage pixels, got {non_white_cov}");
    }
}
