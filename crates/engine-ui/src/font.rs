//! Unified default font (`Smiley Sans` / 得意黑, SIL OFL-1.1) with pure-Rust `ab_glyph`
//! dynamic `R8Unorm` glyph atlas + optional legacy 5×7 pixel-art ASCII bitmap fallback.
//!
//! Zero `wgpu`, zero `egui`, zero `mlua`, zero `engine-ecs` dependencies — 100% L1 headless
//! and WebAssembly (`wasm32-unknown-unknown`) portable.

use ab_glyph::{Font, FontArc, GlyphId, PxScale, ScaleFont, point};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub const DEFAULT_FONT_NAME: &str = "Smiley Sans";
pub const DEFAULT_FONT_LICENSE: &str = "SIL Open Font License 1.1";

pub const GLYPH_W: usize = 5;
pub const GLYPH_H: usize = 7;

/// Embedded official Smiley Sans (`SmileySans-Oblique.ttf`, v2.0.1, SIL OFL-1.1) bytes.
#[cfg(feature = "embedded-default-font")]
pub fn default_font_bytes() -> &'static [u8] {
    include_bytes!("../assets/SmileySans-Oblique.ttf")
}

/// Empty slice when `embedded-default-font` feature is explicitly disabled.
#[cfg(not(feature = "embedded-default-font"))]
pub fn default_font_bytes() -> &'static [u8] {
    &[]
}

/// Validate that `bytes` parses as a TrueType/OpenType face at `face_index` and contains
/// actual non-zero glyph mappings for representative CJK characters (`'中'`, `'文'`).
///
/// Pure CPU validation with zero disk I/O — safe on desktop, mobile, and WebAssembly.
pub fn is_valid_cjk_font_bytes(bytes: &[u8], face_index: u32) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let Ok(font) = ab_glyph::FontRef::try_from_slice_and_index(bytes, face_index) else {
        return false;
    };
    font.glyph_id('中') != GlyphId(0) && font.glyph_id('文') != GlyphId(0)
}

/// Text rasterization style selectable per `UiNode` (1A: Smooth default + CrispPixel / Legacy5x7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum UiFontStyle {
    /// Anti-aliased TrueType coverage via Smiley Sans `R8Unorm` glyph atlas (default, full CJK + Latin).
    #[default]
    Smooth,
    /// Binary-thresholded crisp pixel edges via Smiley Sans `R8Unorm` glyph atlas.
    CrispPixel,
    /// Legacy hardcoded 5×7 uppercase ASCII pixel bitmap font (zero TrueType atlas lookups).
    Legacy5x7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GlyphKey {
    ch: char,
    px_size: u16,
    crisp: bool,
}

/// Cached glyph placement inside `UiGlyphAtlas`.
#[derive(Clone, Copy, Debug)]
pub struct CachedGlyph {
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    /// Offset from baseline pen position `(pen_x, baseline_y)` to quad top-left in pixels.
    pub offset_px: [f32; 2],
    /// Rasterized bitmap dimensions in pixels.
    pub size_px: [f32; 2],
    /// Horizontal advance in pixels.
    pub advance_px: f32,
}

/// Pure-CPU dynamic `R8Unorm` glyph atlas (shelf-packed, auto-growing 512² -> 1024² -> 2048²).
/// Reserves top-left `(0..2, 0..2)` as solid white (`255`) so all UI panels, borders, progress
/// bars, and TrueType glyphs share a single WebGPU texture & single draw call!
pub struct UiGlyphAtlas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    cursor_x: u32,
    cursor_y: u32,
    row_h: u32,
    generation: u64,
    font: Option<FontArc>,
    glyphs: HashMap<GlyphKey, CachedGlyph>,
    ascii_glyph_ids: [GlyphId; 128],
    glyph_id_cache: HashMap<char, GlyphId>,
}

impl Default for UiGlyphAtlas {
    fn default() -> Self {
        Self::new_default()
    }
}

impl UiGlyphAtlas {
    pub const INITIAL_SIZE: u32 = 512;
    pub const MAX_SIZE: u32 = 2048;

    /// Construct an atlas backed by the embedded default `Smiley Sans` TrueType font.
    pub fn new_default() -> Self {
        let bytes = default_font_bytes();
        if bytes.is_empty() {
            Self::new_empty()
        } else {
            Self::from_font_bytes(bytes.to_vec()).unwrap_or_else(|_| Self::new_empty())
        }
    }

    /// Construct an atlas backed by custom `.ttf` / `.otf` bytes (e.g. from project `res://fonts/...`).
    pub fn from_font_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let font =
            FontArc::try_from_vec(bytes).map_err(|e| format!("Invalid TrueType/OpenType font: {e}"))?;
        let mut ascii_glyph_ids = [GlyphId(0); 128];
        for (i, slot) in ascii_glyph_ids.iter_mut().enumerate() {
            *slot = font.glyph_id(i as u8 as char);
        }
        let mut atlas = Self::new_empty();
        atlas.font = Some(font);
        atlas.ascii_glyph_ids = ascii_glyph_ids;
        Ok(atlas)
    }

    pub fn new_empty() -> Self {
        let w = Self::INITIAL_SIZE;
        let h = Self::INITIAL_SIZE;
        let mut pixels = vec![0u8; (w * h) as usize];
        Self::stamp_white_block(&mut pixels, w);
        Self {
            width: w,
            height: h,
            pixels,
            cursor_x: 4,
            cursor_y: 0,
            row_h: 4,
            generation: 1,
            font: None,
            glyphs: HashMap::new(),
            ascii_glyph_ids: [GlyphId(0); 128],
            glyph_id_cache: HashMap::new(),
        }
    }

    fn stamp_white_block(pixels: &mut [u8], stride: u32) {
        for y in 0..2u32 {
            for x in 0..2u32 {
                pixels[(y * stride + x) as usize] = 255;
            }
        }
    }

    pub fn has_truetype_font(&self) -> bool {
        self.font.is_some()
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// UV coordinate sampling the reserved solid-white `(0..2, 0..2)` pixel block.
    pub fn white_uv(&self) -> [f32; 2] {
        [1.0 / self.width as f32, 1.0 / self.height as f32]
    }

    /// Convert `UiNode::font_scale` (legacy 2.0 ≈ 14–18px) into pixel height for TrueType scaling.
    pub fn font_scale_to_px(font_scale: f32) -> f32 {
        (font_scale.max(0.5) * 9.0).clamp(8.0, 128.0)
    }

    /// Vertical metrics `(ascent_px, line_height_px)` for the given pixel height.
    pub fn line_metrics(&self, px_size: f32) -> (f32, f32) {
        let Some(ref font) = self.font else {
            return (px_size * 0.8, px_size * 1.2);
        };
        let sf = font.as_scaled(PxScale::from(px_size));
        let ascent = sf.ascent();
        let descent = sf.descent();
        let gap = sf.line_gap().max(px_size * 0.12);
        let line_h = (ascent - descent + gap).max(px_size);
        (ascent, line_h)
    }

    #[inline]
    pub(crate) fn font_ref(&self) -> Option<&FontArc> {
        self.font.as_ref()
    }

    #[inline]
    pub(crate) fn lookup_glyph_id(&self, ch: char) -> GlyphId {
        let code = ch as u32;
        if code < 128 {
            return self.ascii_glyph_ids[code as usize];
        }
        if let Some(&gid) = self.glyph_id_cache.get(&ch) {
            return gid;
        }
        self.font
            .as_ref()
            .map(|f| f.glyph_id(ch))
            .unwrap_or(GlyphId(0))
    }

    #[inline]
    pub(crate) fn glyph_id_cached(&mut self, ch: char) -> GlyphId {
        let code = ch as u32;
        if code < 128 {
            return self.ascii_glyph_ids[code as usize];
        }
        if let Some(&gid) = self.glyph_id_cache.get(&ch) {
            return gid;
        }
        let gid = self
            .font
            .as_ref()
            .map(|f| f.glyph_id(ch))
            .unwrap_or(GlyphId(0));
        self.glyph_id_cache.insert(ch, gid);
        gid
    }

    #[inline]
    pub(crate) fn get_cached(&self, ch: char, px_key: u16, crisp: bool) -> Option<CachedGlyph> {
        self.glyphs
            .get(&GlyphKey {
                ch,
                px_size: px_key,
                crisp,
            })
            .copied()
    }

    /// Measure multi-line text dimensions `[width_px, height_px]` accurately for `Smiley Sans`.
    pub fn measure_text(&self, text: &str, font_scale: f32, style: UiFontStyle) -> [f32; 2] {
        if style == UiFontStyle::Legacy5x7 || self.font.is_none() {
            return measure_text_px_legacy_5x7(text, font_scale);
        }
        if text.is_empty() {
            return [0.0, 0.0];
        }
        let Some(ref font) = self.font else {
            return measure_text_px_legacy_5x7(text, font_scale);
        };
        let px_size = Self::font_scale_to_px(font_scale);
        let sf = font.as_scaled(PxScale::from(px_size));
        let ascent = sf.ascent();
        let descent = sf.descent();
        let gap = sf.line_gap().max(px_size * 0.12);
        let line_h = (ascent - descent + gap).max(px_size);
        let mut max_w = 0.0f32;
        let mut lines = 0usize;
        for line in text.lines() {
            lines += 1;
            let mut pen_x = 0.0f32;
            let mut prev: Option<GlyphId> = None;
            for ch in line.chars() {
                let gid = self.lookup_glyph_id(ch);
                if let Some(p) = prev {
                    pen_x += sf.kern(p, gid);
                }
                pen_x += sf.h_advance(gid);
                prev = Some(gid);
            }
            if pen_x > max_w {
                max_w = pen_x;
            }
        }
        let h = if lines == 0 {
            0.0
        } else {
            (lines as f32) * line_h
        };
        [max_w.ceil(), h.ceil()]
    }

    /// Kerning offset in pixels between two consecutive characters.
    pub fn kern_px(&self, prev: char, next: char, px_size: f32) -> f32 {
        let Some(ref font) = self.font else {
            return 0.0;
        };
        let sf = font.as_scaled(PxScale::from(px_size));
        sf.kern(self.lookup_glyph_id(prev), self.lookup_glyph_id(next))
    }

    /// Fetch or lazily rasterize a glyph into the `R8Unorm` shelf atlas.
    pub fn get_or_rasterize(&mut self, ch: char, px_size: f32, crisp: bool) -> Option<CachedGlyph> {
        let px_key = px_size.round().clamp(8.0, 128.0) as u16;
        let key = GlyphKey {
            ch,
            px_size: px_key,
            crisp,
        };
        if let Some(&cached) = self.glyphs.get(&key) {
            return Some(cached);
        }
        let gid = self.glyph_id_cached(ch);
        let font = self.font.clone()?;
        let scale = PxScale::from(px_key as f32);
        let sf = font.as_scaled(scale);
        let advance_px = sf.h_advance(gid);
        let glyph = gid.with_scale_and_position(scale, point(0.0, 0.0));

        let Some(outlined) = font.outline_glyph(glyph) else {
            // Whitespace or non-drawable control character: cache advance with empty quad
            let empty = CachedGlyph {
                uv_min: [0.0, 0.0],
                uv_max: [0.0, 0.0],
                offset_px: [0.0, 0.0],
                size_px: [0.0, 0.0],
                advance_px,
            };
            self.glyphs.insert(key, empty);
            return Some(empty);
        };

        let bounds = outlined.px_bounds();
        let gw = bounds.width().ceil().max(1.0) as u32;
        let gh = bounds.height().ceil().max(1.0) as u32;

        // Allocate space with 1px padding around every glyph to prevent bilinear bleed
        let (alloc_x, alloc_y) = match self.allocate_rect(gw + 1, gh + 1) {
            Some(pos) => pos,
            None => {
                if !self.grow_atlas() {
                    return None;
                }
                self.allocate_rect(gw + 1, gh + 1)?
            }
        };

        let atlas_w = self.width;
        let pixels = &mut self.pixels;
        outlined.draw(|lx, ly, cov| {
            let cov_u8 = if crisp {
                if cov >= 0.48 { 255u8 } else { 0u8 }
            } else {
                (cov.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            let px = alloc_x + lx;
            let py = alloc_y + ly;
            if px < atlas_w && py < self.height {
                let idx = (py * atlas_w + px) as usize;
                if cov_u8 > pixels[idx] {
                    pixels[idx] = cov_u8;
                }
            }
        });

        let inv_w = 1.0 / self.width as f32;
        let inv_h = 1.0 / self.height as f32;
        let cached = CachedGlyph {
            uv_min: [alloc_x as f32 * inv_w, alloc_y as f32 * inv_h],
            uv_max: [(alloc_x + gw) as f32 * inv_w, (alloc_y + gh) as f32 * inv_h],
            offset_px: [bounds.min.x, bounds.min.y],
            size_px: [gw as f32, gh as f32],
            advance_px,
        };
        self.glyphs.insert(key, cached);
        self.generation = self.generation.saturating_add(1);
        Some(cached)
    }

    fn allocate_rect(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        if w >= self.width || h >= self.height {
            return None;
        }
        if self.cursor_x + w > self.width {
            self.cursor_x = 1;
            self.cursor_y = self.cursor_y.saturating_add(self.row_h.max(1));
            self.row_h = 0;
        }
        if self.cursor_y + h > self.height {
            return None;
        }
        let pos = (self.cursor_x, self.cursor_y);
        self.cursor_x = self.cursor_x.saturating_add(w);
        self.row_h = self.row_h.max(h);
        Some(pos)
    }

    fn grow_atlas(&mut self) -> bool {
        let new_w = (self.width * 2).min(Self::MAX_SIZE);
        let new_h = (self.height * 2).min(Self::MAX_SIZE);
        if new_w == self.width && new_h == self.height {
            return false;
        }
        let mut new_pixels = vec![0u8; (new_w * new_h) as usize];
        Self::stamp_white_block(&mut new_pixels, new_w);
        for y in 0..self.height {
            let src_start = (y * self.width) as usize;
            let dst_start = (y * new_w) as usize;
            new_pixels[dst_start..dst_start + self.width as usize]
                .copy_from_slice(&self.pixels[src_start..src_start + self.width as usize]);
        }
        let scale_u = self.width as f32 / new_w as f32;
        let scale_v = self.height as f32 / new_h as f32;
        for g in self.glyphs.values_mut() {
            g.uv_min[0] *= scale_u;
            g.uv_min[1] *= scale_v;
            g.uv_max[0] *= scale_u;
            g.uv_max[1] *= scale_v;
        }
        self.width = new_w;
        self.height = new_h;
        self.pixels = new_pixels;
        self.generation = self.generation.saturating_add(1);
        true
    }
}

/// Process-wide default `Smiley Sans` glyph atlas shared seamlessly by `engine-ui` layout & `engine-render`.
pub fn default_ui_atlas() -> &'static Mutex<UiGlyphAtlas> {
    static ATLAS: OnceLock<Mutex<UiGlyphAtlas>> = OnceLock::new();
    ATLAS.get_or_init(|| Mutex::new(UiGlyphAtlas::new_default()))
}

/// Return 7 rows of 5-bit pixel masks (bit 4 = leftmost pixel, bit 0 = rightmost pixel) for `Legacy5x7`.
pub fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        ' ' => [0x00; 7],
        _ => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
    }
}

/// Measure pixel dimensions using the legacy 5×7 ASCII pixel bitmap metrics.
pub fn measure_text_px_legacy_5x7(text: &str, scale: f32) -> [f32; 2] {
    let s = scale.max(1.0);
    let mut max_w = 0.0f32;
    let mut lines = 0usize;
    for line in text.lines() {
        lines += 1;
        let len = line.chars().count();
        let w = if len == 0 {
            0.0
        } else {
            (len as f32 * (GLYPH_W as f32 + 1.0) - 1.0) * s
        };
        if w > max_w {
            max_w = w;
        }
    }
    let h = if lines == 0 {
        0.0
    } else {
        (lines as f32 * (GLYPH_H as f32 + 2.0) - 2.0) * s
    };
    [max_w, h]
}

/// Measure pixel dimensions of a string using the unified default `Smiley Sans` font.
pub fn measure_text_px(text: &str, scale: f32) -> [f32; 2] {
    if let Ok(atlas) = default_ui_atlas().lock() {
        atlas.measure_text(text, scale, UiFontStyle::Smooth)
    } else {
        measure_text_px_legacy_5x7(text, scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_font_validator_accepts_embedded_and_rejects_invalid_bytes() {
        let embedded = default_font_bytes();
        assert!(
            is_valid_cjk_font_bytes(embedded, 0),
            "Embedded Smiley Sans TTF must pass CJK glyph validation at face 0"
        );
        // Out-of-range face index must fail cleanly without panic
        assert!(!is_valid_cjk_font_bytes(embedded, 99));
        // Empty, truncated, and random garbage inputs must fail cleanly without panic
        assert!(!is_valid_cjk_font_bytes(&[], 0));
        assert!(!is_valid_cjk_font_bytes(&embedded[..64.min(embedded.len())], 0));
        assert!(!is_valid_cjk_font_bytes(b"NOT_A_VALID_FONT_FILE_HEADER_1234567890", 0));
    }
}
