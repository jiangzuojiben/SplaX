//! Ink Studio `typography`-inspired 3D Text Extrusion SDF (`SdfShape::TextExtrude`).
//!
//! Supports two complementary paths:
//! 1. True TTF/OTF vector outline extraction via `ab_glyph` when a valid `font_path` is provided
//!    (flattens quadratic/cubic Beziers into closed contour segments with winding-number sign test).
//! 2. Zero-dependency built-in geometric vector stroke font covering ASCII `A-Z`, `0-9`, and symbols
//!    so 3D text signs/logos work 100% deterministically on Native AND WASM without external fonts!

use glam::{Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Horizontal alignment for `SdfShape::TextExtrude`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextAlign {
    Left,
    #[default]
    Center,
    Right,
}

#[derive(Clone, Debug)]
struct GlyphSegments {
    /// Flattened closed contour segments `(a, b)` in centered 2D local space.
    segments: Vec<(Vec2, Vec2)>,
    /// Optional thick-stroke capsules `(a, b, half_width)` for built-in vector fallback glyphs.
    strokes: Vec<(Vec2, Vec2, f32)>,
    /// Conservative 2D AABB `[min_x, min_y, max_x, max_y]`.
    bounds_min: Vec2,
    bounds_max: Vec2,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TextCacheKey {
    text: String,
    font_path: Option<String>,
    size_bits: u32,
    spacing_bits: u32,
    align: TextAlign,
}

fn text_cache() -> &'static Mutex<HashMap<TextCacheKey, Arc<GlyphSegments>>> {
    static CACHE: OnceLock<Mutex<HashMap<TextCacheKey, Arc<GlyphSegments>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_or_build_glyphs(
    text: &str,
    font_path: Option<&str>,
    size: f32,
    letter_spacing: f32,
    align: TextAlign,
) -> Arc<GlyphSegments> {
    let clamped_text: String = text.chars().take(64).collect();
    let sz = if size.is_finite() { size.clamp(0.05, 50.0) } else { 1.0 };
    let sp = if letter_spacing.is_finite() {
        letter_spacing.clamp(-0.5, 2.0)
    } else {
        0.0
    };
    let key = TextCacheKey {
        text: clamped_text.clone(),
        font_path: font_path.map(|s| s.to_string()),
        size_bits: sz.to_bits(),
        spacing_bits: sp.to_bits(),
        align,
    };

    if let Ok(guard) = text_cache().lock() {
        if let Some(hit) = guard.get(&key) {
            return Arc::clone(hit);
        }
    }

    let built = Arc::new(
        build_ab_glyph_outlines(&clamped_text, font_path, sz, sp, align)
            .unwrap_or_else(|| build_builtin_vector_text(&clamped_text, sz, sp, align)),
    );

    if let Ok(mut guard) = text_cache().lock() {
        if guard.len() >= 64 {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&built));
    }
    built
}

/// Attempt to build closed 2D Bezier-flattened glyph contours from a TTF/OTF font via `ab_glyph`.
fn build_ab_glyph_outlines(
    text: &str,
    font_path: Option<&str>,
    size: f32,
    letter_spacing: f32,
    align: TextAlign,
) -> Option<GlyphSegments> {
    use ab_glyph::{Font, FontVec, OutlineCurve, ScaleFont};

    let path_str = font_path?.trim();
    if path_str.is_empty() {
        return None;
    }
    let font_bytes = std::fs::read(path_str).ok()?;
    let font = FontVec::try_from_vec(font_bytes).ok()?;
    let upem = font.units_per_em().unwrap_or(1000.0).max(1.0);
    let unit_scale = size / upem;
    let scaled = font.as_scaled(upem);

    let mut raw_segs: Vec<(Vec2, Vec2)> = Vec::new();
    let mut cursor_x = 0.0f32;
    let mut prev_gid = None;
    let mut bmin = Vec2::splat(f32::INFINITY);
    let mut bmax = Vec2::splat(f32::NEG_INFINITY);

    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(prev) = prev_gid {
            cursor_x += scaled.kern(prev, gid) * unit_scale;
        }
        prev_gid = Some(gid);

        if let Some(outline) = font.outline(gid) {
            let to_local = |p: ab_glyph::Point| -> Vec2 {
                Vec2::new(cursor_x + p.x * unit_scale, p.y * unit_scale)
            };
            for curve in &outline.curves {
                match *curve {
                    OutlineCurve::Line(p0, p1) => {
                        let a = to_local(p0);
                        let b = to_local(p1);
                        if a.distance_squared(b) > 1e-10 {
                            bmin = bmin.min(a).min(b);
                            bmax = bmax.max(a).max(b);
                            raw_segs.push((a, b));
                        }
                    }
                    OutlineCurve::Quad(p0, p1, p2) => {
                        let a = to_local(p0);
                        let b = to_local(p1);
                        let c = to_local(p2);
                        const STEPS: usize = 5;
                        let mut prev = a;
                        for s in 1..=STEPS {
                            let t = s as f32 / STEPS as f32;
                            let it = 1.0 - t;
                            let pt = a * (it * it) + b * (2.0 * it * t) + c * (t * t);
                            if prev.distance_squared(pt) > 1e-10 {
                                bmin = bmin.min(prev).min(pt);
                                bmax = bmax.max(prev).max(pt);
                                raw_segs.push((prev, pt));
                            }
                            prev = pt;
                        }
                    }
                    OutlineCurve::Cubic(p0, p1, p2, p3) => {
                        let a = to_local(p0);
                        let b = to_local(p1);
                        let c = to_local(p2);
                        let d = to_local(p3);
                        const STEPS: usize = 6;
                        let mut prev = a;
                        for s in 1..=STEPS {
                            let t = s as f32 / STEPS as f32;
                            let it = 1.0 - t;
                            let pt = a * (it * it * it)
                                + b * (3.0 * it * it * t)
                                + c * (3.0 * it * t * t)
                                + d * (t * t * t);
                            if prev.distance_squared(pt) > 1e-10 {
                                bmin = bmin.min(prev).min(pt);
                                bmax = bmax.max(prev).max(pt);
                                raw_segs.push((prev, pt));
                            }
                            prev = pt;
                        }
                    }
                }
            }
        }
        cursor_x += scaled.h_advance(gid) * unit_scale + letter_spacing * size;
    }

    if raw_segs.is_empty() || !bmin.is_finite() {
        return None;
    }
    let total_w = (bmax.x - bmin.x).max(1e-4);
    let shift_x = match align {
        TextAlign::Left => -bmin.x,
        TextAlign::Center => -(bmin.x + total_w * 0.5),
        TextAlign::Right => -bmax.x,
    };
    let shift_y = -(bmin.y + bmax.y) * 0.5;
    let shift = Vec2::new(shift_x, shift_y);
    for (a, b) in &mut raw_segs {
        *a += shift;
        *b += shift;
    }
    Some(GlyphSegments {
        segments: raw_segs,
        strokes: Vec::new(),
        bounds_min: bmin + shift,
        bounds_max: bmax + shift,
    })
}

/// Built-in crisp geometric vector stroke font (works on Native & WASM with zero external font files).
fn builtin_glyph_strokes(ch: char) -> &'static [([f32; 2], [f32; 2])] {
    match ch.to_ascii_uppercase() {
        'A' => &[([0.0, 0.0], [0.5, 1.0]), ([0.5, 1.0], [1.0, 0.0]), ([0.2, 0.38], [0.8, 0.38])],
        'B' => &[
            ([0.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [0.75, 1.0]), ([0.75, 1.0], [0.95, 0.78]),
            ([0.95, 0.78], [0.75, 0.52]), ([0.0, 0.52], [0.75, 0.52]), ([0.75, 0.52], [1.0, 0.25]),
            ([1.0, 0.25], [0.75, 0.0]), ([0.75, 0.0], [0.0, 0.0]),
        ],
        'C' => &[([1.0, 0.85], [0.75, 1.0]), ([0.75, 1.0], [0.25, 1.0]), ([0.25, 1.0], [0.0, 0.75]), ([0.0, 0.75], [0.0, 0.25]), ([0.0, 0.25], [0.25, 0.0]), ([0.25, 0.0], [0.75, 0.0]), ([0.75, 0.0], [1.0, 0.15])],
        'D' => &[([0.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [0.65, 1.0]), ([0.65, 1.0], [1.0, 0.7]), ([1.0, 0.7], [1.0, 0.3]), ([1.0, 0.3], [0.65, 0.0]), ([0.65, 0.0], [0.0, 0.0])],
        'E' => &[([1.0, 1.0], [0.0, 1.0]), ([0.0, 1.0], [0.0, 0.0]), ([0.0, 0.0], [1.0, 0.0]), ([0.0, 0.5], [0.8, 0.5])],
        'F' => &[([1.0, 1.0], [0.0, 1.0]), ([0.0, 1.0], [0.0, 0.0]), ([0.0, 0.5], [0.8, 0.5])],
        'G' => &[([1.0, 0.85], [0.75, 1.0]), ([0.75, 1.0], [0.25, 1.0]), ([0.25, 1.0], [0.0, 0.75]), ([0.0, 0.75], [0.0, 0.25]), ([0.0, 0.25], [0.25, 0.0]), ([0.25, 0.0], [0.85, 0.0]), ([0.85, 0.0], [1.0, 0.25]), ([1.0, 0.25], [1.0, 0.45]), ([1.0, 0.45], [0.55, 0.45])],
        'H' => &[([0.0, 0.0], [0.0, 1.0]), ([1.0, 0.0], [1.0, 1.0]), ([0.0, 0.5], [1.0, 0.5])],
        'I' => &[([0.2, 1.0], [0.8, 1.0]), ([0.5, 1.0], [0.5, 0.0]), ([0.2, 0.0], [0.8, 0.0])],
        'J' => &[([0.2, 1.0], [1.0, 1.0]), ([0.75, 1.0], [0.75, 0.2]), ([0.75, 0.2], [0.5, 0.0]), ([0.5, 0.0], [0.15, 0.0]), ([0.15, 0.0], [0.0, 0.25])],
        'K' => &[([0.0, 0.0], [0.0, 1.0]), ([1.0, 1.0], [0.0, 0.45]), ([0.25, 0.58], [1.0, 0.0])],
        'L' => &[([0.0, 1.0], [0.0, 0.0]), ([0.0, 0.0], [1.0, 0.0])],
        'M' => &[([0.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [0.5, 0.4]), ([0.5, 0.4], [1.0, 1.0]), ([1.0, 1.0], [1.0, 0.0])],
        'N' => &[([0.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [1.0, 0.0]), ([1.0, 0.0], [1.0, 1.0])],
        'O' | '0' => &[([0.25, 1.0], [0.75, 1.0]), ([0.75, 1.0], [1.0, 0.75]), ([1.0, 0.75], [1.0, 0.25]), ([1.0, 0.25], [0.75, 0.0]), ([0.75, 0.0], [0.25, 0.0]), ([0.25, 0.0], [0.0, 0.25]), ([0.0, 0.25], [0.0, 0.75]), ([0.0, 0.75], [0.25, 1.0])],
        'P' => &[([0.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [0.75, 1.0]), ([0.75, 1.0], [1.0, 0.75]), ([1.0, 0.75], [0.75, 0.48]), ([0.75, 0.48], [0.0, 0.48])],
        'Q' => &[([0.25, 1.0], [0.75, 1.0]), ([0.75, 1.0], [1.0, 0.75]), ([1.0, 0.75], [1.0, 0.25]), ([1.0, 0.25], [0.75, 0.0]), ([0.75, 0.0], [0.25, 0.0]), ([0.25, 0.0], [0.0, 0.25]), ([0.0, 0.25], [0.0, 0.75]), ([0.0, 0.75], [0.25, 1.0]), ([0.6, 0.3], [1.0, 0.0])],
        'R' => &[([0.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [0.75, 1.0]), ([0.75, 1.0], [1.0, 0.75]), ([1.0, 0.75], [0.75, 0.5]), ([0.75, 0.5], [0.0, 0.5]), ([0.55, 0.5], [1.0, 0.0])],
        'S' => &[([1.0, 0.85], [0.75, 1.0]), ([0.75, 1.0], [0.2, 1.0]), ([0.2, 1.0], [0.0, 0.78]), ([0.0, 0.78], [0.2, 0.55]), ([0.2, 0.55], [0.8, 0.45]), ([0.8, 0.45], [1.0, 0.22]), ([1.0, 0.22], [0.78, 0.0]), ([0.78, 0.0], [0.2, 0.0]), ([0.2, 0.0], [0.0, 0.15])],
        'T' => &[([0.0, 1.0], [1.0, 1.0]), ([0.5, 1.0], [0.5, 0.0])],
        'U' => &[([0.0, 1.0], [0.0, 0.25]), ([0.0, 0.25], [0.25, 0.0]), ([0.25, 0.0], [0.75, 0.0]), ([0.75, 0.0], [1.0, 0.25]), ([1.0, 0.25], [1.0, 1.0])],
        'V' => &[([0.0, 1.0], [0.5, 0.0]), ([0.5, 0.0], [1.0, 1.0])],
        'W' => &[([0.0, 1.0], [0.22, 0.0]), ([0.22, 0.0], [0.5, 0.55]), ([0.5, 0.55], [0.78, 0.0]), ([0.78, 0.0], [1.0, 1.0])],
        'X' => &[([0.0, 1.0], [1.0, 0.0]), ([1.0, 1.0], [0.0, 0.0])],
        'Y' => &[([0.0, 1.0], [0.5, 0.5]), ([1.0, 1.0], [0.5, 0.5]), ([0.5, 0.5], [0.5, 0.0])],
        'Z' => &[([0.0, 1.0], [1.0, 1.0]), ([1.0, 1.0], [0.0, 0.0]), ([0.0, 0.0], [1.0, 0.0])],
        '1' => &[([0.25, 0.78], [0.55, 1.0]), ([0.55, 1.0], [0.55, 0.0]), ([0.2, 0.0], [0.85, 0.0])],
        '2' => &[([0.05, 0.8], [0.3, 1.0]), ([0.3, 1.0], [0.8, 1.0]), ([0.8, 1.0], [1.0, 0.75]), ([1.0, 0.75], [0.0, 0.0]), ([0.0, 0.0], [1.0, 0.0])],
        '3' => &[([0.05, 1.0], [0.85, 1.0]), ([0.85, 1.0], [1.0, 0.75]), ([1.0, 0.75], [0.55, 0.52]), ([0.55, 0.52], [1.0, 0.25]), ([1.0, 0.25], [0.8, 0.0]), ([0.8, 0.0], [0.05, 0.0])],
        '4' => &[([0.8, 0.0], [0.8, 1.0]), ([0.8, 1.0], [0.0, 0.35]), ([0.0, 0.35], [1.0, 0.35])],
        '5' => &[([1.0, 1.0], [0.05, 1.0]), ([0.05, 1.0], [0.05, 0.55]), ([0.05, 0.55], [0.8, 0.55]), ([0.8, 0.55], [1.0, 0.3]), ([1.0, 0.3], [0.75, 0.0]), ([0.75, 0.0], [0.05, 0.0])],
        '6' => &[([0.85, 1.0], [0.25, 1.0]), ([0.25, 1.0], [0.0, 0.65]), ([0.0, 0.65], [0.0, 0.2]), ([0.0, 0.2], [0.25, 0.0]), ([0.25, 0.0], [0.8, 0.0]), ([0.8, 0.0], [1.0, 0.25]), ([1.0, 0.25], [0.8, 0.5]), ([0.8, 0.5], [0.0, 0.5])],
        '7' => &[([0.0, 1.0], [1.0, 1.0]), ([1.0, 1.0], [0.35, 0.0])],
        '8' => &[([0.2, 1.0], [0.8, 1.0]), ([0.8, 1.0], [0.95, 0.75]), ([0.95, 0.75], [0.2, 0.5]), ([0.2, 0.5], [0.05, 0.75]), ([0.05, 0.75], [0.2, 1.0]), ([0.2, 0.5], [0.8, 0.5]), ([0.8, 0.5], [1.0, 0.25]), ([1.0, 0.25], [0.8, 0.0]), ([0.8, 0.0], [0.2, 0.0]), ([0.2, 0.0], [0.0, 0.25]), ([0.0, 0.25], [0.2, 0.5])],
        '9' => &[([1.0, 0.52], [0.2, 0.52]), ([0.2, 0.52], [0.0, 0.75]), ([0.0, 0.75], [0.25, 1.0]), ([0.25, 1.0], [0.8, 1.0]), ([0.8, 1.0], [1.0, 0.75]), ([1.0, 0.75], [1.0, 0.2]), ([1.0, 0.2], [0.75, 0.0]), ([0.75, 0.0], [0.15, 0.0])],
        '-' => &[([0.15, 0.5], [0.85, 0.5])],
        '+' => &[([0.15, 0.5], [0.85, 0.5]), ([0.5, 0.15], [0.5, 0.85])],
        '!' => &[([0.5, 1.0], [0.5, 0.32]), ([0.5, 0.08], [0.5, 0.05])],
        '.' => &[([0.5, 0.08], [0.5, 0.05])],
        ':' => &[([0.5, 0.72], [0.5, 0.70]), ([0.5, 0.22], [0.5, 0.20])],
        '/' => &[([0.1, 0.0], [0.9, 1.0])],
        ' ' => &[],
        _ => &[([0.15, 0.15], [0.85, 0.15]), ([0.85, 0.15], [0.85, 0.85]), ([0.85, 0.85], [0.15, 0.85]), ([0.15, 0.85], [0.15, 0.15])],
    }
}

fn build_builtin_vector_text(
    text: &str,
    size: f32,
    letter_spacing: f32,
    align: TextAlign,
) -> GlyphSegments {
    let char_w = size * 0.65;
    let char_h = size;
    let stroke_r = (size * 0.085).max(0.01);
    let advance = char_w + size * (0.20 + letter_spacing);

    let mut strokes: Vec<(Vec2, Vec2, f32)> = Vec::new();
    let mut cursor_x = 0.0f32;
    let mut bmin = Vec2::splat(f32::INFINITY);
    let mut bmax = Vec2::splat(f32::NEG_INFINITY);

    for ch in text.chars() {
        if ch == ' ' {
            cursor_x += advance * 0.75;
            continue;
        }
        for &(a0, b0) in builtin_glyph_strokes(ch) {
            let a = Vec2::new(cursor_x + a0[0] * char_w, a0[1] * char_h);
            let b = Vec2::new(cursor_x + b0[0] * char_w, b0[1] * char_h);
            bmin = bmin.min(a - Vec2::splat(stroke_r)).min(b - Vec2::splat(stroke_r));
            bmax = bmax.max(a + Vec2::splat(stroke_r)).max(b + Vec2::splat(stroke_r));
            strokes.push((a, b, stroke_r));
        }
        cursor_x += advance;
    }

    if strokes.is_empty() || !bmin.is_finite() {
        // Fallback single pill so empty text never NaNs
        let r = size * 0.25;
        return GlyphSegments {
            segments: Vec::new(),
            strokes: vec![(Vec2::new(-r, 0.0), Vec2::new(r, 0.0), r * 0.4)],
            bounds_min: Vec2::new(-r * 1.4, -r * 0.4),
            bounds_max: Vec2::new(r * 1.4, r * 0.4),
        };
    }

    let total_w = (bmax.x - bmin.x).max(1e-4);
    let shift_x = match align {
        TextAlign::Left => -bmin.x,
        TextAlign::Center => -(bmin.x + total_w * 0.5),
        TextAlign::Right => -bmax.x,
    };
    let shift_y = -(bmin.y + bmax.y) * 0.5;
    let shift = Vec2::new(shift_x, shift_y);
    for (a, b, _) in &mut strokes {
        *a += shift;
        *b += shift;
    }
    GlyphSegments {
        segments: Vec::new(),
        strokes,
        bounds_min: bmin + shift,
        bounds_max: bmax + shift,
    }
}

#[inline]
fn dist_point_seg_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let ap = p - a;
    let denom = ab.length_squared();
    let t = if denom > 1e-10 {
        (ap.dot(ab) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (ap - ab * t).length()
}

/// Evaluate exact signed 3D distance to a beveled extruded 3D text solid (`SdfShape::TextExtrude`).
#[allow(clippy::too_many_arguments)]
pub fn eval_text_extrude_sdf(
    p: Vec3,
    text: &str,
    font_path: Option<&str>,
    size: f32,
    depth: f32,
    bevel: f32,
    letter_spacing: f32,
    align: TextAlign,
) -> f32 {
    let glyphs = get_or_build_glyphs(text, font_path, size, letter_spacing, align);
    let p2 = Vec2::new(p.x, p.y);
    let hz = if depth.is_finite() {
        (depth * 0.5).clamp(0.005, 50.0)
    } else {
        0.15
    };
    let bv = if bevel.is_finite() {
        bevel.clamp(0.0, hz * 0.85)
    } else {
        0.0
    };

    // Fast 2D AABB distance lower bound early-out for distant queries!
    let q_box = (p2 - (glyphs.bounds_min + glyphs.bounds_max) * 0.5).abs()
        - (glyphs.bounds_max - glyphs.bounds_min) * 0.5;
    let box_d2 = q_box.max(Vec2::ZERO).length();
    let dz = p.z.abs() - (hz - bv).max(1e-4);
    if box_d2 > 0.25 {
        let w = Vec2::new(box_d2, dz);
        return (w.x.max(w.y).min(0.0) + w.max(Vec2::ZERO).length()) - bv;
    }

    let d2d = if !glyphs.segments.is_empty() {
        // Exact closed polygon distance + non-zero/even-odd winding parity for TTF/OTF outlines!
        let mut min_d = f32::INFINITY;
        let mut inside = false;
        for &(a, b) in &glyphs.segments {
            let d = dist_point_seg_2d(p2, a, b);
            if d < min_d {
                min_d = d;
            }
            let cond_y = (a.y > p2.y) != (b.y > p2.y);
            if cond_y {
                let x_cross = a.x + (p2.y - a.y) * (b.x - a.x) / (b.y - a.y);
                if p2.x < x_cross {
                    inside = !inside;
                }
            }
        }
        if inside { -min_d } else { min_d }
    } else {
        // Built-in geometric thick-stroke capsule union
        let mut min_d = f32::INFINITY;
        for &(a, b, r) in &glyphs.strokes {
            let d = dist_point_seg_2d(p2, a, b) - r;
            if d < min_d {
                min_d = d;
            }
        }
        min_d
    };

    // Beveled Z-extrusion (exact IQ extrusion formula)
    let d2_shrunk = d2d + bv;
    let w = Vec2::new(d2_shrunk, dz);
    (w.x.max(w.y).min(0.0) + w.max(Vec2::ZERO).length()) - bv
}

/// Conservative local-space half-extents of `SdfShape::TextExtrude` for M3 brick pruning & AABBs.
pub fn text_extrude_bounds(
    text: &str,
    font_path: Option<&str>,
    size: f32,
    depth: f32,
    bevel: f32,
    letter_spacing: f32,
    align: TextAlign,
) -> Vec3 {
    let glyphs = get_or_build_glyphs(text, font_path, size, letter_spacing, align);
    let hz = if depth.is_finite() {
        (depth * 0.5).clamp(0.005, 50.0)
    } else {
        0.15
    };
    let bv = if bevel.is_finite() {
        bevel.clamp(0.0, hz * 0.85)
    } else {
        0.0
    };
    let hx = glyphs.bounds_min.x.abs().max(glyphs.bounds_max.x.abs()) + bv + 0.05;
    let hy = glyphs.bounds_min.y.abs().max(glyphs.bounds_max.y.abs()) + bv + 0.05;
    Vec3::new(hx, hy, hz + bv + 0.05)
}
