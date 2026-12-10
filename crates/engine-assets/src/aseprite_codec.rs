//! Ink Studio `pixelDocumentFromAseprite`-inspired Aseprite JSON + PNG sprite sheet importer.
//!
//! Supports both Aseprite JSON Array (`frames: [{ frame, duration }]`) and Hash
//! (`frames: { "walk 0.ase": { frame, duration } }`) schemas plus `meta.frameTags`,
//! slicing every frame from the companion sprite sheet PNG and extruding each into a 3D
//! pixel-art `WorldBuffer` flipbook!

use engine_splat::sprite_extrude::{
    SpriteExtrudeComp, SpriteExtrudeProfile, bake_rgba_grid_to_splats,
};
use engine_splat::types::WorldBuffer;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Single parsed frame rectangle and timing from an Aseprite `.json` sheet descriptor.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AsepriteFrameMeta {
    pub name: String,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub duration_ms: u32,
}

/// Named animation loop tag from Aseprite `meta.frameTags` (e.g. `"Idle"`, `"Walk"`, `"Attack"`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AsepriteTag {
    pub name: String,
    pub from: usize,
    pub to: usize,
    pub direction: String,
}

/// Decoded multi-frame 3D pixel-art flipbook ready for playback or scene export.
#[derive(Clone, Debug)]
pub struct AsepriteFlipbook {
    pub name: String,
    pub frames: Vec<WorldBuffer>,
    pub frame_meta: Vec<AsepriteFrameMeta>,
    pub tags: Vec<AsepriteTag>,
}

/// Parse Aseprite `.json` metadata (`frames` array/object + `meta.frameTags`).
pub fn parse_aseprite_json(json_bytes: &[u8]) -> Result<(Vec<AsepriteFrameMeta>, Vec<AsepriteTag>), String> {
    let root: Value = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("Invalid Aseprite JSON: {e}"))?;
    let mut frames = Vec::new();
    let parse_entry = |name: String, val: &Value| -> Option<AsepriteFrameMeta> {
        let fr = val.get("frame")?;
        let x = fr.get("x")?.as_u64()? as u32;
        let y = fr.get("y")?.as_u64()? as u32;
        let w = fr.get("w")?.as_u64()? as u32;
        let h = fr.get("h")?.as_u64()? as u32;
        let duration_ms = val.get("duration").and_then(|v| v.as_u64()).unwrap_or(100) as u32;
        if w == 0 || h == 0 {
            return None;
        }
        Some(AsepriteFrameMeta {
            name,
            x,
            y,
            w,
            h,
            duration_ms: duration_ms.max(10),
        })
    };

    if let Some(arr) = root.get("frames").and_then(|v| v.as_array()) {
        for (i, item) in arr.iter().enumerate() {
            let fname = item
                .get("filename")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("frame_{i}"));
            if let Some(meta) = parse_entry(fname, item) {
                frames.push(meta);
            }
        }
    } else if let Some(obj) = root.get("frames").and_then(|v| v.as_object()) {
        for (fname, item) in obj {
            if let Some(meta) = parse_entry(fname.clone(), item) {
                frames.push(meta);
            }
        }
    } else {
        return Err("Aseprite JSON missing 'frames' array or object".to_string());
    }

    if frames.is_empty() {
        return Err("Aseprite JSON contained 0 valid frames".to_string());
    }

    let mut tags = Vec::new();
    if let Some(ftags) = root
        .get("meta")
        .and_then(|m| m.get("frameTags"))
        .and_then(|v| v.as_array())
    {
        for t in ftags {
            let name = t
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("Tag")
                .to_string();
            let from = t.get("from").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let to = t.get("to").and_then(|v| v.as_u64()).unwrap_or(from as u64) as usize;
            let direction = t
                .get("direction")
                .and_then(|v| v.as_str())
                .unwrap_or("forward")
                .to_string();
            tags.push(AsepriteTag {
                name,
                from,
                to,
                direction,
            });
        }
    }

    Ok((frames, tags))
}

/// Slice an Aseprite sprite sheet PNG using its JSON descriptor and extrude every frame into 3D splats.
pub fn decode_aseprite_flipbook(
    name: impl Into<String>,
    json_bytes: &[u8],
    png_bytes: &[u8],
    pixel_size: f32,
    profile: SpriteExtrudeProfile,
) -> Result<AsepriteFlipbook, String> {
    let flip_name = name.into();
    let (frame_meta, tags) = parse_aseprite_json(json_bytes)?;
    let sheet = image::load_from_memory(png_bytes)
        .map_err(|e| format!("Failed to decode Aseprite PNG sheet: {e}"))?
        .to_rgba8();
    let (sw, sh) = sheet.dimensions();

    let comp = SpriteExtrudeComp {
        pixel_size: pixel_size.clamp(0.01, 0.5),
        profile,
        ..Default::default()
    };

    let mut frames = Vec::with_capacity(frame_meta.len());
    for (idx, fm) in frame_meta.iter().enumerate() {
        if fm.x + fm.w > sw || fm.y + fm.h > sh {
            return Err(format!(
                "Aseprite frame '{}' ({},{},{}x{}) exceeds sheet size {}x{}",
                fm.name, fm.x, fm.y, fm.w, fm.h, sw, sh
            ));
        }
        let mut sub_rgba = Vec::with_capacity((fm.w as usize) * (fm.h as usize) * 4);
        for py in fm.y..(fm.y + fm.h) {
            for px in fm.x..(fm.x + fm.w) {
                sub_rgba.extend_from_slice(&sheet.get_pixel(px, py).0);
            }
        }
        let splats = bake_rgba_grid_to_splats(fm.w, fm.h, &sub_rgba, None, &comp)?;
        frames.push(WorldBuffer::from_splats(
            format!("{flip_name}_frame_{idx}"),
            splats,
        ));
    }

    Ok(AsepriteFlipbook {
        name: flip_name,
        frames,
        frame_meta,
        tags,
    })
}
