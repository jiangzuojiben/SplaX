//! PNG-backed 2D Pixel Art Sprite Extrusion & Projection Decal texture loader.
//!
//! Bridges `engine_splat::sprite_extrude` (pure-Rust EDT & 6-neighbor surface culling) with
//! on-disk PNG decoding (`image 0.25`) and 1-click conversion into `DestructibleVoxelComp`.

use engine_destruct::{
    AnchorPolicy, DestructibleVoxelComp, MAX_VOLUME_DIM, VoxelMaterialDef, VoxelMaterialKind,
    VoxelPalette, VoxelRecipe, VoxelVolume,
};
use engine_splat::sprite_extrude::{
    MAX_SPRITE_DIM, SpriteExtrudeComp, SpriteExtrudeProfile, bake_rgba_grid_to_splats,
    rasterize_sprite_voxel_grid,
};
use engine_splat::types::SplatGpu;
use image::imageops::FilterType;
use std::path::Path;

/// Decode any PNG/image file on disk into an RGBA8 buffer clamped to `max_dim × max_dim`
/// (nearest-neighbor downscale preserves crisp pixel-art edges!).
pub fn load_rgba_image_clamped(
    path: &Path,
    max_dim: u32,
) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::open(path)
        .map_err(|e| format!("Failed to load image '{}': {e}", path.display()))?;
    let max_d = max_dim.max(1);
    let rgba = if img.width() > max_d || img.height() > max_d {
        img.resize(max_d, max_d, FilterType::Nearest).to_rgba8()
    } else {
        img.to_rgba8()
    };
    Ok((rgba.width(), rgba.height(), rgba.into_raw()))
}

/// Load a decal texture PNG (capped at 512×512 to prevent OOM) for `PaintOp::ProjectionDecal`.
pub fn load_paint_decal_texture(uri: &str, base_dir: Option<&Path>) -> Option<(u32, u32, Vec<u8>)> {
    let p = Path::new(uri);
    let resolved = if p.is_absolute() || base_dir.is_none() {
        p.to_path_buf()
    } else {
        base_dir.unwrap().join(p)
    };
    load_rgba_image_clamped(&resolved, 512).ok()
}

fn resolve_sprite_rgba_and_height(
    comp: &SpriteExtrudeComp,
    base_dir: Option<&Path>,
) -> Result<(u32, u32, Vec<u8>, Option<Vec<f32>>), String> {
    let (w, h, rgba) = if let Some(ref uri) = comp.source_uri {
        let trimmed = uri.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            let resolved = if p.is_absolute() || base_dir.is_none() {
                p.to_path_buf()
            } else {
                base_dir.unwrap().join(p)
            };
            load_rgba_image_clamped(&resolved, MAX_SPRITE_DIM)?
        } else {
            comp.builtin_sprite.to_rgba8_16x16()
        }
    } else {
        comp.builtin_sprite.to_rgba8_16x16()
    };

    let heightmap = if let SpriteExtrudeProfile::Heightmap {
        height_uri: Some(ref huri),
        ..
    } = comp.profile
    {
        let trimmed = huri.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            let resolved = if p.is_absolute() || base_dir.is_none() {
                p.to_path_buf()
            } else {
                base_dir.unwrap().join(p)
            };
            let img = image::open(&resolved)
                .map_err(|e| format!("Failed to load heightmap '{}': {e}", resolved.display()))?
                .resize_exact(w, h, FilterType::Nearest)
                .to_luma8();
            Some(img.into_raw().into_iter().map(|v| v as f32 / 255.0).collect())
        } else {
            None
        }
    } else {
        None
    };

    Ok((w, h, rgba, heightmap))
}

/// Bake a `SpriteExtrudeComp` (either external PNG or built-in starter pixel sprite) into
/// 6-neighbor surface-culled local-space `SplatGpu`s.
pub fn bake_sprite_extrude_comp(
    comp: &SpriteExtrudeComp,
    base_dir: Option<&Path>,
) -> Result<Vec<SplatGpu>, String> {
    let (w, h, rgba, hm) = resolve_sprite_rgba_and_height(comp, base_dir)?;
    bake_rgba_grid_to_splats(w, h, &rgba, hm.as_deref(), comp)
}

/// Convert any `SpriteExtrudeComp` directly into a playable, blastable `DestructibleVoxelComp`
/// (`VoxelRecipe::SparseCompressed`), preserving original sprite pixel colors in up to 255
/// `VoxelPalette` slots (`color_jitter = 0.0`) while binding each color to its closest physical
/// `VoxelMaterialKind`, and cleanly downscaling if the sprite exceeds `MAX_VOLUME_DIM`.
pub fn sprite_extrude_to_destructible(
    comp: &SpriteExtrudeComp,
    base_dir: Option<&Path>,
) -> Result<DestructibleVoxelComp, String> {
    let (w, h, rgba, hm) = resolve_sprite_rgba_and_height(comp, base_dir)?;
    let grid = rasterize_sprite_voxel_grid(w, h, &rgba, hm.as_deref(), comp)?;

    let [sx, sy, sz] = grid.dims;
    let max_d = MAX_VOLUME_DIM;
    let scale_down = (sx.max(sy).max(sz) as f32 / max_d as f32).max(1.0);
    let dx = ((sx as f32 / scale_down).ceil() as u32).clamp(1, max_d);
    let dy = ((sy as f32 / scale_down).ceil() as u32).clamp(1, max_d);
    let dz = ((sz as f32 / scale_down).ceil() as u32).clamp(1, max_d);
    let vs = (grid.voxel_size * scale_down).clamp(0.04, 1.0);

    let mut vol = VoxelVolume::new_empty([dx, dy, dz], vs, AnchorPolicy::BottomLayer);
    let mut palette = VoxelPalette::default();
    let mut color_to_slot: std::collections::HashMap<[u8; 3], u8> =
        std::collections::HashMap::new();
    let mut slot_rgb: [[u8; 3]; 256] = [[0; 3]; 256];
    let mut next_slot: u16 = 1;

    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                if let Some(rgb) = grid.cells[grid.idx(x, y, z)] {
                    let lx = ((x as f32 / scale_down).floor() as u32).min(dx - 1);
                    let ly = ((y as f32 / scale_down).floor() as u32).min(dy - 1);
                    let lz = ((z as f32 / scale_down).floor() as u32).min(dz - 1);
                    // Preserve exact colors up to 255 slots; fall back to nearest assigned slot if > 255.
                    let slot = if let Some(&existing) = color_to_slot.get(&rgb) {
                        existing
                    } else if next_slot <= 255 {
                        let s = next_slot as u8;
                        next_slot += 1;
                        color_to_slot.insert(rgb, s);
                        slot_rgb[s as usize] = rgb;
                        let base_kind = classify_rgb_material(rgb);
                        let mut def = VoxelMaterialDef::from_rgb_and_kind(
                            format!("Pixel #{s}"),
                            rgb,
                            base_kind,
                        );
                        def.color_jitter = 0.0;
                        palette.set(s, def);
                        s
                    } else {
                        let mut best_s = 1u8;
                        let mut best_d = u32::MAX;
                        for s in 1u8..=255 {
                            let c = slot_rgb[s as usize];
                            let dr = rgb[0].abs_diff(c[0]) as u32;
                            let dg = rgb[1].abs_diff(c[1]) as u32;
                            let db = rgb[2].abs_diff(c[2]) as u32;
                            let d = dr * dr + dg * dg + db * db;
                            if d < best_d {
                                best_d = d;
                                best_s = s;
                            }
                        }
                        best_s
                    };
                    vol.set_id(lx, ly, lz, slot);
                }
            }
        }
    }
    vol.palette = palette.clone();

    let recipe = VoxelRecipe::from_volume_compressed(&vol);
    let mut dv = DestructibleVoxelComp::new(recipe, vs).with_palette(palette);
    dv.anchor_policy = AnchorPolicy::BottomLayer;
    dv.outline_group_id = comp.outline_group_id;
    dv.ensure_volume();
    Ok(dv)
}

fn classify_rgb_material(rgb: [u8; 3]) -> VoxelMaterialKind {
    const CANDIDATES: [VoxelMaterialKind; 7] = [
        VoxelMaterialKind::Stone,
        VoxelMaterialKind::Wood,
        VoxelMaterialKind::Brick,
        VoxelMaterialKind::Metal,
        VoxelMaterialKind::Ice,
        VoxelMaterialKind::Glass,
        VoxelMaterialKind::Explosive,
    ];
    let mut best = VoxelMaterialKind::Stone;
    let mut best_d = u32::MAX;
    for m in CANDIDATES {
        let c = m.props().color;
        let dr = rgb[0].abs_diff(c[0]) as u32;
        let dg = rgb[1].abs_diff(c[1]) as u32;
        let db = rgb[2].abs_diff(c[2]) as u32;
        let d = dr * dr + dg * dg + db * db;
        if d < best_d {
            best_d = d;
            best = m;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_splat::sprite_extrude::BuiltInSprite;

    #[test]
    fn png_sprite_extrude_and_destructible_conversion() {
        let dir = std::env::temp_dir().join("splax_sprite_extrude_png_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Save a crisp 16x16 shield PNG to disk
        let (w, h, rgba) = BuiltInSprite::Shield.to_rgba8_16x16();
        let img = image::RgbaImage::from_raw(w, h, rgba).unwrap();
        let png_path = dir.join("shield.png");
        img.save(&png_path).unwrap();

        let comp = SpriteExtrudeComp {
            source_uri: Some(png_path.display().to_string()),
            profile: SpriteExtrudeProfile::Inflated {
                max_depth_layers: 6,
                roundness: 0.9,
            },
            ..Default::default()
        };
        let splats = bake_sprite_extrude_comp(&comp, None).unwrap();
        assert!(splats.len() > 100);

        let mut dv = sprite_extrude_to_destructible(&comp, None).unwrap();
        assert!(dv.ensure_volume().solid_count() > 100);
        assert!(
            matches!(dv.recipe, VoxelRecipe::SparseCompressed { .. }),
            "SpriteExtrude destructible conversion must use compact SparseCompressed"
        );
        assert!(
            !dv.palette.is_empty(),
            "SpriteExtrude destructible conversion must preserve original sprite colors in palette"
        );

        // Decal texture loader also decodes the PNG cleanly
        let loaded = load_paint_decal_texture(&png_path.display().to_string(), None).unwrap();
        assert_eq!((loaded.0, loaded.1), (16, 16));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
