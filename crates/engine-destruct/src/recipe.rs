use crate::codec::{decode_sparse_bricks_b64, encode_sparse_bricks_b64};
use crate::palette::VoxelPalette;
use crate::voxel::{
    AnchorPolicy, MAX_VOLUME_DIM, VoxelMaterialKind, VoxelVolume, sanitize_dims,
    sanitize_voxel_size,
};
use engine_splat::sdf::SdfShape;
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_asset_max_dim() -> u32 {
    MAX_VOLUME_DIM
}

fn default_true() -> bool {
    true
}

/// Binary compression format for `VoxelRecipe::SparseCompressed`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum SparseVoxelEncoding {
    /// SPXV v1 non-empty `8×8×8` brick stream compressed with LZ4 + Base64.
    #[default]
    Lz4BrickV1,
}

/// Procedural or custom voxel blueprint for destructible structures and detached debris fragments.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub enum VoxelRecipe {
    /// Four corner Stone pillars supporting an elevated Brick/Stone battlement platform + Wood floor + crenellations.
    Watchtower { width: u32, height: u32, depth: u32 },
    /// Wood deck and side rails spanning between two fireproof Stone end-abutments.
    WoodenBridge {
        length: u32,
        width: u32,
        thickness: u32,
        pillar_height: u32,
    },
    /// Solid Stone wall with optional arched doorway opening.
    StoneWall {
        width: u32,
        height: u32,
        depth: u32,
        arch_opening: bool,
    },
    /// Stacked wooden crates.
    CrateStack { width: u32, height: u32, depth: u32 },
    /// Cylindrical oil barrel: `Explosive` core wrapped in a `Wood`/`Metal` shell.
    OilBarrel { radius_vox: u32, height: u32 },
    /// Voxelizes any SplaX `SdfShape` into a solid `VoxelVolume`.
    FromSdf {
        shape: SdfShape,
        dims: [u32; 3],
        material: VoxelMaterialKind,
    },
    /// Legacy dense raw voxel grid (kept for backward compatibility with older scenes).
    Custom { dims: [u32; 3], cells: Vec<u8> },
    /// Compact inline LZ4+Base64 sparse `8³`-brick voxel data (ideal for 64³~128³ custom volumes & debris).
    SparseCompressed {
        dims: [u32; 3],
        #[serde(default)]
        encoding: SparseVoxelEncoding,
        payload_b64: String,
    },
    /// External voxel asset reference (e.g. MagicaVoxel `.vox` project path or `vfs://...`),
    /// hydrated by `engine-assets` / `engine-scene` while allowing entity-level palette & damage overrides.
    AssetRef {
        uri: String,
        #[serde(default = "default_asset_max_dim")]
        max_dim: u32,
        #[serde(default = "default_true")]
        preserve_palette: bool,
    },
}

impl VoxelRecipe {
    /// Encode any `VoxelVolume` into a compact inline `VoxelRecipe::SparseCompressed`.
    pub fn from_volume_compressed(vol: &VoxelVolume) -> Self {
        Self::SparseCompressed {
            dims: vol.dims,
            encoding: SparseVoxelEncoding::Lz4BrickV1,
            payload_b64: encode_sparse_bricks_b64(vol),
        }
    }

    /// Human-readable recipe kind label for diagnostics, Inspector, and CLI output.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Watchtower { .. } => "Watchtower",
            Self::WoodenBridge { .. } => "WoodenBridge",
            Self::StoneWall { .. } => "StoneWall",
            Self::CrateStack { .. } => "CrateStack",
            Self::OilBarrel { .. } => "OilBarrel",
            Self::FromSdf { .. } => "FromSdf",
            Self::Custom { .. } => "Custom",
            Self::SparseCompressed { .. } => "SparseCompressed",
            Self::AssetRef { .. } => "AssetRef",
        }
    }
}

impl Default for VoxelRecipe {
    fn default() -> Self {
        Self::Watchtower {
            width: 10,
            height: 16,
            depth: 10,
        }
    }
}

/// Build a fresh `VoxelVolume` from a `VoxelRecipe` using the default built-in palette.
pub fn build_recipe_volume(
    recipe: &VoxelRecipe,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
) -> VoxelVolume {
    build_recipe_volume_with_palette(recipe, voxel_size, anchor_policy, VoxelPalette::default())
}

/// Build a fresh `VoxelVolume` from a `VoxelRecipe` and attach a custom `VoxelPalette`.
pub fn build_recipe_volume_with_palette(
    recipe: &VoxelRecipe,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
    palette: VoxelPalette,
) -> VoxelVolume {
    let vs = sanitize_voxel_size(voxel_size);
    let mut vol = match recipe {
        VoxelRecipe::Watchtower {
            width,
            height,
            depth,
        } => build_watchtower(*width, *height, *depth, vs, anchor_policy),
        VoxelRecipe::WoodenBridge {
            length,
            width,
            thickness,
            pillar_height,
        } => build_wooden_bridge(*length, *width, *thickness, *pillar_height, vs, anchor_policy),
        VoxelRecipe::StoneWall {
            width,
            height,
            depth,
            arch_opening,
        } => build_stone_wall(*width, *height, *depth, *arch_opening, vs, anchor_policy),
        VoxelRecipe::CrateStack {
            width,
            height,
            depth,
        } => build_crate_stack(*width, *height, *depth, vs, anchor_policy),
        VoxelRecipe::OilBarrel { radius_vox, height } => {
            build_oil_barrel(*radius_vox, *height, vs, anchor_policy)
        }
        VoxelRecipe::FromSdf {
            shape,
            dims,
            material,
        } => build_from_sdf(shape, *dims, *material, vs, anchor_policy),
        VoxelRecipe::Custom { dims, cells } => {
            VoxelVolume::from_cells(*dims, vs, cells.clone(), anchor_policy)
        }
        VoxelRecipe::SparseCompressed {
            dims,
            encoding: SparseVoxelEncoding::Lz4BrickV1,
            payload_b64,
        } => match decode_sparse_bricks_b64(
            payload_b64,
            *dims,
            vs,
            anchor_policy.clone(),
            palette.clone(),
        ) {
            Ok(v) => return v,
            Err(_) => VoxelVolume::new_empty(*dims, vs, anchor_policy),
        },
        VoxelRecipe::AssetRef { .. } => {
            // Unhydrated external asset fallback: empty 1×1×1 placeholder until hydrated by `engine-assets`.
            VoxelVolume::new_empty([1, 1, 1], vs, anchor_policy)
        }
    };
    vol.palette = palette;
    vol
}

fn build_watchtower(
    width: u32,
    height: u32,
    depth: u32,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
) -> VoxelVolume {
    let w = width.clamp(6, MAX_VOLUME_DIM);
    let h = height.clamp(8, MAX_VOLUME_DIM);
    let d = depth.clamp(6, MAX_VOLUME_DIM);
    let mut vol = VoxelVolume::new_empty([w, h, d], voxel_size, anchor_policy);

    let pillar_h = ((h * 2) / 5).clamp(3, h - 4);
    let pw = if w >= 8 { 2 } else { 1 };
    let pd = if d >= 8 { 2 } else { 1 };

    // 1. Four corner Stone pillars supporting the elevated platform.
    for y in 0..pillar_h {
        for dx in 0..pw {
            for dz in 0..pd {
                vol.set(dx, y, dz, VoxelMaterialKind::Stone);
                vol.set(w - 1 - dx, y, dz, VoxelMaterialKind::Stone);
                vol.set(dx, y, d - 1 - dz, VoxelMaterialKind::Stone);
                vol.set(w - 1 - dx, y, d - 1 - dz, VoxelMaterialKind::Stone);
            }
        }
    }

    // 2. Elevated platform at y = pillar_h: Stone outer rim + Wood interior floor.
    for z in 0..d {
        for x in 0..w {
            let on_rim = x == 0 || x == w - 1 || z == 0 || z == d - 1;
            let mat = if on_rim {
                VoxelMaterialKind::Stone
            } else {
                VoxelMaterialKind::Wood
            };
            vol.set(x, pillar_h, z, mat);
        }
    }

    // 3. Upper battlement Brick walls (with small arrow-slit windows, maintaining 6-connectivity).
    let parapet_y = h - 2;
    let mid_y = (pillar_h + 1 + parapet_y) / 2;
    let mid_x = w / 2;
    let mid_z = d / 2;
    for y in (pillar_h + 1)..parapet_y {
        for z in 0..d {
            for x in 0..w {
                let on_rim = x == 0 || x == w - 1 || z == 0 || z == d - 1;
                if !on_rim {
                    continue;
                }
                let is_corner = (x == 0 || x == w - 1) && (z == 0 || z == d - 1);
                let is_window = !is_corner
                    && y == mid_y
                    && (((z == 0 || z == d - 1) && x == mid_x)
                        || ((x == 0 || x == w - 1) && z == mid_z));
                if !is_window {
                    vol.set(x, y, z, VoxelMaterialKind::Brick);
                }
            }
        }
    }

    // 4. Upper Wood walkway floor inside at parapet_y - 1 (if space permits) & Stone parapet at parapet_y.
    if parapet_y > pillar_h + 2 {
        let deck_y = parapet_y - 1;
        for z in 1..(d - 1) {
            for x in 1..(w - 1) {
                vol.set(x, deck_y, z, VoxelMaterialKind::Wood);
            }
        }
    }

    for z in 0..d {
        for x in 0..w {
            let on_rim = x == 0 || x == w - 1 || z == 0 || z == d - 1;
            if on_rim {
                vol.set(x, parapet_y, z, VoxelMaterialKind::Stone);
            }
        }
    }

    // 5. Crenellations (alternating Stone merlons on top of the solid parapet).
    let cren_y = h - 1;
    for z in 0..d {
        for x in 0..w {
            let on_rim = x == 0 || x == w - 1 || z == 0 || z == d - 1;
            if on_rim && ((x + z) % 2 == 0) {
                vol.set(x, cren_y, z, VoxelMaterialKind::Stone);
            }
        }
    }

    vol
}

fn build_wooden_bridge(
    length: u32,
    width: u32,
    thickness: u32,
    pillar_height: u32,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
) -> VoxelVolume {
    let len = length.clamp(6, MAX_VOLUME_DIM);
    let w = width.clamp(2, MAX_VOLUME_DIM);
    let thick = thickness.clamp(1, 6);
    let ph = pillar_height.clamp(1, MAX_VOLUME_DIM.saturating_sub(thick + 1).max(1));
    let dy = (ph + thick + 1).clamp(3, MAX_VOLUME_DIM);
    let mut vol = VoxelVolume::new_empty([len, dy, w], voxel_size, anchor_policy);

    let abut_len = (len / 5).clamp(1, 3).min((len - 2) / 2);
    let deck_top = (ph + thick).min(dy);

    // 1. Stone end-abutments grounded from y = 0 up to deck_top.
    for z in 0..w {
        for y in 0..deck_top {
            for x in 0..abut_len {
                vol.set(x, y, z, VoxelMaterialKind::Stone);
            }
            for x in (len - abut_len)..len {
                vol.set(x, y, z, VoxelMaterialKind::Stone);
            }
        }
    }

    // 2. Wood bridge deck spanning between the two Stone abutments.
    for z in 0..w {
        for y in ph..deck_top {
            for x in abut_len..(len - abut_len) {
                vol.set(x, y, z, VoxelMaterialKind::Wood);
            }
        }
    }

    // 3. Side railings along z = 0 and z = w - 1 at y = deck_top (if room).
    if deck_top < dy {
        let rail_y = deck_top;
        for x in 0..len {
            let mat = if x < abut_len || x >= len - abut_len {
                VoxelMaterialKind::Stone
            } else {
                VoxelMaterialKind::Wood
            };
            vol.set(x, rail_y, 0, mat);
            if w > 1 {
                vol.set(x, rail_y, w - 1, mat);
            }
        }
    }

    vol
}

fn build_stone_wall(
    width: u32,
    height: u32,
    depth: u32,
    arch_opening: bool,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
) -> VoxelVolume {
    let w = width.clamp(3, MAX_VOLUME_DIM);
    let h = height.clamp(3, MAX_VOLUME_DIM);
    let d = depth.clamp(1, MAX_VOLUME_DIM);
    let mut vol = VoxelVolume::new_empty([w, h, d], voxel_size, anchor_policy);

    let cx = (w as f32 - 1.0) * 0.5;
    let arch_half_w = (w as f32 * 0.22).max(1.2);
    let arch_rect_h = ((h as f32) * 0.42).floor();

    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                if arch_opening && w >= 5 && h >= 4 {
                    let dx = (x as f32 - cx).abs();
                    let in_rect = dx <= arch_half_w && (y as f32) < arch_rect_h;
                    let dy_arch = (y as f32) - arch_rect_h;
                    let in_semicircle = dy_arch >= 0.0
                        && (dx * dx + dy_arch * dy_arch) <= arch_half_w * arch_half_w
                        && y + 1 < h;
                    if in_rect || in_semicircle {
                        continue;
                    }
                }
                vol.set(x, y, z, VoxelMaterialKind::Stone);
            }
        }
    }

    vol
}

fn build_crate_stack(
    width: u32,
    height: u32,
    depth: u32,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
) -> VoxelVolume {
    let w = width.clamp(2, MAX_VOLUME_DIM);
    let h = height.clamp(2, MAX_VOLUME_DIM);
    let d = depth.clamp(2, MAX_VOLUME_DIM);
    let mut vol = VoxelVolume::new_empty([w, h, d], voxel_size, anchor_policy);

    let split_y = (h / 2).max(1);
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                // Step top layer inward slightly on large stacks for authentic crate silhouette.
                if y >= split_y && w >= 6 && d >= 6 && (x == 0 || x == w - 1 || z == 0 || z == d - 1)
                {
                    continue;
                }
                vol.set(x, y, z, VoxelMaterialKind::Wood);
            }
        }
    }

    vol
}

fn build_oil_barrel(
    radius_vox: u32,
    height: u32,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
) -> VoxelVolume {
    let r = radius_vox.clamp(2, (MAX_VOLUME_DIM - 1) / 2);
    let h = height.clamp(4, MAX_VOLUME_DIM);
    let diam = (r * 2 + 1).min(MAX_VOLUME_DIM);
    let mut vol = VoxelVolume::new_empty([diam, h, diam], voxel_size, anchor_policy);

    let center = (diam as f32 - 1.0) * 0.5;
    let outer_r = r as f32 + 0.25;
    let core_r = (r as f32 - 0.85).max(0.65);

    for z in 0..diam {
        for y in 0..h {
            for x in 0..diam {
                let dx = x as f32 - center;
                let dz = z as f32 - center;
                let dist = (dx * dx + dz * dz).sqrt();
                if dist > outer_r {
                    continue;
                }
                let mat = if y == 0 || y == h - 1 {
                    VoxelMaterialKind::Metal
                } else if dist <= core_r {
                    VoxelMaterialKind::Explosive
                } else {
                    VoxelMaterialKind::Wood
                };
                vol.set(x, y, z, mat);
            }
        }
    }

    vol
}

fn build_from_sdf(
    shape: &SdfShape,
    dims: [u32; 3],
    material: VoxelMaterialKind,
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
) -> VoxelVolume {
    use engine_splat::interval::{Interval3, eval_shape_interval};

    let dims = sanitize_dims(dims);
    let mut vol = VoxelVolume::new_empty(dims, voxel_size, anchor_policy);
    if !material.is_solid() {
        return vol;
    }

    let center_y = 0.5 * dims[1] as f32 * voxel_size;
    let origin_offset = Vec3::new(0.0, center_y, 0.0);
    const BRICK: u32 = 8;

    let mut bz = 0u32;
    while bz < dims[2] {
        let bz1 = (bz + BRICK).min(dims[2]);
        let mut by = 0u32;
        while by < dims[1] {
            let by1 = (by + BRICK).min(dims[1]);
            let mut bx = 0u32;
            while bx < dims[0] {
                let bx1 = (bx + BRICK).min(dims[0]);
                let p_min = vol.voxel_center_local(bx, by, bz) - origin_offset;
                let p_max = vol.voxel_center_local(bx1 - 1, by1 - 1, bz1 - 1) - origin_offset;
                let iv = eval_shape_interval(shape, Interval3::from_aabb(p_min, p_max));
                if iv.lo > 0.0 {
                    // Entire 8^3 brick strictly outside SDF -> skip 512 evaluations!
                    bx += BRICK;
                    continue;
                }
                if iv.hi <= 0.0 {
                    // Entire 8^3 brick strictly inside SDF -> fill directly without evaluating!
                    for z in bz..bz1 {
                        for y in by..by1 {
                            for x in bx..bx1 {
                                vol.set(x, y, z, material);
                            }
                        }
                    }
                    bx += BRICK;
                    continue;
                }
                for z in bz..bz1 {
                    for y in by..by1 {
                        for x in bx..bx1 {
                            let p_sdf = vol.voxel_center_local(x, y, z) - origin_offset;
                            let d = shape.distance(p_sdf);
                            if d.is_finite() && d <= 0.0 {
                                vol.set(x, y, z, material);
                            }
                        }
                    }
                }
                bx += BRICK;
            }
            by += BRICK;
        }
        bz += BRICK;
    }

    vol
}
