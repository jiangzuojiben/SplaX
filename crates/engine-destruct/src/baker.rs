use crate::palette::EMPTY_MATERIAL_ID;
use crate::voxel::{
    BRICK_SIZE, BrickCoord, BrickNeighborhood, DestructibleVoxelComp, VoxelVolume,
};
use engine_core::render_settings::AnimMode;
use engine_splat::types::{SplatGpu, covariance_from_basis, tangent_basis};
use glam::Vec3;

#[inline]
fn voxel_hash(x: u32, y: u32, z: u32) -> u32 {
    let mut n = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(z.wrapping_mul(2_147_483_647));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^ (n >> 16)
}

#[inline]
fn jitter_rgb(rgb: [u8; 3], hash: u32, jitter_amount: f32) -> [u8; 3] {
    if !jitter_amount.is_finite() || jitter_amount <= 1e-4 {
        return rgb;
    }
    let j = jitter_amount.clamp(0.0, 0.25);
    let signed = ((hash & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
    let scale = (1.0 + signed * j).clamp(0.75, 1.25);
    [
        (rgb[0] as f32 * scale).clamp(0.0, 255.0).round() as u8,
        (rgb[1] as f32 * scale).clamp(0.0, 255.0).round() as u8,
        (rgb[2] as f32 * scale).clamp(0.0, 255.0).round() as u8,
    ]
}

/// Bake a single `8×8×8` brick of a `VoxelVolume` into Pixel-GS 64B `SplatGpu`s
/// with strict 6-neighbor interior surface culling and fractured inner-face tinting.
pub fn bake_voxel_brick_splats(
    vol: &VoxelVolume,
    brick: BrickCoord,
    splat_scale: f32,
    outline_group_id: u16,
) -> Vec<SplatGpu> {
    let scale = if splat_scale.is_finite() && splat_scale > 0.0 {
        splat_scale.clamp(0.25, 3.0)
    } else {
        1.05
    };

    let x0 = brick.bx.saturating_mul(BRICK_SIZE);
    let y0 = brick.by.saturating_mul(BRICK_SIZE);
    let z0 = brick.bz.saturating_mul(BRICK_SIZE);
    if x0 >= vol.dims[0] || y0 >= vol.dims[1] || z0 >= vol.dims[2] {
        return Vec::new();
    }
    let x1 = (x0 + BRICK_SIZE).min(vol.dims[0]);
    let y1 = (y0 + BRICK_SIZE).min(vol.dims[1]);
    let z1 = (z0 + BRICK_SIZE).min(vol.dims[2]);

    // 7-brick neighbor pointer cache: early-out immediately on empty bricks and eliminate all
    // per-voxel BTreeMap lookups inside the 8x8x8 loop!
    let nbh = BrickNeighborhood::fetch(vol, brick.bx, brick.by, brick.bz);
    let Some(center) = nbh.center else {
        return Vec::new();
    };

    let r_tan = (vol.voxel_size * 0.62 * scale).max(0.008);
    let r_norm = (vol.voxel_size * 0.48 * scale).max(0.006);

    let mut splats = Vec::new();

    // Cache resolved slot definitions locally so hot inner loops avoid repeated map/clone overhead.
    let mut slot_defs: [Option<crate::palette::VoxelMaterialDef>; 256] =
        std::array::from_fn(|_| None);

    let lx_n = (x1 - x0) as usize;
    let ly_n = (y1 - y0) as usize;
    let lz_n = (z1 - z0) as usize;
    let has_neg_x = x0 > 0;
    let has_pos_x = x1 < vol.dims[0];
    let has_neg_y = y0 > 0;
    let has_pos_y = y1 < vol.dims[1];
    let has_neg_z = z0 > 0;
    let has_pos_z = z1 < vol.dims[2];

    for lz in 0..lz_n {
        let z = z0 + lz as u32;
        let z_base = lz << 6;
        for ly in 0..ly_n {
            let y = y0 + ly as u32;
            let yz_base = z_base + (ly << 3);
            for lx in 0..lx_n {
                let li = yz_base + lx;
                let id = center.data[li];
                if id == EMPTY_MATERIAL_ID {
                    continue;
                }
                let x = x0 + lx as u32;

                // 6-neighbor surface culling & averaged outward face normal using 7-brick O(1) cache.
                let mut normal_sum = Vec3::ZERO;
                let mut exposed_faces = 0u32;

                let solid_nx = if lx > 0 {
                    center.data[li - 1] != EMPTY_MATERIAL_ID
                } else {
                    has_neg_x && BrickNeighborhood::is_solid_in(nbh.neg_x, 7, ly, lz)
                };
                if !solid_nx {
                    normal_sum.x -= 1.0;
                    exposed_faces += 1;
                }

                let solid_px = if lx + 1 < lx_n {
                    center.data[li + 1] != EMPTY_MATERIAL_ID
                } else if lx == 7 && has_pos_x {
                    BrickNeighborhood::is_solid_in(nbh.pos_x, 0, ly, lz)
                } else {
                    false
                };
                if !solid_px {
                    normal_sum.x += 1.0;
                    exposed_faces += 1;
                }

                let solid_ny = if ly > 0 {
                    center.data[li - 8] != EMPTY_MATERIAL_ID
                } else {
                    has_neg_y && BrickNeighborhood::is_solid_in(nbh.neg_y, lx, 7, lz)
                };
                if !solid_ny {
                    normal_sum.y -= 1.0;
                    exposed_faces += 1;
                }

                let solid_py = if ly + 1 < ly_n {
                    center.data[li + 8] != EMPTY_MATERIAL_ID
                } else if ly == 7 && has_pos_y {
                    BrickNeighborhood::is_solid_in(nbh.pos_y, lx, 0, lz)
                } else {
                    false
                };
                if !solid_py {
                    normal_sum.y += 1.0;
                    exposed_faces += 1;
                }

                let solid_nz = if lz > 0 {
                    center.data[li - 64] != EMPTY_MATERIAL_ID
                } else {
                    has_neg_z && BrickNeighborhood::is_solid_in(nbh.neg_z, lx, ly, 7)
                };
                if !solid_nz {
                    normal_sum.z -= 1.0;
                    exposed_faces += 1;
                }

                let solid_pz = if lz + 1 < lz_n {
                    center.data[li + 64] != EMPTY_MATERIAL_ID
                } else if lz == 7 && has_pos_z {
                    BrickNeighborhood::is_solid_in(nbh.pos_z, lx, ly, 0)
                } else {
                    false
                };
                if !solid_pz {
                    normal_sum.z += 1.0;
                    exposed_faces += 1;
                }

                if exposed_faces == 0 {
                    continue;
                }

                let normal = if normal_sum.length_squared() > 1e-4 {
                    normal_sum.normalize()
                } else {
                    Vec3::Y
                };

                let def = slot_defs[id as usize]
                    .get_or_insert_with(|| vol.palette.resolve(id));
                let base_color = if center.is_damaged(li) {
                    def.inner_color
                } else {
                    def.color
                };
                let h = voxel_hash(x, y, z);
                let rgb = jitter_rgb(base_color, h, def.color_jitter);
                let seed = ((h >> 16) & 0x3) as u8;

                let pos = vol.voxel_center_local(x, y, z);
                let (t1, t2) = tangent_basis(normal);
                let cov = covariance_from_basis(t1, t2, normal, r_tan, r_tan, r_norm);
                let density = def.splat_density.clamp(0.05, 1.0);

                splats.push(SplatGpu::new(
                    pos,
                    density,
                    cov,
                    rgb,
                    def.ramp_id,
                    outline_group_id,
                    def.footprint,
                    seed,
                    normal,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
        }
    }

    splats
}

/// Bake all `8×8×8` bricks of a `DestructibleVoxelComp`, pairing each brick with its
/// halo-aware 64-bit content hash for incremental `AssetServer` caching.
pub fn bake_all_bricks(comp: &DestructibleVoxelComp) -> Vec<(BrickCoord, u64, Vec<SplatGpu>)> {
    let vol = comp.volume_cow();
    vol.all_bricks()
        .into_iter()
        .map(|brick| {
            let hash = vol.brick_content_hash(brick);
            let splats =
                bake_voxel_brick_splats(&vol, brick, comp.splat_scale, comp.outline_group_id);
            (brick, hash, splats)
        })
        .collect()
}
