use crate::palette::EMPTY_MATERIAL_ID;
use crate::voxel::{
    BRICK_SIZE, BrickCoord, DestructibleVoxelComp, NEIGHBORS_6, VoxelVolume,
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

    let r_tan = (vol.voxel_size * 0.62 * scale).max(0.008);
    let r_norm = (vol.voxel_size * 0.48 * scale).max(0.006);

    let mut splats = Vec::new();

    // Cache resolved slot definitions locally so hot inner loops avoid repeated map/clone overhead.
    let mut slot_defs: [Option<crate::palette::VoxelMaterialDef>; 256] =
        std::array::from_fn(|_| None);

    for z in z0..z1 {
        for y in y0..y1 {
            for x in x0..x1 {
                let id = vol.get_id(x, y, z);
                if id == EMPTY_MATERIAL_ID {
                    continue;
                }

                // 6-neighbor surface culling & averaged outward face normal.
                let mut normal_sum = Vec3::ZERO;
                let mut exposed_faces = 0u32;
                for [dx, dy, dz] in NEIGHBORS_6 {
                    if !vol.is_solid_i32(x as i32 + dx, y as i32 + dy, z as i32 + dz) {
                        normal_sum += Vec3::new(dx as f32, dy as f32, dz as f32);
                        exposed_faces += 1;
                    }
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
                let base_color = if vol.is_exposed_damage(x, y, z) {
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
