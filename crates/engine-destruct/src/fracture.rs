use crate::palette::{EMPTY_MATERIAL_ID, VoxelMaterialId, VoxelPalette};
use crate::voxel::{
    AnchorPolicy, BRICK_SIZE, BrickCoord, DestructibleVoxelComp, NEIGHBORS_6, SparseVoxelBrick,
    VoxelMaterialKind, VoxelVolume,
};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Lightweight flying debris particle spec for small detached voxel clusters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MicroDebrisSpec {
    pub local_pos: [f32; 3],
    pub vel: [f32; 3],
    pub color: [u8; 3],
    pub ramp_id: u8,
    pub size: f32,
}

/// Large detached connected component cropped to its tight AABB, ready to become
/// an independent dynamic rigid body (`DestructibleVoxelComp` + physics body).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DebrisIsland {
    pub volume: VoxelVolume,
    #[schemars(with = "[f32; 3]")]
    pub local_offset: Vec3,
    pub mass: f32,
    #[schemars(with = "[f32; 3]")]
    pub linear_vel: Vec3,
    #[schemars(with = "[f32; 3]")]
    pub angular_vel: Vec3,
    pub voxel_count: usize,
}

/// Output summary of a blast, burn, melt, or carve operation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BlastResult {
    pub removed_count: usize,
    pub secondary_explosions: Vec<[f32; 3]>,
    pub dirty_bricks: Vec<BrickCoord>,
    pub micro_debris: Vec<MicroDebrisSpec>,
    pub detached_islands: Vec<DebrisIsland>,
    /// Flying voxel fragments sampled directly from voxels shattered inside the blast cavity.
    #[serde(default)]
    pub blast_debris: Vec<MicroDebrisSpec>,
    #[serde(default)]
    pub primary_material: Option<VoxelMaterialKind>,
    #[serde(default)]
    pub primary_material_id: Option<VoxelMaterialId>,
}

const MAX_SECONDARY_EPICENTERS: usize = 16;
const MAX_SECONDARY_EXPLOSION_RECORDS: usize = 256;
const MAX_MICRO_DEBRIS_PER_CLUSTER: usize = 20;
const MAX_BLAST_MICRO_DEBRIS: usize = 52;
/// Detached islands larger than this threshold under strong blasts split via Voronoi seeds
/// into 2..=4 jagged chunks so buildings fracture naturally instead of lifting as a single block.
const VORONOI_SPLIT_MIN_VOXELS: usize = 120;

fn dominant_material(
    counts: &[usize; 256],
    palette: &VoxelPalette,
) -> (Option<VoxelMaterialId>, Option<VoxelMaterialKind>) {
    let mut best_idx = 0usize;
    let mut best_cnt = 0usize;
    for (i, &c) in counts.iter().enumerate().skip(1) {
        if c > best_cnt {
            best_cnt = c;
            best_idx = i;
        }
    }
    if best_cnt == 0 {
        (None, None)
    } else {
        let id = best_idx as u8;
        (Some(id), Some(palette.base_kind(id)))
    }
}

fn build_removed_micro_debris(
    removed_samples: &[([u32; 3], Vec3, VoxelMaterialId)],
    palette: &VoxelPalette,
    blast_origin: Vec3,
    blast_power: f32,
    voxel_size: f32,
    max_count: usize,
) -> Vec<MicroDebrisSpec> {
    if removed_samples.is_empty() || max_count == 0 {
        return Vec::new();
    }
    let safe_origin = if blast_origin.is_finite() {
        blast_origin
    } else {
        Vec3::ZERO
    };
    let safe_power = blast_power.clamp(0.8, 30.0);
    let step = (removed_samples.len() / max_count).max(1);
    let mut out = Vec::with_capacity(removed_samples.len().min(max_count));
    for (i, &([x, y, z], p, mat_id)) in removed_samples.iter().enumerate() {
        if i % step != 0 || out.len() >= max_count {
            continue;
        }
        let delta = p - safe_origin;
        let dist = delta.length();
        let radial = if dist > 1e-4 {
            delta / dist
        } else {
            Vec3::new(
                hash_coords_f32(x, y, z, 3),
                0.75,
                hash_coords_f32(x, y, z, 7),
            )
            .normalize_or_zero()
        };
        let jitter = Vec3::new(
            hash_coords_f32(x, y, z, 17),
            hash_coords_f32(x, y, z, 31) * 0.5 + 0.5,
            hash_coords_f32(x, y, z, 47),
        );
        let speed = (safe_power * 1.15 / (0.65 + dist * 0.65)).clamp(1.8, 10.5);
        let vel = radial * speed + Vec3::Y * (1.2 + speed * 0.42).min(6.2) + jitter * 1.65;
        let def = palette.resolve(mat_id);
        let use_inner = (i & 1) == 1;
        out.push(MicroDebrisSpec {
            local_pos: p.to_array(),
            vel: vel.to_array(),
            color: if use_inner { def.inner_color } else { def.color },
            ramp_id: def.ramp_id,
            size: (voxel_size * (0.68 + 0.42 * ((x.wrapping_mul(7) ^ z.wrapping_mul(13)) & 7) as f32 / 7.0))
                .clamp(0.05, 0.36),
        });
    }
    out
}

/// Deterministically split a large detached voxel cluster into 2..=4 irregular Voronoi chunks
/// biased around the blast direction so collapsing structures break into tumbling masonry/timber.
fn split_component_voronoi(
    cells_meta: Vec<([u32; 3], VoxelMaterialId, bool)>,
    vol: &VoxelVolume,
    blast_origin: Vec3,
    target_chunks: usize,
    min_chunk_voxels: usize,
) -> Vec<Vec<([u32; 3], VoxelMaterialId, bool)>> {
    let n_chunks = target_chunks.clamp(2, 4);
    if cells_meta.len() < min_chunk_voxels.max(12) * 2 {
        return vec![cells_meta];
    }

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &([x, y, z], _, _) in &cells_meta {
        let p = vol.voxel_center_local(x, y, z);
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let center = (bmin + bmax) * 0.5;
    let ext = (bmax - bmin).max(Vec3::splat(vol.voxel_size));

    // Place Voronoi seeds asymmetrically along the dominant horizontal axes + slight vertical offset
    let base_angle = (center.z - blast_origin.z).atan2(center.x - blast_origin.x);
    let mut seeds = Vec::with_capacity(n_chunks);
    for k in 0..n_chunks {
        let ang = base_angle + (k as f32) * (std::f32::consts::TAU / n_chunks as f32) + 0.37;
        let y_off = if (k & 1) == 0 { -0.18 } else { 0.22 };
        let seed = center
            + Vec3::new(
                ang.cos() * ext.x * 0.28,
                y_off * ext.y,
                ang.sin() * ext.z * 0.28,
            );
        seeds.push(seed);
    }

    let mut buckets: Vec<Vec<([u32; 3], VoxelMaterialId, bool)>> =
        (0..n_chunks).map(|_| Vec::new()).collect();
    for item in cells_meta {
        let ([x, y, z], _, _) = item;
        let p = vol.voxel_center_local(x, y, z);
        // Subtle deterministic jagged warp so fracture seams look irregular rather than planar
        let warp = Vec3::new(
            hash_coords_f32(x, y, z, 71),
            hash_coords_f32(x, y, z, 89),
            hash_coords_f32(x, y, z, 103),
        ) * (vol.voxel_size * 0.65);
        let pw = p + warp;
        let mut best_k = 0usize;
        let mut best_d2 = f32::INFINITY;
        for (k, &s) in seeds.iter().enumerate() {
            let d2 = pw.distance_squared(s);
            if d2 < best_d2 {
                best_d2 = d2;
                best_k = k;
            }
        }
        buckets[best_k].push(item);
    }

    buckets.retain(|b| !b.is_empty());
    buckets.sort_by_key(|b| std::cmp::Reverse(b.len()));
    buckets
}

#[inline]
fn hash_coords_f32(x: u32, y: u32, z: u32, salt: u32) -> f32 {
    let mut n = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(z.wrapping_mul(2_147_483_647))
        .wrapping_add(salt.wrapping_mul(1_442_695_041));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    ((n & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0
}

#[inline]
fn mark_dirty_bricks_for_voxel(
    dims: [u32; 3],
    x: u32,
    y: u32,
    z: u32,
    dirty: &mut BTreeSet<BrickCoord>,
) {
    let b = BrickCoord::from_voxel(x, y, z);
    dirty.insert(b);

    let lx = x % BRICK_SIZE;
    let ly = y % BRICK_SIZE;
    let lz = z % BRICK_SIZE;

    if lx == 0 && b.bx > 0 {
        dirty.insert(BrickCoord::new(b.bx - 1, b.by, b.bz));
    }
    if lx == BRICK_SIZE - 1 && x + 1 < dims[0] {
        dirty.insert(BrickCoord::new(b.bx + 1, b.by, b.bz));
    }
    if ly == 0 && b.by > 0 {
        dirty.insert(BrickCoord::new(b.bx, b.by - 1, b.bz));
    }
    if ly == BRICK_SIZE - 1 && y + 1 < dims[1] {
        dirty.insert(BrickCoord::new(b.bx, b.by + 1, b.bz));
    }
    if lz == 0 && b.bz > 0 {
        dirty.insert(BrickCoord::new(b.bx, b.by, b.bz - 1));
    }
    if lz == BRICK_SIZE - 1 && z + 1 < dims[2] {
        dirty.insert(BrickCoord::new(b.bx, b.by, b.bz + 1));
    }
}

fn remove_voxel_and_mark(
    vol: &mut VoxelVolume,
    sparse_overrides: &mut BTreeMap<u32, u8>,
    dirty: &mut BTreeSet<BrickCoord>,
    x: u32,
    y: u32,
    z: u32,
) -> Option<VoxelMaterialId> {
    let mat_id = vol.get_id(x, y, z);
    if mat_id == EMPTY_MATERIAL_ID {
        return None;
    }
    if let Some(idx) = vol.linear_index(x, y, z) {
        vol.set_id(x, y, z, EMPTY_MATERIAL_ID);
        sparse_overrides.insert(idx as u32, EMPTY_MATERIAL_ID);
        mark_dirty_bricks_for_voxel(vol.dims, x, y, z, dirty);

        for [dx, dy, dz] in NEIGHBORS_6 {
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            let nz = z as i32 + dz;
            if vol.is_solid_i32(nx, ny, nz) {
                vol.set_exposed_damage(nx as u32, ny as u32, nz as u32, true);
            }
        }
        return Some(mat_id);
    }
    None
}

/// Trigger data-driven chain detonations inside `vol` for any ignited/destroyed voxels with
/// `explosive_radius > 0.0`, using each triggering slot's configured radius & blast power.
#[allow(clippy::too_many_arguments)]
fn propagate_explosive_chain(
    vol: &mut VoxelVolume,
    sparse_overrides: &mut BTreeMap<u32, u8>,
    dirty: &mut BTreeSet<BrickCoord>,
    initial_triggers: Vec<(Vec3, f32, f32)>,
    removed_count: &mut usize,
    secondary_explosions: &mut Vec<[f32; 3]>,
    removed_samples: &mut Vec<([u32; 3], Vec3, VoxelMaterialId)>,
    mat_counts: &mut [usize; 256],
) {
    if initial_triggers.is_empty() {
        return;
    }

    let mut pending: VecDeque<(Vec3, f32, f32)> = VecDeque::new();
    let mut processed_epicenters: Vec<(Vec3, f32)> = Vec::new();

    for (pos, raw_radius, raw_power) in initial_triggers {
        let exp_radius = raw_radius.max(vol.voxel_size * 2.0).min(24.0);
        let chain_power = raw_power.clamp(0.5, 100.0);
        if secondary_explosions.len() < MAX_SECONDARY_EXPLOSION_RECORDS {
            secondary_explosions.push(pos.to_array());
        }
        let min_sep_sq = (exp_radius * 0.45).powi(2);
        let far_enough = processed_epicenters
            .iter()
            .all(|&(e, prev_r)| e.distance_squared(pos) >= min_sep_sq.min((prev_r * 0.45).powi(2)));
        if far_enough && processed_epicenters.len() < MAX_SECONDARY_EPICENTERS {
            processed_epicenters.push((pos, exp_radius));
            pending.push_back((pos, exp_radius, chain_power));
        }
    }

    while let Some((center, exp_radius, chain_power)) = pending.pop_front() {
        let Some((min_v, max_v)) = sphere_voxel_aabb(vol, center, exp_radius) else {
            continue;
        };
        for z in min_v[2]..=max_v[2] {
            for y in min_v[1]..=max_v[1] {
                for x in min_v[0]..=max_v[0] {
                    let mat_id = vol.get_id(x, y, z);
                    if mat_id == EMPTY_MATERIAL_ID {
                        continue;
                    }
                    let p = vol.voxel_center_local(x, y, z);
                    let dist = p.distance(center);
                    if dist > exp_radius {
                        continue;
                    }
                    let def = vol.palette.resolve(mat_id);
                    let falloff = 1.0 - 0.25 * (dist / exp_radius).clamp(0.0, 1.0);
                    if chain_power * falloff < def.hardness {
                        continue;
                    }
                    if let Some(removed_id) =
                        remove_voxel_and_mark(vol, sparse_overrides, dirty, x, y, z)
                    {
                        *removed_count += 1;
                        mat_counts[removed_id as usize] += 1;
                        if removed_samples.len() < 1024 {
                            removed_samples.push(([x, y, z], p, removed_id));
                        }
                        if def.explosive_radius > 0.0 {
                            let next_r = def.explosive_radius.max(vol.voxel_size * 2.0).min(24.0);
                            let next_p = def.explosive_power.clamp(0.5, 100.0);
                            if secondary_explosions.len() < MAX_SECONDARY_EXPLOSION_RECORDS {
                                secondary_explosions.push(p.to_array());
                            }
                            let sep_sq = (next_r * 0.45).powi(2);
                            let far_enough = processed_epicenters.iter().all(|&(e, prev_r)| {
                                e.distance_squared(p) >= sep_sq.min((prev_r * 0.45).powi(2))
                            });
                            if far_enough && processed_epicenters.len() < MAX_SECONDARY_EPICENTERS {
                                processed_epicenters.push((p, next_r));
                                pending.push_back((p, next_r, next_p));
                            }
                        }
                    }
                }
            }
        }
    }
}

fn sphere_voxel_aabb(vol: &VoxelVolume, center: Vec3, radius: f32) -> Option<([u32; 3], [u32; 3])> {
    if vol.dims[0] == 0
        || vol.dims[1] == 0
        || vol.dims[2] == 0
        || !center.is_finite()
        || !radius.is_finite()
        || radius <= 0.0
    {
        return None;
    }
    let (bmin, bmax) = vol.local_bounds();
    let smin = center - Vec3::splat(radius);
    let smax = center + Vec3::splat(radius);
    if smax.x < bmin.x
        || smin.x > bmax.x
        || smax.y < bmin.y
        || smin.y > bmax.y
        || smax.z < bmin.z
        || smin.z > bmax.z
    {
        return None;
    }
    let inv = 1.0 / vol.voxel_size;
    let min_x = ((smin.x - bmin.x) * inv).floor().max(0.0) as u32;
    let min_y = ((smin.y - bmin.y) * inv).floor().max(0.0) as u32;
    let min_z = ((smin.z - bmin.z) * inv).floor().max(0.0) as u32;
    let max_x = (((smax.x - bmin.x) * inv).ceil().max(0.0) as u32).min(vol.dims[0] - 1);
    let max_y = (((smax.y - bmin.y) * inv).ceil().max(0.0) as u32).min(vol.dims[1] - 1);
    let max_z = (((smax.z - bmin.z) * inv).ceil().max(0.0) as u32).min(vol.dims[2] - 1);
    if min_x > max_x || min_y > max_y || min_z > max_z {
        return None;
    }
    Some(([min_x, min_y, min_z], [max_x, max_y, max_z]))
}

/// Strictly iterative 6-neighbor BFS connected-component splitting.
///
/// Detaches all unanchored clusters from `vol`, records removed voxels into `sparse_overrides`,
/// tracks modified bricks in `dirty_bricks`, and classifies each cluster as either a
/// `DebrisIsland` (if `voxel_count > micro_debris_threshold` and within `max_spawned_islands`)
/// or `MicroDebrisSpec` fragments.
pub fn extract_disconnected_islands(
    vol: &mut VoxelVolume,
    sparse_overrides: &mut BTreeMap<u32, u8>,
    blast_origin: Vec3,
    blast_impulse: f32,
    micro_debris_threshold: usize,
    max_spawned_islands: usize,
    dirty_bricks: &mut BTreeSet<BrickCoord>,
) -> (Vec<DebrisIsland>, Vec<MicroDebrisSpec>) {
    extract_disconnected_islands_ex(
        vol,
        sparse_overrides,
        blast_origin,
        blast_impulse,
        micro_debris_threshold,
        max_spawned_islands,
        dirty_bricks,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn extract_disconnected_islands_ex(
    vol: &mut VoxelVolume,
    sparse_overrides: &mut BTreeMap<u32, u8>,
    blast_origin: Vec3,
    blast_impulse: f32,
    micro_debris_threshold: usize,
    max_spawned_islands: usize,
    dirty_bricks: &mut BTreeSet<BrickCoord>,
    allow_voronoi_split: bool,
) -> (Vec<DebrisIsland>, Vec<MicroDebrisSpec>) {
    let total = vol.total_cells();
    if total == 0 || vol.solid_count() == 0 {
        return (Vec::new(), Vec::new());
    }

    let safe_origin = if blast_origin.is_finite() {
        blast_origin
    } else {
        Vec3::ZERO
    };
    let safe_impulse = if blast_impulse.is_finite() && blast_impulse > 0.0 {
        blast_impulse.clamp(0.0, 100.0)
    } else {
        1.5
    };

    let dx = vol.dims[0];
    let dy = vol.dims[1];
    let dz = vol.dims[2];

    const NO_BRICK: u32 = u32::MAX;

    let mut detached_components: Vec<Vec<([u32; 3], VoxelMaterialId, bool)>> = Vec::new();

    {
        // Collect ONLY populated in-bounds bricks in deterministic `(bz, by, bx)` order!
        let mut pop_bricks: Vec<((u8, u8, u8), &SparseVoxelBrick)> = vol
            .bricks
            .iter()
            .filter(|&(&(bx, by, bz), b)| {
                b.solid_count > 0
                    && b.data.len() >= SparseVoxelBrick::LEN
                    && (bx as u32) * BRICK_SIZE < dx
                    && (by as u32) * BRICK_SIZE < dy
                    && (bz as u32) * BRICK_SIZE < dz
            })
            .map(|(&k, b)| (k, b))
            .collect();
        if pop_bricks.is_empty() {
            return (Vec::new(), Vec::new());
        }
        pop_bricks.sort_unstable_by_key(|&((bx, by, bz), _)| (bz, by, bx));

        let num_bricks = pop_bricks.len();
        let use_dense_lookup = dx <= 128 && dy <= 128 && dz <= 128;
        let mut dense_lookup = [NO_BRICK; 4096];
        let mut sparse_lookup: BTreeMap<(u8, u8, u8), u32> = BTreeMap::new();
        let mut max_l: Vec<[u8; 3]> = Vec::with_capacity(num_bricks);

        for (bi, &((bx, by, bz), _)) in pop_bricks.iter().enumerate() {
            if use_dense_lookup {
                let slot = (bx as usize) | ((by as usize) << 4) | ((bz as usize) << 8);
                dense_lookup[slot] = bi as u32;
            } else {
                sparse_lookup.insert((bx, by, bz), bi as u32);
            }
            max_l.push([
                (dx - (bx as u32) * BRICK_SIZE).min(BRICK_SIZE) as u8,
                (dy - (by as u32) * BRICK_SIZE).min(BRICK_SIZE) as u8,
                (dz - (bz as u32) * BRICK_SIZE).min(BRICK_SIZE) as u8,
            ]);
        }

        let lookup_brick = |key: (u8, u8, u8)| -> u32 {
            if use_dense_lookup {
                if key.0 < 16 && key.1 < 16 && key.2 < 16 {
                    dense_lookup[(key.0 as usize) | ((key.1 as usize) << 4) | ((key.2 as usize) << 8)]
                } else {
                    NO_BRICK
                }
            } else {
                sparse_lookup.get(&key).copied().unwrap_or(NO_BRICK)
            }
        };

        // Precompute 6-neighbor brick indices (`[-x, +x, -y, +y, -z, +z]`) for O(1) cross-brick BFS!
        let mut nbrs: Vec<[u32; 6]> = Vec::with_capacity(num_bricks);
        for &((bx, by, bz), _) in &pop_bricks {
            nbrs.push([
                if bx > 0 { lookup_brick((bx - 1, by, bz)) } else { NO_BRICK },
                if bx < u8::MAX { lookup_brick((bx + 1, by, bz)) } else { NO_BRICK },
                if by > 0 { lookup_brick((bx, by - 1, bz)) } else { NO_BRICK },
                if by < u8::MAX { lookup_brick((bx, by + 1, bz)) } else { NO_BRICK },
                if bz > 0 { lookup_brick((bx, by, bz - 1)) } else { NO_BRICK },
                if bz < u8::MAX { lookup_brick((bx, by, bz + 1)) } else { NO_BRICK },
            ]);
        }

        // Per-brick 512-bit visited bitset (64B per populated brick instead of 2MB dense bool Vec!).
        let mut visited: Vec<[u64; 8]> = vec![[0u64; 8]; num_bricks];
        // Compact packed queue entry: `(brick_idx << 9) | local_idx`.
        let mut queue: VecDeque<u32> = VecDeque::new();

        #[inline]
        fn push_nbr(
            nbi: u32,
            nli: usize,
            pop_bricks: &[((u8, u8, u8), &SparseVoxelBrick)],
            visited: &mut [[u64; 8]],
            queue: &mut VecDeque<u32>,
        ) {
            if nbi == NO_BRICK {
                return;
            }
            let nbi_u = nbi as usize;
            let word = nli >> 6;
            let bit = 1u64 << (nli & 63);
            if (visited[nbi_u][word] & bit) == 0
                && pop_bricks[nbi_u].1.data[nli] != EMPTY_MATERIAL_ID
            {
                visited[nbi_u][word] |= bit;
                queue.push_back((nbi << 9) | (nli as u32));
            }
        }

        #[inline]
        fn expand_neighbors(
            bi: usize,
            li: usize,
            pop_bricks: &[((u8, u8, u8), &SparseVoxelBrick)],
            max_l: &[[u8; 3]],
            nbrs: &[[u32; 6]],
            visited: &mut [[u64; 8]],
            queue: &mut VecDeque<u32>,
        ) {
            let lx = li & 7;
            let ly = (li >> 3) & 7;
            let lz = (li >> 6) & 7;
            let ml = max_l[bi];
            let nb = nbrs[bi];
            let bi_u32 = bi as u32;

            // -X
            if lx > 0 {
                push_nbr(bi_u32, li - 1, pop_bricks, visited, queue);
            } else {
                push_nbr(nb[0], li + 7, pop_bricks, visited, queue);
            }
            // +X
            if lx + 1 < ml[0] as usize {
                push_nbr(bi_u32, li + 1, pop_bricks, visited, queue);
            } else if lx == 7 {
                push_nbr(nb[1], li - 7, pop_bricks, visited, queue);
            }
            // -Y
            if ly > 0 {
                push_nbr(bi_u32, li - 8, pop_bricks, visited, queue);
            } else {
                push_nbr(nb[2], li + 56, pop_bricks, visited, queue);
            }
            // +Y
            if ly + 1 < ml[1] as usize {
                push_nbr(bi_u32, li + 8, pop_bricks, visited, queue);
            } else if ly == 7 {
                push_nbr(nb[3], li - 56, pop_bricks, visited, queue);
            }
            // -Z
            if lz > 0 {
                push_nbr(bi_u32, li - 64, pop_bricks, visited, queue);
            } else {
                push_nbr(nb[4], li + 448, pop_bricks, visited, queue);
            }
            // +Z
            if lz + 1 < ml[2] as usize {
                push_nbr(bi_u32, li + 64, pop_bricks, visited, queue);
            } else if lz == 7 {
                push_nbr(nb[5], li - 448, pop_bricks, visited, queue);
            }
        }

        let collect_remaining = |pop_bricks: &[((u8, u8, u8), &SparseVoxelBrick)],
                                 max_l: &[[u8; 3]],
                                 nbrs: &[[u32; 6]],
                                 visited: &mut [[u64; 8]],
                                 queue: &mut VecDeque<u32>,
                                 out: &mut Vec<Vec<([u32; 3], VoxelMaterialId, bool)>>| {
            for (start_bi, &(_, start_brick)) in pop_bricks.iter().enumerate() {
                let ml = max_l[start_bi];
                for lz in 0..(ml[2] as usize) {
                    let z_base = lz << 6;
                    for ly in 0..(ml[1] as usize) {
                        let yz_base = z_base + (ly << 3);
                        for lx in 0..(ml[0] as usize) {
                            let li = yz_base + lx;
                            let word = li >> 6;
                            let bit = 1u64 << (li & 63);
                            if (visited[start_bi][word] & bit) != 0
                                || start_brick.data[li] == EMPTY_MATERIAL_ID
                            {
                                continue;
                            }
                            visited[start_bi][word] |= bit;
                            queue.push_back(((start_bi as u32) << 9) | (li as u32));
                            let mut comp = Vec::new();
                            while let Some(packed) = queue.pop_front() {
                                let bi = (packed >> 9) as usize;
                                let cur_li = (packed & 511) as usize;
                                let (cbx, cby, cbz) = pop_bricks[bi].0;
                                let brick = pop_bricks[bi].1;
                                comp.push((
                                    [
                                        (cbx as u32) * BRICK_SIZE + (cur_li & 7) as u32,
                                        (cby as u32) * BRICK_SIZE + ((cur_li >> 3) & 7) as u32,
                                        (cbz as u32) * BRICK_SIZE + ((cur_li >> 6) & 7) as u32,
                                    ],
                                    brick.data[cur_li],
                                    brick.is_damaged(cur_li),
                                ));
                                expand_neighbors(
                                    bi,
                                    cur_li,
                                    pop_bricks,
                                    max_l,
                                    nbrs,
                                    visited,
                                    queue,
                                );
                            }
                            if !comp.is_empty() {
                                out.push(comp);
                            }
                        }
                    }
                }
            }
        };

        match &vol.anchor_policy {
            AnchorPolicy::BottomLayer => {
                for (bi, &((_, by, _), brick)) in pop_bricks.iter().enumerate() {
                    if by != 0 {
                        continue;
                    }
                    let ml = max_l[bi];
                    for lz in 0..(ml[2] as usize) {
                        let z_base = lz << 6;
                        for lx in 0..(ml[0] as usize) {
                            let li = z_base + lx; // ly == 0
                            if brick.data[li] != EMPTY_MATERIAL_ID {
                                let word = li >> 6;
                                let bit = 1u64 << (li & 63);
                                if (visited[bi][word] & bit) == 0 {
                                    visited[bi][word] |= bit;
                                    queue.push_back(((bi as u32) << 9) | (li as u32));
                                }
                            }
                        }
                    }
                }
                while let Some(packed) = queue.pop_front() {
                    expand_neighbors(
                        (packed >> 9) as usize,
                        (packed & 511) as usize,
                        &pop_bricks,
                        &max_l,
                        &nbrs,
                        &mut visited,
                        &mut queue,
                    );
                }
                collect_remaining(
                    &pop_bricks,
                    &max_l,
                    &nbrs,
                    &mut visited,
                    &mut queue,
                    &mut detached_components,
                );
            }
            AnchorPolicy::ExplicitCoords { coords } => {
                for &[x, y, z] in coords {
                    if !vol.in_bounds(x, y, z) {
                        continue;
                    }
                    let key = (
                        (x / BRICK_SIZE) as u8,
                        (y / BRICK_SIZE) as u8,
                        (z / BRICK_SIZE) as u8,
                    );
                    let bi_u32 = lookup_brick(key);
                    if bi_u32 == NO_BRICK {
                        continue;
                    }
                    let bi = bi_u32 as usize;
                    let li = SparseVoxelBrick::local_idx(x, y, z);
                    if pop_bricks[bi].1.data[li] != EMPTY_MATERIAL_ID {
                        let word = li >> 6;
                        let bit = 1u64 << (li & 63);
                        if (visited[bi][word] & bit) == 0 {
                            visited[bi][word] |= bit;
                            queue.push_back((bi_u32 << 9) | (li as u32));
                        }
                    }
                }
                while let Some(packed) = queue.pop_front() {
                    expand_neighbors(
                        (packed >> 9) as usize,
                        (packed & 511) as usize,
                        &pop_bricks,
                        &max_l,
                        &nbrs,
                        &mut visited,
                        &mut queue,
                    );
                }
                collect_remaining(
                    &pop_bricks,
                    &max_l,
                    &nbrs,
                    &mut visited,
                    &mut queue,
                    &mut detached_components,
                );
            }
            AnchorPolicy::NoneFreeFloating => {
                let mut all_components: Vec<Vec<([u32; 3], VoxelMaterialId, bool)>> = Vec::new();
                collect_remaining(
                    &pop_bricks,
                    &max_l,
                    &nbrs,
                    &mut visited,
                    &mut queue,
                    &mut all_components,
                );
                if all_components.len() <= 1 {
                    return (Vec::new(), Vec::new());
                }
                // Keep the largest component on the parent (tie-broken deterministically by first encounter).
                let mut primary_idx = 0usize;
                for (i, c) in all_components.iter().enumerate().skip(1) {
                    if c.len() > all_components[primary_idx].len() {
                        primary_idx = i;
                    }
                }
                for (i, c) in all_components.into_iter().enumerate() {
                    if i != primary_idx {
                        detached_components.push(c);
                    }
                }
            }
        }
    }

    if detached_components.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Largest disconnected clusters first so `max_spawned_islands` prioritizes major chunks.
    detached_components.sort_by_key(|b| std::cmp::Reverse(b.len()));

    let mut islands = Vec::new();
    let mut micro_debris = Vec::new();
    let vs = vol.voxel_size;

    for cells_meta in detached_components {
        if cells_meta.is_empty() {
            continue;
        }

        // Remove all cluster voxels from parent volume.
        for &([x, y, z], _, _) in &cells_meta {
            if let Some(idx) = vol.linear_index(x, y, z) {
                vol.set_id(x, y, z, EMPTY_MATERIAL_ID);
                sparse_overrides.insert(idx as u32, EMPTY_MATERIAL_ID);
                mark_dirty_bricks_for_voxel(vol.dims, x, y, z, dirty_bricks);
            }
        }

        // Voronoi multi-chunk fracture for large detached structures under blast impact
        // so towers/walls shatter into 2..=4 jagged tumbling chunks instead of lifting as 1 block!
        let remaining_island_budget = max_spawned_islands.saturating_sub(islands.len());
        let sub_clusters: Vec<Vec<([u32; 3], VoxelMaterialId, bool)>> =
            if allow_voronoi_split
                && cells_meta.len() >= VORONOI_SPLIT_MIN_VOXELS
                && remaining_island_budget >= 2
                && safe_impulse >= 2.2
            {
                let target_chunks = if cells_meta.len() >= 300 {
                    remaining_island_budget.min(4)
                } else {
                    remaining_island_budget.min(3)
                };
                split_component_voronoi(
                    cells_meta,
                    vol,
                    safe_origin,
                    target_chunks,
                    micro_debris_threshold.max(12),
                )
            } else {
                vec![cells_meta]
            };

        for (sub_idx, sub_cells) in sub_clusters.into_iter().enumerate() {
            if sub_cells.is_empty() {
                continue;
            }
            if sub_cells.len() <= micro_debris_threshold || islands.len() >= max_spawned_islands {
                let step = (sub_cells.len() / MAX_MICRO_DEBRIS_PER_CLUSTER).max(1);
                for (i, &([x, y, z], mat_id, damaged)) in sub_cells.iter().enumerate() {
                    if i % step != 0 {
                        continue;
                    }
                    let p = vol.voxel_center_local(x, y, z);
                    let delta = p - safe_origin;
                    let dir = if delta.length_squared() > 1e-6 {
                        delta.normalize()
                    } else {
                        Vec3::Y
                    };
                    let jitter = Vec3::new(
                        hash_coords_f32(x, y, z, 11),
                        hash_coords_f32(x, y, z, 23).abs(),
                        hash_coords_f32(x, y, z, 37),
                    ) * 0.85;
                    let speed = (safe_impulse * 1.35 / (1.0 + delta.length())).clamp(1.0, 11.5);
                    let vel = dir * speed + Vec3::Y * (0.45 * speed).min(4.0) + jitter;
                    let def = vol.palette.resolve(mat_id);
                    micro_debris.push(MicroDebrisSpec {
                        local_pos: p.to_array(),
                        vel: vel.to_array(),
                        color: if damaged { def.inner_color } else { def.color },
                        ramp_id: def.ramp_id,
                        size: vs * 0.92,
                    });
                }
            } else {
                let mut min_x = u32::MAX;
                let mut min_y = u32::MAX;
                let mut min_z = u32::MAX;
                let mut max_x = 0u32;
                let mut max_y = 0u32;
                let mut max_z = 0u32;
                for &([x, y, z], _, _) in &sub_cells {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    min_z = min_z.min(z);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    max_z = max_z.max(z);
                }

                let cdx = max_x - min_x + 1;
                let cdy = max_y - min_y + 1;
                let cdz = max_z - min_z + 1;

                let mut island_vol =
                    VoxelVolume::new_empty([cdx, cdy, cdz], vs, AnchorPolicy::NoneFreeFloating);
                let mut used_ids = [false; 256];
                for &([x, y, z], mat_id, damaged) in &sub_cells {
                    let lx = x - min_x;
                    let ly = y - min_y;
                    let lz = z - min_z;
                    island_vol.set_id(lx, ly, lz, mat_id);
                    used_ids[mat_id as usize] = true;
                    if damaged {
                        island_vol.set_exposed_damage(lx, ly, lz, true);
                    }
                }
                island_vol.palette = vol.palette.compact_for_used_ids(&used_ids);

                // Exact local-space offset so `island_vol.voxel_center_local(lx, ly, lz) + local_offset == parent.voxel_center_local(x, y, z)`.
                let local_offset = Vec3::new(
                    (min_x as f32 + 0.5 * cdx as f32 - 0.5 * vol.dims[0] as f32) * vs,
                    (min_y as f32) * vs,
                    (min_z as f32 + 0.5 * cdz as f32 - 0.5 * vol.dims[2] as f32) * vs,
                );

                let (mass, com_child) = island_vol.compute_mass_and_com();
                let com_parent = local_offset + com_child;
                let delta = com_parent - safe_origin;
                let dist = delta.length().max(vs);
                // Weighty toppling impulse: spread chunks horizontally & tumble rather than sky-launching!
                let horiz = Vec3::new(delta.x, 0.0, delta.z);
                let horiz_dir = if horiz.length_squared() > 1e-5 {
                    horiz.normalize()
                } else {
                    let a = (sub_idx as f32) * 2.1 + 0.4;
                    Vec3::new(a.cos(), 0.0, a.sin())
                };
                let speed =
                    (safe_impulse * 0.72 / (mass.max(0.4).sqrt() * (1.0 + dist * 0.45))).clamp(0.45, 5.2);
                let up_pop = (0.28 + speed * 0.24).clamp(0.25, 1.55);
                let linear_vel = horiz_dir * (speed * 1.15) + Vec3::Y * up_pop;

                // Strong horizontal-axis toppling torque produces natural rolling/tipping collapse!
                let tip_axis = Vec3::Y.cross(horiz_dir).normalize_or_zero();
                let spin_mag = (1.45 + speed * 0.65).clamp(1.2, 4.6);
                let yaw_spin = if (sub_idx & 1) == 0 { 0.65 } else { -0.65 };
                let angular_vel = if tip_axis.length_squared() > 1e-4 {
                    tip_axis * spin_mag + Vec3::Y * yaw_spin
                } else {
                    Vec3::new(1.6, yaw_spin, -1.2)
                };

                islands.push(DebrisIsland {
                    volume: island_vol,
                    local_offset,
                    mass,
                    linear_vel,
                    angular_vel,
                    voxel_count: sub_cells.len(),
                });
            }
        }
    }

    (islands, micro_debris)
}

impl DestructibleVoxelComp {
    /// Carve a spherical crater in local space gated by per-material hardness, trigger any
    /// detonated `Explosive` voxels, and split off disconnected islands / micro-debris.
    pub fn carve_sphere(&mut self, local_center: Vec3, radius: f32, power: f32) -> BlastResult {
        if !local_center.is_finite()
            || !radius.is_finite()
            || !power.is_finite()
            || radius <= 0.0
            || power <= 0.0
        {
            return BlastResult::default();
        }
        let radius = radius.min(64.0);
        let power = power.min(1000.0);

        let micro_thresh = self.micro_debris_threshold;
        let max_islands = self.max_spawned_islands;

        self.ensure_volume();
        let vol = std::sync::Arc::make_mut(self.cached_volume.as_mut().unwrap());

        let mut dirty = BTreeSet::new();
        let mut removed_count = 0usize;
        let mut explosive_triggers: Vec<(Vec3, f32, f32)> = Vec::new();
        let mut secondary_explosions = Vec::new();
        let mut removed_samples: Vec<([u32; 3], Vec3, VoxelMaterialId)> = Vec::new();
        let mut mat_counts = [0usize; 256];

        if let Some((min_v, max_v)) = sphere_voxel_aabb(vol, local_center, radius) {
            for z in min_v[2]..=max_v[2] {
                for y in min_v[1]..=max_v[1] {
                    for x in min_v[0]..=max_v[0] {
                        let mat_id = vol.get_id(x, y, z);
                        if mat_id == EMPTY_MATERIAL_ID {
                            continue;
                        }
                        let p = vol.voxel_center_local(x, y, z);
                        let dist = p.distance(local_center);
                        if dist > radius {
                            continue;
                        }
                        let def = vol.palette.resolve(mat_id);
                        let falloff = 1.0 - 0.25 * (dist / radius).clamp(0.0, 1.0);
                        let effective_power = power * falloff;
                        if effective_power < def.hardness {
                            continue;
                        }
                        if let Some(removed_id) = remove_voxel_and_mark(
                            vol,
                            &mut self.sparse_overrides,
                            &mut dirty,
                            x,
                            y,
                            z,
                        ) {
                            removed_count += 1;
                            mat_counts[removed_id as usize] += 1;
                            if removed_samples.len() < 1024 {
                                removed_samples.push(([x, y, z], p, removed_id));
                            }
                            if def.explosive_radius > 0.0 {
                                explosive_triggers.push((p, def.explosive_radius, def.explosive_power));
                            }
                        }
                    }
                }
            }
        }

        propagate_explosive_chain(
            vol,
            &mut self.sparse_overrides,
            &mut dirty,
            explosive_triggers,
            &mut removed_count,
            &mut secondary_explosions,
            &mut removed_samples,
            &mut mat_counts,
        );

        let blast_debris = build_removed_micro_debris(
            &removed_samples,
            &vol.palette,
            local_center,
            power,
            vol.voxel_size,
            MAX_BLAST_MICRO_DEBRIS,
        );
        let (primary_material_id, primary_material) = dominant_material(&mat_counts, &vol.palette);

        let (detached_islands, micro_debris) = if removed_count > 0 {
            extract_disconnected_islands_ex(
                vol,
                &mut self.sparse_overrides,
                local_center,
                power * 1.6,
                micro_thresh,
                max_islands,
                &mut dirty,
                radius >= 0.85 && power >= 3.5,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if removed_count > 0 {
            self.cached_fingerprint = self.compute_fingerprint();
        }

        BlastResult {
            removed_count,
            secondary_explosions,
            dirty_bricks: dirty.into_iter().collect(),
            micro_debris,
            detached_islands,
            blast_debris,
            primary_material,
            primary_material_id,
        }
    }

    /// Carve an axis-aligned box in local space gated by per-material hardness, triggering
    /// explosive chain reactions and connected-component splitting.
    pub fn carve_box(&mut self, local_min: Vec3, local_max: Vec3, power: f32) -> BlastResult {
        if !local_min.is_finite()
            || !local_max.is_finite()
            || !power.is_finite()
            || power <= 0.0
        {
            return BlastResult::default();
        }
        let bmin_req = local_min.min(local_max);
        let bmax_req = local_min.max(local_max);
        let center = (bmin_req + bmax_req) * 0.5;
        let power = power.min(1000.0);

        let micro_thresh = self.micro_debris_threshold;
        let max_islands = self.max_spawned_islands;

        self.ensure_volume();
        let vol = std::sync::Arc::make_mut(self.cached_volume.as_mut().unwrap());

        let (v_min, v_max) = vol.local_bounds();
        if vol.dims[0] == 0
            || vol.dims[1] == 0
            || vol.dims[2] == 0
            || bmax_req.x < v_min.x
            || bmin_req.x > v_max.x
            || bmax_req.y < v_min.y
            || bmin_req.y > v_max.y
            || bmax_req.z < v_min.z
            || bmin_req.z > v_max.z
        {
            return BlastResult::default();
        }

        let inv = 1.0 / vol.voxel_size;
        let min_x = ((bmin_req.x - v_min.x) * inv).floor().max(0.0) as u32;
        let min_y = ((bmin_req.y - v_min.y) * inv).floor().max(0.0) as u32;
        let min_z = ((bmin_req.z - v_min.z) * inv).floor().max(0.0) as u32;
        let max_x = (((bmax_req.x - v_min.x) * inv).ceil().max(0.0) as u32).min(vol.dims[0] - 1);
        let max_y = (((bmax_req.y - v_min.y) * inv).ceil().max(0.0) as u32).min(vol.dims[1] - 1);
        let max_z = (((bmax_req.z - v_min.z) * inv).ceil().max(0.0) as u32).min(vol.dims[2] - 1);

        let mut dirty = BTreeSet::new();
        let mut removed_count = 0usize;
        let mut explosive_triggers: Vec<(Vec3, f32, f32)> = Vec::new();
        let mut secondary_explosions = Vec::new();
        let mut removed_samples: Vec<([u32; 3], Vec3, VoxelMaterialId)> = Vec::new();
        let mut mat_counts = [0usize; 256];

        for z in min_z..=max_z {
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let mat_id = vol.get_id(x, y, z);
                    if mat_id == EMPTY_MATERIAL_ID {
                        continue;
                    }
                    let def = vol.palette.resolve(mat_id);
                    if power < def.hardness {
                        continue;
                    }
                    let p = vol.voxel_center_local(x, y, z);
                    if p.x < bmin_req.x
                        || p.x > bmax_req.x
                        || p.y < bmin_req.y
                        || p.y > bmax_req.y
                        || p.z < bmin_req.z
                        || p.z > bmax_req.z
                    {
                        continue;
                    }
                    if let Some(removed_id) = remove_voxel_and_mark(
                        vol,
                        &mut self.sparse_overrides,
                        &mut dirty,
                        x,
                        y,
                        z,
                    ) {
                        removed_count += 1;
                        mat_counts[removed_id as usize] += 1;
                        if removed_samples.len() < 1024 {
                            removed_samples.push(([x, y, z], p, removed_id));
                        }
                        if def.explosive_radius > 0.0 {
                            explosive_triggers.push((p, def.explosive_radius, def.explosive_power));
                        }
                    }
                }
            }
        }

        propagate_explosive_chain(
            vol,
            &mut self.sparse_overrides,
            &mut dirty,
            explosive_triggers,
            &mut removed_count,
            &mut secondary_explosions,
            &mut removed_samples,
            &mut mat_counts,
        );

        let blast_debris = build_removed_micro_debris(
            &removed_samples,
            &vol.palette,
            center,
            power,
            vol.voxel_size,
            MAX_BLAST_MICRO_DEBRIS,
        );
        let (primary_material_id, primary_material) = dominant_material(&mat_counts, &vol.palette);

        let (detached_islands, micro_debris) = if removed_count > 0 {
            extract_disconnected_islands(
                vol,
                &mut self.sparse_overrides,
                center,
                power * 1.4,
                micro_thresh,
                max_islands,
                &mut dirty,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if removed_count > 0 {
            self.cached_fingerprint = self.compute_fingerprint();
        }

        BlastResult {
            removed_count,
            secondary_explosions,
            dirty_bricks: dirty.into_iter().collect(),
            micro_debris,
            detached_islands,
            blast_debris,
            primary_material,
            primary_material_id,
        }
    }

    /// Burn flammable voxels (`flammability > 0.3`, e.g. `Wood`, `Explosive`) within a local sphere,
    /// triggering secondary detonations on `Explosive` voxels and collapsing unsupported pieces.
    pub fn burn_flammable_sphere(
        &mut self,
        local_center: Vec3,
        radius: f32,
        burn_intensity: f32,
    ) -> BlastResult {
        if !local_center.is_finite()
            || !radius.is_finite()
            || !burn_intensity.is_finite()
            || radius <= 0.0
            || burn_intensity <= 0.0
        {
            return BlastResult::default();
        }
        let radius = radius.min(64.0);
        let intensity = burn_intensity.min(100.0);

        let micro_thresh = self.micro_debris_threshold;
        let max_islands = self.max_spawned_islands;

        self.ensure_volume();
        let vol = std::sync::Arc::make_mut(self.cached_volume.as_mut().unwrap());

        let mut dirty = BTreeSet::new();
        let mut removed_count = 0usize;
        let mut explosive_triggers: Vec<(Vec3, f32, f32)> = Vec::new();
        let mut secondary_explosions = Vec::new();
        let mut removed_samples: Vec<([u32; 3], Vec3, VoxelMaterialId)> = Vec::new();
        let mut mat_counts = [0usize; 256];

        if let Some((min_v, max_v)) = sphere_voxel_aabb(vol, local_center, radius) {
            let r2 = radius * radius;
            for z in min_v[2]..=max_v[2] {
                for y in min_v[1]..=max_v[1] {
                    for x in min_v[0]..=max_v[0] {
                        let mat_id = vol.get_id(x, y, z);
                        if mat_id == EMPTY_MATERIAL_ID {
                            continue;
                        }
                        let p = vol.voxel_center_local(x, y, z);
                        if p.distance_squared(local_center) > r2 {
                            continue;
                        }
                        let def = vol.palette.resolve(mat_id);
                        if def.flammability <= 0.3 || intensity * def.flammability < 0.25 {
                            continue;
                        }
                        if let Some(removed_id) = remove_voxel_and_mark(
                            vol,
                            &mut self.sparse_overrides,
                            &mut dirty,
                            x,
                            y,
                            z,
                        ) {
                            removed_count += 1;
                            mat_counts[removed_id as usize] += 1;
                            if removed_samples.len() < 1024 {
                                removed_samples.push(([x, y, z], p, removed_id));
                            }
                            if def.explosive_radius > 0.0 {
                                explosive_triggers.push((p, def.explosive_radius, def.explosive_power));
                            }
                        }
                    }
                }
            }
        }

        propagate_explosive_chain(
            vol,
            &mut self.sparse_overrides,
            &mut dirty,
            explosive_triggers,
            &mut removed_count,
            &mut secondary_explosions,
            &mut removed_samples,
            &mut mat_counts,
        );

        let collapse_impulse = if secondary_explosions.is_empty() {
            1.2
        } else {
            6.5
        };

        let blast_debris = build_removed_micro_debris(
            &removed_samples,
            &vol.palette,
            local_center,
            collapse_impulse,
            vol.voxel_size,
            if secondary_explosions.is_empty() { 16 } else { MAX_BLAST_MICRO_DEBRIS },
        );
        let (primary_material_id, primary_material) = dominant_material(&mat_counts, &vol.palette);

        let (detached_islands, micro_debris) = if removed_count > 0 {
            extract_disconnected_islands(
                vol,
                &mut self.sparse_overrides,
                local_center,
                collapse_impulse,
                micro_thresh,
                max_islands,
                &mut dirty,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if removed_count > 0 {
            self.cached_fingerprint = self.compute_fingerprint();
        }

        BlastResult {
            removed_count,
            secondary_explosions,
            dirty_bricks: dirty.into_iter().collect(),
            micro_debris,
            detached_islands,
            blast_debris,
            primary_material,
            primary_material_id,
        }
    }

    /// Melt meltable voxels (`def.meltable`, e.g. `Ice` or custom wax/ice slots) within a local sphere
    /// and split any unsupported chunks.
    pub fn melt_ice_sphere(&mut self, local_center: Vec3, radius: f32) -> BlastResult {
        if !local_center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return BlastResult::default();
        }
        let radius = radius.min(64.0);
        let micro_thresh = self.micro_debris_threshold;
        let max_islands = self.max_spawned_islands;

        self.ensure_volume();
        let vol = std::sync::Arc::make_mut(self.cached_volume.as_mut().unwrap());

        let mut dirty = BTreeSet::new();
        let mut removed_count = 0usize;
        let mut mat_counts = [0usize; 256];

        if let Some((min_v, max_v)) = sphere_voxel_aabb(vol, local_center, radius) {
            let r2 = radius * radius;
            for z in min_v[2]..=max_v[2] {
                for y in min_v[1]..=max_v[1] {
                    for x in min_v[0]..=max_v[0] {
                        let mat_id = vol.get_id(x, y, z);
                        if mat_id == EMPTY_MATERIAL_ID || !vol.palette.is_slot_meltable(mat_id) {
                            continue;
                        }
                        let p = vol.voxel_center_local(x, y, z);
                        if p.distance_squared(local_center) > r2 {
                            continue;
                        }
                        if let Some(removed_id) = remove_voxel_and_mark(
                            vol,
                            &mut self.sparse_overrides,
                            &mut dirty,
                            x,
                            y,
                            z,
                        ) {
                            removed_count += 1;
                            mat_counts[removed_id as usize] += 1;
                        }
                    }
                }
            }
        }

        let (primary_material_id, primary_material) = dominant_material(&mat_counts, &vol.palette);

        let (detached_islands, micro_debris) = if removed_count > 0 {
            extract_disconnected_islands(
                vol,
                &mut self.sparse_overrides,
                local_center,
                0.9,
                micro_thresh,
                max_islands,
                &mut dirty,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if removed_count > 0 {
            self.cached_fingerprint = self.compute_fingerprint();
        }

        BlastResult {
            removed_count,
            secondary_explosions: Vec::new(),
            dirty_bricks: dirty.into_iter().collect(),
            micro_debris,
            detached_islands,
            blast_debris: Vec::new(),
            primary_material,
            primary_material_id,
        }
    }

    /// Batch-burn flammable spheres and optionally melt meltable (ice/wax) spheres in one pass,
    /// running explosive chains, connected-component splitting (`extract_disconnected_islands`),
    /// and `compute_fingerprint()` ONCE instead of once per sphere!
    ///
    /// Each entry in `spheres` is `(local_center, radius, burn_intensity, allow_melt)`.
    pub fn burn_and_melt_batch(&mut self, spheres: &[(Vec3, f32, f32, bool)]) -> BlastResult {
        if spheres.is_empty() {
            return BlastResult::default();
        }
        let micro_thresh = self.micro_debris_threshold;
        let max_islands = self.max_spawned_islands;

        self.ensure_volume();
        let vol = std::sync::Arc::make_mut(self.cached_volume.as_mut().unwrap());

        let any_melt_req = spheres.iter().any(|s| s.3);
        let has_flam = vol.has_flammable();
        let has_melt = any_melt_req && vol.has_meltable();
        if !has_flam && !has_melt {
            return BlastResult::default();
        }

        // Precompute per-slot traits once for O(1) inner-loop checks.
        let mut slot_flam = [0.0f32; 256];
        let mut slot_melt = [false; 256];
        let mut slot_expl = [(0.0f32, 0.0f32); 256];
        let used = vol.used_material_ids();
        for id in 1u8..=u8::MAX {
            if used[id as usize] {
                let def = vol.palette.resolve(id);
                slot_flam[id as usize] = def.flammability;
                slot_melt[id as usize] = def.meltable;
                slot_expl[id as usize] = (def.explosive_radius, def.explosive_power);
            }
        }

        let mut dirty = BTreeSet::new();
        let mut removed_count = 0usize;
        let mut explosive_triggers: Vec<(Vec3, f32, f32)> = Vec::new();
        let mut secondary_explosions = Vec::new();
        let mut removed_samples: Vec<([u32; 3], Vec3, VoxelMaterialId)> = Vec::new();
        let mut mat_counts = [0usize; 256];
        let mut removed_centroid_sum = Vec3::ZERO;
        let mut any_burned = false;

        for &(local_center, raw_radius, raw_intensity, allow_melt) in spheres {
            if !local_center.is_finite() || !raw_radius.is_finite() || raw_radius <= 0.0 {
                continue;
            }
            let radius = raw_radius.min(64.0);
            let intensity = if raw_intensity.is_finite() && raw_intensity > 0.0 {
                raw_intensity.min(100.0)
            } else {
                0.0
            };
            let do_burn = has_flam && intensity > 0.0;
            let do_melt = has_melt && allow_melt;
            if !do_burn && !do_melt {
                continue;
            }
            let Some((min_v, max_v)) = sphere_voxel_aabb(vol, local_center, radius) else {
                continue;
            };
            let r2 = radius * radius;
            for z in min_v[2]..=max_v[2] {
                for y in min_v[1]..=max_v[1] {
                    for x in min_v[0]..=max_v[0] {
                        let mat_id = vol.get_id(x, y, z);
                        if mat_id == EMPTY_MATERIAL_ID {
                            continue;
                        }
                        let flam = slot_flam[mat_id as usize];
                        let burns = do_burn && flam > 0.3 && intensity * flam >= 0.25;
                        let melts = do_melt && slot_melt[mat_id as usize];
                        if !burns && !melts {
                            continue;
                        }
                        let p = vol.voxel_center_local(x, y, z);
                        if p.distance_squared(local_center) > r2 {
                            continue;
                        }
                        if let Some(removed_id) = remove_voxel_and_mark(
                            vol,
                            &mut self.sparse_overrides,
                            &mut dirty,
                            x,
                            y,
                            z,
                        ) {
                            removed_count += 1;
                            removed_centroid_sum += p;
                            mat_counts[removed_id as usize] += 1;
                            if burns {
                                any_burned = true;
                                if removed_samples.len() < 1024 {
                                    removed_samples.push(([x, y, z], p, removed_id));
                                }
                                let (er, ep) = slot_expl[removed_id as usize];
                                if er > 0.0 {
                                    explosive_triggers.push((p, er, ep));
                                }
                            }
                        }
                    }
                }
            }
        }

        if removed_count == 0 {
            return BlastResult::default();
        }

        let blast_origin = removed_centroid_sum / (removed_count as f32);

        propagate_explosive_chain(
            vol,
            &mut self.sparse_overrides,
            &mut dirty,
            explosive_triggers,
            &mut removed_count,
            &mut secondary_explosions,
            &mut removed_samples,
            &mut mat_counts,
        );

        let collapse_impulse = if !secondary_explosions.is_empty() {
            6.5
        } else if any_burned {
            1.2
        } else {
            0.9
        };

        let blast_debris = if any_burned || !secondary_explosions.is_empty() {
            build_removed_micro_debris(
                &removed_samples,
                &vol.palette,
                blast_origin,
                collapse_impulse,
                vol.voxel_size,
                if secondary_explosions.is_empty() {
                    16
                } else {
                    MAX_BLAST_MICRO_DEBRIS
                },
            )
        } else {
            Vec::new()
        };
        let (primary_material_id, primary_material) = dominant_material(&mat_counts, &vol.palette);

        let (detached_islands, micro_debris) = extract_disconnected_islands(
            vol,
            &mut self.sparse_overrides,
            blast_origin,
            collapse_impulse,
            micro_thresh,
            max_islands,
            &mut dirty,
        );

        self.cached_fingerprint = self.compute_fingerprint();

        BlastResult {
            removed_count,
            secondary_explosions,
            dirty_bricks: dirty.into_iter().collect(),
            micro_debris,
            detached_islands,
            blast_debris,
            primary_material,
            primary_material_id,
        }
    }

    /// Clear all sparse damage overrides and restore the pristine structure.
    pub fn reset_damage(&mut self) {
        self.sparse_overrides.clear();
        self.reset_runtime_state();
        let _ = self.ensure_volume_mut();
    }
}
