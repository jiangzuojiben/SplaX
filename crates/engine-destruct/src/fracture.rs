use crate::palette::{EMPTY_MATERIAL_ID, VoxelMaterialId, VoxelPalette};
use crate::voxel::{
    AnchorPolicy, BRICK_SIZE, BrickCoord, DestructibleVoxelComp, NEIGHBORS_6, VoxelMaterialKind,
    VoxelVolume,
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

    let mut detached_components: Vec<Vec<[u32; 3]>> = Vec::new();
    let mut queue: VecDeque<[u32; 3]> = VecDeque::new();

    match vol.anchor_policy.clone() {
        AnchorPolicy::BottomLayer | AnchorPolicy::ExplicitCoords { .. } => {
            let mut anchored = vec![false; total];
            match &vol.anchor_policy {
                AnchorPolicy::BottomLayer => {
                    for z in 0..dz {
                        for x in 0..dx {
                            if vol.get(x, 0, z).is_solid()
                                && let Some(idx) = vol.linear_index(x, 0, z)
                                && !anchored[idx]
                            {
                                anchored[idx] = true;
                                queue.push_back([x, 0, z]);
                            }
                        }
                    }
                }
                AnchorPolicy::ExplicitCoords { coords } => {
                    for &[x, y, z] in coords {
                        if vol.get(x, y, z).is_solid()
                            && let Some(idx) = vol.linear_index(x, y, z)
                            && !anchored[idx]
                        {
                            anchored[idx] = true;
                            queue.push_back([x, y, z]);
                        }
                    }
                }
                AnchorPolicy::NoneFreeFloating => unreachable!(),
            }

            // Iterative 6-neighbor BFS marking every solid voxel connected to anchors.
            while let Some([cx, cy, cz]) = queue.pop_front() {
                for [ox, oy, oz] in NEIGHBORS_6 {
                    let nx = cx as i32 + ox;
                    let ny = cy as i32 + oy;
                    let nz = cz as i32 + oz;
                    if nx < 0 || ny < 0 || nz < 0 {
                        continue;
                    }
                    let (ux, uy, uz) = (nx as u32, ny as u32, nz as u32);
                    if !vol.in_bounds(ux, uy, uz) {
                        continue;
                    }
                    if let Some(nidx) = vol.linear_index(ux, uy, uz)
                        && !anchored[nidx]
                        && vol.get(ux, uy, uz).is_solid()
                    {
                        anchored[nidx] = true;
                        queue.push_back([ux, uy, uz]);
                    }
                }
            }

            // Collect each unanchored connected component via iterative 6-neighbor BFS.
            let mut visited = anchored;
            for z in 0..dz {
                for y in 0..dy {
                    for x in 0..dx {
                        let Some(start_idx) = vol.linear_index(x, y, z) else {
                            continue;
                        };
                        if visited[start_idx] || !vol.get(x, y, z).is_solid() {
                            continue;
                        }
                        visited[start_idx] = true;
                        queue.push_back([x, y, z]);
                        let mut comp = Vec::new();
                        while let Some([cx, cy, cz]) = queue.pop_front() {
                            comp.push([cx, cy, cz]);
                            for [ox, oy, oz] in NEIGHBORS_6 {
                                let nx = cx as i32 + ox;
                                let ny = cy as i32 + oy;
                                let nz = cz as i32 + oz;
                                if nx < 0 || ny < 0 || nz < 0 {
                                    continue;
                                }
                                let (ux, uy, uz) = (nx as u32, ny as u32, nz as u32);
                                if !vol.in_bounds(ux, uy, uz) {
                                    continue;
                                }
                                if let Some(nidx) = vol.linear_index(ux, uy, uz)
                                    && !visited[nidx]
                                    && vol.get(ux, uy, uz).is_solid()
                                {
                                    visited[nidx] = true;
                                    queue.push_back([ux, uy, uz]);
                                }
                            }
                        }
                        if !comp.is_empty() {
                            detached_components.push(comp);
                        }
                    }
                }
            }
        }
        AnchorPolicy::NoneFreeFloating => {
            let mut visited = vec![false; total];
            let mut all_components: Vec<Vec<[u32; 3]>> = Vec::new();
            for z in 0..dz {
                for y in 0..dy {
                    for x in 0..dx {
                        let Some(start_idx) = vol.linear_index(x, y, z) else {
                            continue;
                        };
                        if visited[start_idx] || !vol.get(x, y, z).is_solid() {
                            continue;
                        }
                        visited[start_idx] = true;
                        queue.push_back([x, y, z]);
                        let mut comp = Vec::new();
                        while let Some([cx, cy, cz]) = queue.pop_front() {
                            comp.push([cx, cy, cz]);
                            for [ox, oy, oz] in NEIGHBORS_6 {
                                let nx = cx as i32 + ox;
                                let ny = cy as i32 + oy;
                                let nz = cz as i32 + oz;
                                if nx < 0 || ny < 0 || nz < 0 {
                                    continue;
                                }
                                let (ux, uy, uz) = (nx as u32, ny as u32, nz as u32);
                                if !vol.in_bounds(ux, uy, uz) {
                                    continue;
                                }
                                if let Some(nidx) = vol.linear_index(ux, uy, uz)
                                    && !visited[nidx]
                                    && vol.get(ux, uy, uz).is_solid()
                                {
                                    visited[nidx] = true;
                                    queue.push_back([ux, uy, uz]);
                                }
                            }
                        }
                        if !comp.is_empty() {
                            all_components.push(comp);
                        }
                    }
                }
            }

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

    if detached_components.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Largest disconnected clusters first so `max_spawned_islands` prioritizes major chunks.
    detached_components.sort_by_key(|b| std::cmp::Reverse(b.len()));

    let mut islands = Vec::new();
    let mut micro_debris = Vec::new();
    let vs = vol.voxel_size;

    for comp in detached_components {
        // Snapshot 8-bit material slot IDs and damage flags before clearing from parent.
        let mut cells_meta: Vec<([u32; 3], VoxelMaterialId, bool)> =
            Vec::with_capacity(comp.len());
        for &[x, y, z] in &comp {
            let mat_id = vol.get_id(x, y, z);
            if mat_id != EMPTY_MATERIAL_ID {
                let damaged = vol.is_exposed_damage(x, y, z);
                cells_meta.push(([x, y, z], mat_id, damaged));
            }
        }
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
        let vol = self.cached_volume.as_mut().unwrap();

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
        let vol = self.cached_volume.as_mut().unwrap();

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
        let vol = self.cached_volume.as_mut().unwrap();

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
                        let def = vol.palette.resolve(mat_id);
                        if def.flammability <= 0.3 || intensity * def.flammability < 0.25 {
                            continue;
                        }
                        let p = vol.voxel_center_local(x, y, z);
                        if p.distance(local_center) > radius {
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
        let vol = self.cached_volume.as_mut().unwrap();

        let mut dirty = BTreeSet::new();
        let mut removed_count = 0usize;
        let mut mat_counts = [0usize; 256];

        if let Some((min_v, max_v)) = sphere_voxel_aabb(vol, local_center, radius) {
            for z in min_v[2]..=max_v[2] {
                for y in min_v[1]..=max_v[1] {
                    for x in min_v[0]..=max_v[0] {
                        let mat_id = vol.get_id(x, y, z);
                        if mat_id == EMPTY_MATERIAL_ID || !vol.palette.is_slot_meltable(mat_id) {
                            continue;
                        }
                        let p = vol.voxel_center_local(x, y, z);
                        if p.distance(local_center) > radius {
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

        self.cached_fingerprint = self.compute_fingerprint();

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

    /// Clear all sparse damage overrides and restore the pristine structure.
    pub fn reset_damage(&mut self) {
        self.sparse_overrides.clear();
        self.reset_runtime_state();
        let _ = self.ensure_volume_mut();
    }
}
