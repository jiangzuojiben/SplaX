use crate::palette::{EMPTY_MATERIAL_ID, VoxelMaterialDef, VoxelMaterialId, VoxelPalette};
use crate::recipe::{VoxelRecipe, build_recipe_volume_with_palette};
use engine_core::render_settings::FootprintShape;
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Side length of an incremental baking/invalidation voxel brick (`8×8×8` voxels).
pub const BRICK_SIZE: u32 = 8;

/// Maximum allowed dimension along any axis of a single destructible voxel volume (`128³` sparse `8³` bricks).
pub const MAX_VOLUME_DIM: u32 = 128;

/// Default local-space size (meters) of one voxel cell.
pub const DEFAULT_VOXEL_SIZE: f32 = 0.18;

/// Minimum allowed local-space voxel size.
pub const MIN_VOXEL_SIZE: f32 = 0.02;

/// Maximum allowed local-space voxel size.
pub const MAX_VOXEL_SIZE: f32 = 4.0;

/// 6-neighbor cardinal offsets.
pub const NEIGHBORS_6: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

/// Sanitize voxel volume dimensions into `1..=MAX_VOLUME_DIM`.
#[inline]
pub fn sanitize_dims(dims: [u32; 3]) -> [u32; 3] {
    [
        dims[0].clamp(1, MAX_VOLUME_DIM),
        dims[1].clamp(1, MAX_VOLUME_DIM),
        dims[2].clamp(1, MAX_VOLUME_DIM),
    ]
}

/// Sanitize local voxel cell size into a finite, positive range.
#[inline]
pub fn sanitize_voxel_size(voxel_size: f32) -> f32 {
    if voxel_size.is_finite() && voxel_size > 0.0 {
        voxel_size.clamp(MIN_VOXEL_SIZE, MAX_VOXEL_SIZE)
    } else {
        DEFAULT_VOXEL_SIZE
    }
}

/// Physical & chemical material class stored per voxel cell.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum VoxelMaterialKind {
    #[default]
    Empty = 0,
    Stone = 1,
    Wood = 2,
    Brick = 3,
    Metal = 4,
    Ice = 5,
    Glass = 6,
    Explosive = 7,
}

/// Static physical, visual, and chemistry properties for a `VoxelMaterialKind`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VoxelMaterialProps {
    pub kind: VoxelMaterialKind,
    pub name: Cow<'static, str>,
    pub hardness: f32,
    pub density: f32,
    pub color: [u8; 3],
    pub inner_color: [u8; 3],
    pub ramp_id: u8,
    pub footprint: FootprintShape,
    pub flammability: f32,
    pub conductivity: f32,
    pub explosive_radius: f32,
}

impl VoxelMaterialKind {
    pub const ALL: [VoxelMaterialKind; 8] = [
        VoxelMaterialKind::Empty,
        VoxelMaterialKind::Stone,
        VoxelMaterialKind::Wood,
        VoxelMaterialKind::Brick,
        VoxelMaterialKind::Metal,
        VoxelMaterialKind::Ice,
        VoxelMaterialKind::Glass,
        VoxelMaterialKind::Explosive,
    ];

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Stone,
            2 => Self::Wood,
            3 => Self::Brick,
            4 => Self::Metal,
            5 => Self::Ice,
            6 => Self::Glass,
            7 => Self::Explosive,
            _ => Self::Empty,
        }
    }

    #[inline]
    pub fn is_solid(self) -> bool {
        self != Self::Empty
    }

    pub fn props(&self) -> VoxelMaterialProps {
        match *self {
            Self::Empty => VoxelMaterialProps {
                kind: Self::Empty,
                name: Cow::Borrowed("Empty"),
                hardness: 0.0,
                density: 0.0,
                color: [0, 0, 0],
                inner_color: [0, 0, 0],
                ramp_id: 0,
                footprint: FootprintShape::SoftGaussian,
                flammability: 0.0,
                conductivity: 0.0,
                explosive_radius: 0.0,
            },
            Self::Stone => VoxelMaterialProps {
                kind: Self::Stone,
                name: Cow::Borrowed("Stone"),
                hardness: 2.4,
                density: 2.5,
                color: [132, 136, 144],
                inner_color: [96, 100, 110],
                ramp_id: 1,
                footprint: FootprintShape::Chip,
                flammability: 0.0,
                conductivity: 0.05,
                explosive_radius: 0.0,
            },
            Self::Wood => VoxelMaterialProps {
                kind: Self::Wood,
                name: Cow::Borrowed("Wood"),
                hardness: 1.0,
                density: 0.75,
                color: [152, 102, 62],
                inner_color: [194, 144, 92],
                ramp_id: 2,
                footprint: FootprintShape::Square,
                flammability: 0.85,
                conductivity: 0.02,
                explosive_radius: 0.0,
            },
            Self::Brick => VoxelMaterialProps {
                kind: Self::Brick,
                name: Cow::Borrowed("Brick"),
                hardness: 2.0,
                density: 2.1,
                color: [168, 86, 72],
                inner_color: [132, 64, 54],
                ramp_id: 3,
                footprint: FootprintShape::Square,
                flammability: 0.0,
                conductivity: 0.05,
                explosive_radius: 0.0,
            },
            Self::Metal => VoxelMaterialProps {
                kind: Self::Metal,
                name: Cow::Borrowed("Metal"),
                hardness: 4.5,
                density: 7.8,
                color: [148, 160, 174],
                inner_color: [188, 200, 214],
                ramp_id: 4,
                footprint: FootprintShape::HardDisc,
                flammability: 0.0,
                conductivity: 0.98,
                explosive_radius: 0.0,
            },
            Self::Ice => VoxelMaterialProps {
                kind: Self::Ice,
                name: Cow::Borrowed("Ice"),
                hardness: 0.8,
                density: 0.92,
                color: [168, 224, 248],
                inner_color: [212, 244, 255],
                ramp_id: 5,
                footprint: FootprintShape::Diamond,
                flammability: 0.0,
                conductivity: 0.35,
                explosive_radius: 0.0,
            },
            Self::Glass => VoxelMaterialProps {
                kind: Self::Glass,
                name: Cow::Borrowed("Glass"),
                hardness: 0.45,
                density: 2.4,
                color: [192, 232, 242],
                inner_color: [226, 248, 254],
                ramp_id: 5,
                footprint: FootprintShape::Diamond,
                flammability: 0.0,
                conductivity: 0.0,
                explosive_radius: 0.0,
            },
            Self::Explosive => VoxelMaterialProps {
                kind: Self::Explosive,
                name: Cow::Borrowed("Explosive"),
                hardness: 0.6,
                density: 1.35,
                color: [214, 66, 48],
                inner_color: [252, 152, 54],
                ramp_id: 6,
                footprint: FootprintShape::HardDisc,
                flammability: 1.0,
                conductivity: 0.15,
                explosive_radius: 2.2,
            },
        }
    }
}

/// Structural anchoring policy used during 6-neighbor BFS connected-component splitting.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum AnchorPolicy {
    /// All solid voxels on the `y == 0` ground layer are anchored.
    #[default]
    BottomLayer,
    /// Free-floating dynamic body: largest connected component remains primary and smaller clusters split off.
    NoneFreeFloating,
    /// Only the listed solid voxel coordinates are anchored.
    ExplicitCoords { coords: Vec<[u32; 3]> },
}

/// Coordinate of an `8×8×8` brick within a `VoxelVolume`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
pub struct BrickCoord {
    pub bx: u32,
    pub by: u32,
    pub bz: u32,
}

impl BrickCoord {
    #[inline]
    pub const fn new(bx: u32, by: u32, bz: u32) -> Self {
        Self { bx, by, bz }
    }

    #[inline]
    pub const fn from_voxel(x: u32, y: u32, z: u32) -> Self {
        Self {
            bx: x / BRICK_SIZE,
            by: y / BRICK_SIZE,
            bz: z / BRICK_SIZE,
        }
    }

    #[inline]
    pub const fn voxel_min(self) -> [u32; 3] {
        [
            self.bx.saturating_mul(BRICK_SIZE),
            self.by.saturating_mul(BRICK_SIZE),
            self.bz.saturating_mul(BRICK_SIZE),
        ]
    }
}

/// Exact local-space raycast hit on a `VoxelVolume`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VoxelRaycastHit {
    pub distance: f32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub voxel: [u32; 3],
    pub material: VoxelMaterialKind,
    #[serde(default)]
    pub material_id: VoxelMaterialId,
}

/// Sparse `8×8×8` (`512`-cell) voxel brick.
/// `data` stores full 8-bit `VoxelMaterialId` (`0` = Empty, `1..=255` = palette slots);
/// `damage_bits` stores a compact 512-bit (`[u64; 8]`) `exposed_damage` mask for fractured faces.
/// Empty bricks are never allocated and automatically pruned when `solid_count` drops to zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SparseVoxelBrick {
    pub data: Vec<u8>,
    pub solid_count: u16,
    #[serde(default)]
    pub damage_bits: [u64; 8],
}

impl SparseVoxelBrick {
    pub const LEN: usize = (BRICK_SIZE * BRICK_SIZE * BRICK_SIZE) as usize;

    #[inline]
    pub fn new_empty() -> Self {
        Self {
            data: vec![0; Self::LEN],
            solid_count: 0,
            damage_bits: [0u64; 8],
        }
    }

    #[inline]
    pub fn local_idx(x: u32, y: u32, z: u32) -> usize {
        let lx = (x & 7) as usize;
        let ly = (y & 7) as usize;
        let lz = (z & 7) as usize;
        lx + (ly << 3) + (lz << 6)
    }

    #[inline]
    pub fn is_damaged(&self, li: usize) -> bool {
        if li >= Self::LEN {
            return false;
        }
        (self.damage_bits[li >> 6] & (1u64 << (li & 63))) != 0
    }

    #[inline]
    pub fn set_damaged(&mut self, li: usize, damaged: bool) {
        if li >= Self::LEN {
            return;
        }
        let mask = 1u64 << (li & 63);
        if damaged {
            self.damage_bits[li >> 6] |= mask;
        } else {
            self.damage_bits[li >> 6] &= !mask;
        }
    }
}

/// 7-brick neighborhood cache (`center` + 6 cardinal neighbor brick pointers) so hot loops
/// over an `8×8×8` brick replace thousands of `BTreeMap` lookups with O(1) slice indexing.
pub(crate) struct BrickNeighborhood<'a> {
    pub center: Option<&'a SparseVoxelBrick>,
    pub neg_x: Option<&'a SparseVoxelBrick>,
    pub pos_x: Option<&'a SparseVoxelBrick>,
    pub neg_y: Option<&'a SparseVoxelBrick>,
    pub pos_y: Option<&'a SparseVoxelBrick>,
    pub neg_z: Option<&'a SparseVoxelBrick>,
    pub pos_z: Option<&'a SparseVoxelBrick>,
}

impl<'a> BrickNeighborhood<'a> {
    #[inline]
    pub fn fetch(vol: &'a VoxelVolume, bx: u32, by: u32, bz: u32) -> Self {
        let get_brick = |x: u32, y: u32, z: u32| -> Option<&'a SparseVoxelBrick> {
            if x > u8::MAX as u32 || y > u8::MAX as u32 || z > u8::MAX as u32 {
                return None;
            }
            vol.bricks
                .get(&(x as u8, y as u8, z as u8))
                .filter(|b| b.solid_count > 0 && b.data.len() >= SparseVoxelBrick::LEN)
        };
        let bc = vol.brick_counts();
        Self {
            center: get_brick(bx, by, bz),
            neg_x: if bx > 0 { get_brick(bx - 1, by, bz) } else { None },
            pos_x: if bx + 1 < bc[0] { get_brick(bx + 1, by, bz) } else { None },
            neg_y: if by > 0 { get_brick(bx, by - 1, bz) } else { None },
            pos_y: if by + 1 < bc[1] { get_brick(bx, by + 1, bz) } else { None },
            neg_z: if bz > 0 { get_brick(bx, by, bz - 1) } else { None },
            pos_z: if bz + 1 < bc[2] { get_brick(bx, by, bz + 1) } else { None },
        }
    }

    #[inline]
    pub fn is_solid_in(brick: Option<&SparseVoxelBrick>, lx: usize, ly: usize, lz: usize) -> bool {
        match brick {
            Some(b) => b.data[lx + (ly << 3) + (lz << 6)] != EMPTY_MATERIAL_ID,
            None => false,
        }
    }
}

/// 3D destructible voxel grid (`up to 128³`) backed by sparse `8³` bricks (`zero memory for empty regions`),
/// with origin centered in XZ, bottom resting at local `y = 0.0`, and an optional 255-slot `VoxelPalette`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VoxelVolume {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub bricks: BTreeMap<(u8, u8, u8), SparseVoxelBrick>,
    pub anchor_policy: AnchorPolicy,
    #[serde(default)]
    pub palette: VoxelPalette,
}

impl VoxelVolume {
    /// Allocate an empty sparse `8³`-brick voxel volume with sanitized dimensions (`1..=128`) and voxel size.
    pub fn new_empty(dims: [u32; 3], voxel_size: f32, anchor_policy: AnchorPolicy) -> Self {
        let dims = sanitize_dims(dims);
        let voxel_size = sanitize_voxel_size(voxel_size);
        Self {
            dims,
            voxel_size,
            bricks: BTreeMap::new(),
            anchor_policy,
            palette: VoxelPalette::default(),
        }
    }

    /// Build a sanitized sparse volume from raw dense linear cells (`x + y*dx + z*dx*dy`),
    /// preserving all 8-bit material slot IDs (`1..=255`).
    pub fn from_cells(
        dims: [u32; 3],
        voxel_size: f32,
        cells: Vec<u8>,
        anchor_policy: AnchorPolicy,
    ) -> Self {
        let mut vol = Self::new_empty(dims, voxel_size, anchor_policy);
        let dx = vol.dims[0] as usize;
        let dy = vol.dims[1] as usize;
        let dz = vol.dims[2] as usize;
        let max_len = (dx * dy * dz).min(cells.len());
        let plane = dx * dy;
        for (idx, &raw) in cells.iter().take(max_len).enumerate() {
            if raw != EMPTY_MATERIAL_ID {
                let z = (idx / plane) as u32;
                let rem = idx % plane;
                let y = (rem / dx) as u32;
                let x = (rem % dx) as u32;
                vol.set_id(x, y, z, raw);
            }
        }
        vol
    }

    /// Materialize dense linear cells (`x + y*dx + z*dx*dy`) with full `0..=255` slot IDs.
    pub fn to_dense_cells(&self) -> Vec<u8> {
        let total = self.total_cells();
        let mut out = vec![0u8; total];
        let dx = self.dims[0] as usize;
        let dy = self.dims[1] as usize;
        for (&(bx, by, bz), brick) in &self.bricks {
            if brick.solid_count == 0 || brick.data.len() < SparseVoxelBrick::LEN {
                continue;
            }
            let ox = (bx as u32) * BRICK_SIZE;
            let oy = (by as u32) * BRICK_SIZE;
            let oz = (bz as u32) * BRICK_SIZE;
            for lz in 0..BRICK_SIZE {
                let z = oz + lz;
                if z >= self.dims[2] {
                    continue;
                }
                for ly in 0..BRICK_SIZE {
                    let y = oy + ly;
                    if y >= self.dims[1] {
                        continue;
                    }
                    let row_base = (y as usize) * dx + (z as usize) * dx * dy;
                    let b_base = ((ly as usize) << 3) + ((lz as usize) << 6);
                    for lx in 0..BRICK_SIZE {
                        let x = ox + lx;
                        if x >= self.dims[0] {
                            continue;
                        }
                        let m = brick.data[b_base + lx as usize];
                        if m != EMPTY_MATERIAL_ID {
                            out[row_base + x as usize] = m;
                        }
                    }
                }
            }
        }
        out
    }

    /// Number of currently allocated non-empty `8³` sparse bricks.
    #[inline]
    pub fn active_brick_count(&self) -> usize {
        self.bricks.len()
    }

    /// Collect a 256-entry bitmap of all solid slot IDs (`1..=255`) currently present in this volume.
    pub fn used_material_ids(&self) -> [bool; 256] {
        let mut used = [false; 256];
        for brick in self.bricks.values() {
            if brick.solid_count == 0 {
                continue;
            }
            for &id in &brick.data {
                if id != EMPTY_MATERIAL_ID {
                    used[id as usize] = true;
                }
            }
        }
        used
    }

    /// Fast `O(active_bricks)` check for whether any voxel has the given base material kind.
    pub fn has_material(&self, mat: VoxelMaterialKind) -> bool {
        if !mat.is_solid() {
            return false;
        }
        let used = self.used_material_ids();
        for id in 1u8..=u8::MAX {
            if used[id as usize] && self.palette.base_kind(id) == mat {
                return true;
            }
        }
        false
    }

    /// Fast `O(active_bricks)` data-driven check for whether any voxel is flammable (`flammability > 0.3`).
    pub fn has_flammable(&self) -> bool {
        let used = self.used_material_ids();
        (1u8..=u8::MAX).any(|id| used[id as usize] && self.palette.is_slot_flammable(id))
    }

    /// Fast `O(active_bricks)` data-driven check for whether any voxel is explosive (`explosive_radius > 0`).
    pub fn has_explosive(&self) -> bool {
        let used = self.used_material_ids();
        (1u8..=u8::MAX).any(|id| used[id as usize] && self.palette.is_slot_explosive(id))
    }

    /// Fast `O(active_bricks)` data-driven check for whether any voxel is meltable by heat.
    pub fn has_meltable(&self) -> bool {
        let used = self.used_material_ids();
        (1u8..=u8::MAX).any(|id| used[id as usize] && self.palette.is_slot_meltable(id))
    }

    /// Fast `O(active_bricks)` data-driven check for whether any voxel is electrically conductive (`conductivity >= 0.5`).
    pub fn has_conductive(&self) -> bool {
        let used = self.used_material_ids();
        (1u8..=u8::MAX).any(|id| used[id as usize] && self.palette.is_slot_conductive(id))
    }

    /// Count voxels whose resolved base material matches `mat` in `O(active_bricks)`.
    pub fn count_material(&self, mat: VoxelMaterialKind) -> usize {
        if !mat.is_solid() {
            return 0;
        }
        let mut matches = [false; 256];
        for id in 1u8..=u8::MAX {
            if self.palette.base_kind(id) == mat {
                matches[id as usize] = true;
            }
        }
        self.bricks
            .values()
            .filter(|b| b.solid_count > 0)
            .map(|b| b.data.iter().filter(|&&id| matches[id as usize]).count())
            .sum()
    }

    /// Count voxels with an exact palette slot ID (`1..=255`).
    pub fn count_material_id(&self, id: VoxelMaterialId) -> usize {
        if id == EMPTY_MATERIAL_ID {
            return 0;
        }
        self.bricks
            .values()
            .filter(|b| b.solid_count > 0)
            .map(|b| b.data.iter().filter(|&&v| v == id).count())
            .sum()
    }

    #[inline]
    pub fn total_cells(&self) -> usize {
        (self.dims[0] as usize) * (self.dims[1] as usize) * (self.dims[2] as usize)
    }

    #[inline]
    pub fn in_bounds(&self, x: u32, y: u32, z: u32) -> bool {
        x < self.dims[0] && y < self.dims[1] && z < self.dims[2]
    }

    #[inline]
    pub fn linear_index(&self, x: u32, y: u32, z: u32) -> Option<usize> {
        if self.in_bounds(x, y, z) {
            let dx = self.dims[0] as usize;
            let dy = self.dims[1] as usize;
            Some(x as usize + (y as usize) * dx + (z as usize) * dx * dy)
        } else {
            None
        }
    }

    #[inline]
    pub fn coords_from_index(&self, idx: usize) -> Option<[u32; 3]> {
        let dx = self.dims[0] as usize;
        let dy = self.dims[1] as usize;
        let plane = dx * dy;
        if plane == 0 || idx >= self.total_cells() {
            return None;
        }
        let z = idx / plane;
        let rem = idx % plane;
        let y = rem / dx;
        let x = rem % dx;
        Some([x as u32, y as u32, z as u32])
    }

    /// Read raw 8-bit palette slot ID (`0` = Empty, `1..=255` = solid slot).
    #[inline]
    pub fn get_id(&self, x: u32, y: u32, z: u32) -> VoxelMaterialId {
        if !self.in_bounds(x, y, z) {
            return EMPTY_MATERIAL_ID;
        }
        let key = ((x / BRICK_SIZE) as u8, (y / BRICK_SIZE) as u8, (z / BRICK_SIZE) as u8);
        self.bricks
            .get(&key)
            .and_then(|b| b.data.get(SparseVoxelBrick::local_idx(x, y, z)).copied())
            .unwrap_or(EMPTY_MATERIAL_ID)
    }

    #[inline]
    pub fn get_id_i32(&self, x: i32, y: i32, z: i32) -> VoxelMaterialId {
        if x < 0 || y < 0 || z < 0 {
            return EMPTY_MATERIAL_ID;
        }
        self.get_id(x as u32, y as u32, z as u32)
    }

    #[inline]
    pub fn is_solid_at(&self, x: u32, y: u32, z: u32) -> bool {
        self.get_id(x, y, z) != EMPTY_MATERIAL_ID
    }

    #[inline]
    pub fn is_solid_i32(&self, x: i32, y: i32, z: i32) -> bool {
        self.get_id_i32(x, y, z) != EMPTY_MATERIAL_ID
    }

    /// Resolve a palette slot ID (`0..=255`) into its full `VoxelMaterialDef`.
    #[inline]
    pub fn material_def(&self, id: VoxelMaterialId) -> VoxelMaterialDef {
        self.palette.resolve(id)
    }

    /// Read full resolved `VoxelMaterialDef` at `(x, y, z)`.
    #[inline]
    pub fn get_def(&self, x: u32, y: u32, z: u32) -> VoxelMaterialDef {
        self.palette.resolve(self.get_id(x, y, z))
    }

    /// Read the resolved physical base `VoxelMaterialKind` at `(x, y, z)`.
    #[inline]
    pub fn get(&self, x: u32, y: u32, z: u32) -> VoxelMaterialKind {
        self.palette.base_kind(self.get_id(x, y, z))
    }

    #[inline]
    pub fn get_i32(&self, x: i32, y: i32, z: i32) -> VoxelMaterialKind {
        if x < 0 || y < 0 || z < 0 {
            return VoxelMaterialKind::Empty;
        }
        self.get(x as u32, y as u32, z as u32)
    }

    /// Write a raw 8-bit palette slot ID (`0` clears the voxel and prunes empty bricks).
    #[inline]
    pub fn set_id(&mut self, x: u32, y: u32, z: u32, id: VoxelMaterialId) {
        if !self.in_bounds(x, y, z) {
            return;
        }
        let key = ((x / BRICK_SIZE) as u8, (y / BRICK_SIZE) as u8, (z / BRICK_SIZE) as u8);
        let li = SparseVoxelBrick::local_idx(x, y, z);
        if id != EMPTY_MATERIAL_ID {
            let brick = self.bricks.entry(key).or_insert_with(SparseVoxelBrick::new_empty);
            if brick.data.len() < SparseVoxelBrick::LEN {
                brick.data.resize(SparseVoxelBrick::LEN, 0);
            }
            let prev = brick.data[li];
            if prev == EMPTY_MATERIAL_ID {
                brick.solid_count = brick.solid_count.saturating_add(1);
            }
            brick.data[li] = id;
        } else if let Some(brick) = self.bricks.get_mut(&key) {
            if li < brick.data.len() {
                let prev = brick.data[li];
                if prev != EMPTY_MATERIAL_ID {
                    brick.solid_count = brick.solid_count.saturating_sub(1);
                }
                brick.data[li] = EMPTY_MATERIAL_ID;
            }
            brick.set_damaged(li, false);
            if brick.solid_count == 0 {
                self.bricks.remove(&key);
            }
        }
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, z: u32, mat: VoxelMaterialKind) {
        self.set_id(x, y, z, mat as u8);
    }

    #[inline]
    pub fn is_exposed_damage(&self, x: u32, y: u32, z: u32) -> bool {
        if !self.in_bounds(x, y, z) {
            return false;
        }
        let key = ((x / BRICK_SIZE) as u8, (y / BRICK_SIZE) as u8, (z / BRICK_SIZE) as u8);
        let li = SparseVoxelBrick::local_idx(x, y, z);
        self.bricks
            .get(&key)
            .map(|b| b.is_damaged(li))
            .unwrap_or(false)
    }

    #[inline]
    pub fn set_exposed_damage(&mut self, x: u32, y: u32, z: u32, damaged: bool) {
        if !self.in_bounds(x, y, z) {
            return;
        }
        let key = ((x / BRICK_SIZE) as u8, (y / BRICK_SIZE) as u8, (z / BRICK_SIZE) as u8);
        let li = SparseVoxelBrick::local_idx(x, y, z);
        if let Some(brick) = self.bricks.get_mut(&key)
            && li < brick.data.len()
        {
            if damaged && brick.data[li] != EMPTY_MATERIAL_ID {
                brick.set_damaged(li, true);
            } else {
                brick.set_damaged(li, false);
            }
        }
    }

    /// Studio Voxel Sculpt helper: stamp Add / Erase / Paint sphere with optional XYZ mirror symmetry
    /// using any 8-bit palette slot ID (`0` = erase, `1..=255` = solid slot).
    pub fn sculpt_sphere_id(
        &mut self,
        center_local: Vec3,
        radius: f32,
        mat_id: VoxelMaterialId,
        paint_only: bool,
        mirror: [bool; 3],
    ) -> usize {
        if !center_local.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return 0;
        }
        let mut centers = vec![center_local];
        let cy = self.dims[1] as f32 * self.voxel_size * 0.5;
        if mirror[0] {
            let n = centers.len();
            for i in 0..n {
                let c = centers[i];
                centers.push(Vec3::new(-c.x, c.y, c.z));
            }
        }
        if mirror[1] {
            let n = centers.len();
            for i in 0..n {
                let c = centers[i];
                centers.push(Vec3::new(c.x, 2.0 * cy - c.y, c.z));
            }
        }
        if mirror[2] {
            let n = centers.len();
            for i in 0..n {
                let c = centers[i];
                centers.push(Vec3::new(c.x, c.y, -c.z));
            }
        }
        let r2 = radius * radius;
        let vs = self.voxel_size.max(0.01);
        let r_vox = (radius / vs).ceil() as i32 + 1;
        let mut modified = 0usize;
        for c in centers {
            let half_x = self.dims[0] as f32 * vs * 0.5;
            let half_z = self.dims[2] as f32 * vs * 0.5;
            let cx = ((c.x + half_x) / vs).floor() as i32;
            let cy_i = (c.y / vs).floor() as i32;
            let cz = ((c.z + half_z) / vs).floor() as i32;
            for z in (cz - r_vox).max(0)..=(cz + r_vox).min(self.dims[2] as i32 - 1) {
                for y in (cy_i - r_vox).max(0)..=(cy_i + r_vox).min(self.dims[1] as i32 - 1) {
                    for x in (cx - r_vox).max(0)..=(cx + r_vox).min(self.dims[0] as i32 - 1) {
                        let p = self.voxel_center_local(x as u32, y as u32, z as u32);
                        if p.distance_squared(c) <= r2 {
                            let cur = self.get_id(x as u32, y as u32, z as u32);
                            if paint_only && cur == EMPTY_MATERIAL_ID {
                                continue;
                            }
                            if cur != mat_id {
                                self.set_id(x as u32, y as u32, z as u32, mat_id);
                                modified += 1;
                            }
                        }
                    }
                }
            }
        }
        modified
    }

    /// Studio Voxel Sculpt helper: stamp Add / Erase / Paint sphere with optional XYZ mirror symmetry!
    pub fn sculpt_sphere(
        &mut self,
        center_local: Vec3,
        radius: f32,
        mat: VoxelMaterialKind,
        paint_only: bool,
        mirror: [bool; 3],
    ) -> usize {
        self.sculpt_sphere_id(center_local, radius, mat as u8, paint_only, mirror)
    }

    /// Studio Voxel Sculpt helper: Box Fill region `[min_vox..=max_vox]` with any 8-bit palette slot ID.
    pub fn sculpt_box_fill_id(
        &mut self,
        min_vox: [u32; 3],
        max_vox: [u32; 3],
        mat_id: VoxelMaterialId,
    ) -> usize {
        let mut modified = 0usize;
        let x0 = min_vox[0].min(max_vox[0]).min(self.dims[0].saturating_sub(1));
        let x1 = min_vox[0].max(max_vox[0]).min(self.dims[0].saturating_sub(1));
        let y0 = min_vox[1].min(max_vox[1]).min(self.dims[1].saturating_sub(1));
        let y1 = min_vox[1].max(max_vox[1]).min(self.dims[1].saturating_sub(1));
        let z0 = min_vox[2].min(max_vox[2]).min(self.dims[2].saturating_sub(1));
        let z1 = min_vox[2].max(max_vox[2]).min(self.dims[2].saturating_sub(1));
        for z in z0..=z1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if self.get_id(x, y, z) != mat_id {
                        self.set_id(x, y, z, mat_id);
                        modified += 1;
                    }
                }
            }
        }
        modified
    }

    /// Studio Voxel Sculpt helper: Box Fill region `[min_vox..=max_vox]` with `mat`.
    pub fn sculpt_box_fill(&mut self, min_vox: [u32; 3], max_vox: [u32; 3], mat: VoxelMaterialKind) -> usize {
        self.sculpt_box_fill_id(min_vox, max_vox, mat as u8)
    }

    /// Local-space center of voxel `(x, y, z)` (XZ centered around `0`, bottom resting at `y = 0.0`).
    #[inline]
    pub fn voxel_center_local(&self, x: u32, y: u32, z: u32) -> Vec3 {
        let vs = self.voxel_size;
        Vec3::new(
            (x as f32 + 0.5 - 0.5 * self.dims[0] as f32) * vs,
            (y as f32 + 0.5) * vs,
            (z as f32 + 0.5 - 0.5 * self.dims[2] as f32) * vs,
        )
    }

    /// Map a local-space point into integer voxel coordinates, returning `None` if outside or non-finite.
    #[inline]
    pub fn local_to_voxel(&self, p: Vec3) -> Option<[u32; 3]> {
        if !p.is_finite() || !self.voxel_size.is_finite() || self.voxel_size <= 0.0 {
            return None;
        }
        let inv = 1.0 / self.voxel_size;
        let fx = p.x * inv + 0.5 * self.dims[0] as f32;
        let fy = p.y * inv;
        let fz = p.z * inv + 0.5 * self.dims[2] as f32;
        if !fx.is_finite() || !fy.is_finite() || !fz.is_finite() {
            return None;
        }
        let ix = fx.floor() as i64;
        let iy = fy.floor() as i64;
        let iz = fz.floor() as i64;
        if ix >= 0
            && iy >= 0
            && iz >= 0
            && ix < self.dims[0] as i64
            && iy < self.dims[1] as i64
            && iz < self.dims[2] as i64
        {
            Some([ix as u32, iy as u32, iz as u32])
        } else {
            None
        }
    }

    /// Grid-level local AABB `(min, max)`.
    #[inline]
    pub fn local_bounds(&self) -> (Vec3, Vec3) {
        let vs = self.voxel_size;
        let hx = 0.5 * self.dims[0] as f32 * vs;
        let hy = self.dims[1] as f32 * vs;
        let hz = 0.5 * self.dims[2] as f32 * vs;
        (Vec3::new(-hx, 0.0, -hz), Vec3::new(hx, hy, hz))
    }

    /// Tight local AABB around currently solid voxels, or `None` if empty (`O(active_bricks)`).
    pub fn solid_local_bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut min_v = [u32::MAX; 3];
        let mut max_v = [0u32; 3];
        let mut found = false;
        for (&(bx, by, bz), brick) in &self.bricks {
            if brick.solid_count == 0 || brick.data.len() < SparseVoxelBrick::LEN {
                continue;
            }
            let ox = (bx as u32) * BRICK_SIZE;
            let oy = (by as u32) * BRICK_SIZE;
            let oz = (bz as u32) * BRICK_SIZE;
            for lz in 0..BRICK_SIZE {
                let z = oz + lz;
                if z >= self.dims[2] {
                    continue;
                }
                for ly in 0..BRICK_SIZE {
                    let y = oy + ly;
                    if y >= self.dims[1] {
                        continue;
                    }
                    let row_base = ((ly as usize) << 3) + ((lz as usize) << 6);
                    for lx in 0..BRICK_SIZE {
                        let x = ox + lx;
                        if x >= self.dims[0] {
                            continue;
                        }
                        if brick.data[row_base + lx as usize] != EMPTY_MATERIAL_ID {
                            found = true;
                            min_v[0] = min_v[0].min(x);
                            min_v[1] = min_v[1].min(y);
                            min_v[2] = min_v[2].min(z);
                            max_v[0] = max_v[0].max(x);
                            max_v[1] = max_v[1].max(y);
                            max_v[2] = max_v[2].max(z);
                        }
                    }
                }
            }
        }
        if !found {
            return None;
        }
        let half = Vec3::splat(0.5 * self.voxel_size);
        let bmin = self.voxel_center_local(min_v[0], min_v[1], min_v[2]) - half;
        let bmax = self.voxel_center_local(max_v[0], max_v[1], max_v[2]) + half;
        Some((bmin, bmax))
    }

    /// Total number of non-empty voxels currently in this volume (`O(active_bricks)`).
    pub fn solid_count(&self) -> usize {
        self.bricks.values().map(|b| b.solid_count as usize).sum()
    }

    /// Compute `(total_mass_kg, local_center_of_mass)` weighted by per-slot palette density (`O(active_bricks)`).
    pub fn compute_mass_and_com(&self) -> (f32, Vec3) {
        let vox_vol = self.voxel_size * self.voxel_size * self.voxel_size;
        if !vox_vol.is_finite() || vox_vol <= 0.0 || self.bricks.is_empty() {
            return (0.0, Vec3::ZERO);
        }
        let mut slot_density = [0.0f64; 256];
        for id in 1u8..=u8::MAX {
            slot_density[id as usize] = self.palette.resolve(id).density as f64;
        }

        let mut total_mass = 0.0f64;
        let mut weighted_x = 0.0f64;
        let mut weighted_y = 0.0f64;
        let mut weighted_z = 0.0f64;

        for (&(bx, by, bz), brick) in &self.bricks {
            if brick.solid_count == 0 || brick.data.len() < SparseVoxelBrick::LEN {
                continue;
            }
            let ox = (bx as u32) * BRICK_SIZE;
            let oy = (by as u32) * BRICK_SIZE;
            let oz = (bz as u32) * BRICK_SIZE;
            for lz in 0..BRICK_SIZE {
                let z = oz + lz;
                if z >= self.dims[2] {
                    continue;
                }
                for ly in 0..BRICK_SIZE {
                    let y = oy + ly;
                    if y >= self.dims[1] {
                        continue;
                    }
                    let row_base = ((ly as usize) << 3) + ((lz as usize) << 6);
                    for lx in 0..BRICK_SIZE {
                        let x = ox + lx;
                        if x >= self.dims[0] {
                            continue;
                        }
                        let id = brick.data[row_base + lx as usize];
                        if id == EMPTY_MATERIAL_ID {
                            continue;
                        }
                        let m = slot_density[id as usize] * (vox_vol as f64);
                        let c = self.voxel_center_local(x, y, z);
                        total_mass += m;
                        weighted_x += m * (c.x as f64);
                        weighted_y += m * (c.y as f64);
                        weighted_z += m * (c.z as f64);
                    }
                }
            }
        }

        if total_mass <= 1e-12 {
            (0.0, Vec3::ZERO)
        } else {
            let inv = 1.0 / total_mass;
            (
                total_mass as f32,
                Vec3::new(
                    (weighted_x * inv) as f32,
                    (weighted_y * inv) as f32,
                    (weighted_z * inv) as f32,
                ),
            )
        }
    }

    /// Number of `8×8×8` bricks along each axis.
    #[inline]
    pub fn brick_counts(&self) -> [u32; 3] {
        [
            self.dims[0].div_ceil(BRICK_SIZE),
            self.dims[1].div_ceil(BRICK_SIZE),
            self.dims[2].div_ceil(BRICK_SIZE),
        ]
    }

    /// Enumerate all valid `BrickCoord`s in deterministic `(bz, by, bx)` order.
    pub fn all_bricks(&self) -> Vec<BrickCoord> {
        let [bx_n, by_n, bz_n] = self.brick_counts();
        let mut out = Vec::with_capacity((bx_n * by_n * bz_n) as usize);
        for bz in 0..bz_n {
            for by in 0..by_n {
                for bx in 0..bx_n {
                    out.push(BrickCoord::new(bx, by, bz));
                }
            }
        }
        out
    }

    /// Deterministic 64-bit content hash for `brick`, including its 1-voxel 6-neighbor halo
    /// so surface-exposure changes across brick boundaries always invalidate neighbor bricks.
    pub fn brick_content_hash(&self, b: BrickCoord) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fn mix_u64(h: &mut u64, v: u64) {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }

        mix_u64(&mut h, b.bx as u64);
        mix_u64(&mut h, b.by as u64);
        mix_u64(&mut h, b.bz as u64);
        mix_u64(&mut h, self.dims[0] as u64);
        mix_u64(&mut h, self.dims[1] as u64);
        mix_u64(&mut h, self.dims[2] as u64);
        mix_u64(&mut h, self.voxel_size.to_bits() as u64);

        let bc = self.brick_counts();
        if b.bx >= bc[0] || b.by >= bc[1] || b.bz >= bc[2] {
            return h;
        }

        let x0 = b.bx * BRICK_SIZE;
        let y0 = b.by * BRICK_SIZE;
        let z0 = b.bz * BRICK_SIZE;
        let x1 = ((b.bx + 1) * BRICK_SIZE).min(self.dims[0]);
        let y1 = ((b.by + 1) * BRICK_SIZE).min(self.dims[1]);
        let z1 = ((b.bz + 1) * BRICK_SIZE).min(self.dims[2]);
        let lx_n = (x1 - x0) as usize;
        let ly_n = (y1 - y0) as usize;
        let lz_n = (z1 - z0) as usize;

        // 7-brick pointer cache replaces 1,400+ BTreeMap lookups with O(1) slice indexing.
        let nbh = BrickNeighborhood::fetch(self, b.bx, b.by, b.bz);

        // 1. Interior brick voxels (8-bit slot ID + exposed damage mask), tracking used palette slots.
        let mut used_slots = [false; 256];
        if let Some(center) = nbh.center {
            for lz in 0..lz_n {
                let z_base = lz << 6;
                for ly in 0..ly_n {
                    let yz_base = z_base + (ly << 3);
                    for lx in 0..lx_n {
                        let li = yz_base + lx;
                        let id = center.data[li];
                        if id != EMPTY_MATERIAL_ID {
                            used_slots[id as usize] = true;
                        }
                        let dmg = u64::from(center.is_damaged(li));
                        mix_u64(&mut h, ((id as u64) << 1) | dmg);
                    }
                }
            }
        } else {
            let empty_cells = lx_n * ly_n * lz_n;
            for _ in 0..empty_cells {
                mix_u64(&mut h, 0);
            }
        }

        // 1b. Palette definitions strictly for slots present in THIS brick so editing a custom
        // material only invalidates bricks that actually reference that slot!
        for slot in 1u8..=u8::MAX {
            if used_slots[slot as usize] {
                mix_u64(&mut h, self.palette.slot_hash(slot));
            }
        }

        // 2. 6-face 1-voxel neighbor halo (solid occupancy affects 6-neighbor culling & normals).
        let has_neg_x = x0 > 0;
        let has_pos_x = x1 < self.dims[0];
        for lz in 0..lz_n {
            for ly in 0..ly_n {
                let s_neg = has_neg_x && BrickNeighborhood::is_solid_in(nbh.neg_x, 7, ly, lz);
                let s_pos = has_pos_x && BrickNeighborhood::is_solid_in(nbh.pos_x, 0, ly, lz);
                mix_u64(&mut h, s_neg as u64);
                mix_u64(&mut h, s_pos as u64);
            }
        }
        let has_neg_y = y0 > 0;
        let has_pos_y = y1 < self.dims[1];
        for lz in 0..lz_n {
            for lx in 0..lx_n {
                let s_neg = has_neg_y && BrickNeighborhood::is_solid_in(nbh.neg_y, lx, 7, lz);
                let s_pos = has_pos_y && BrickNeighborhood::is_solid_in(nbh.pos_y, lx, 0, lz);
                mix_u64(&mut h, s_neg as u64);
                mix_u64(&mut h, s_pos as u64);
            }
        }
        let has_neg_z = z0 > 0;
        let has_pos_z = z1 < self.dims[2];
        for ly in 0..ly_n {
            for lx in 0..lx_n {
                let s_neg = has_neg_z && BrickNeighborhood::is_solid_in(nbh.neg_z, lx, ly, 7);
                let s_pos = has_pos_z && BrickNeighborhood::is_solid_in(nbh.pos_z, lx, ly, 0);
                mix_u64(&mut h, s_neg as u64);
                mix_u64(&mut h, s_pos as u64);
            }
        }

        h
    }

    /// Exact 3D Amanatides & Woo DDA raycast in volume local space.
    pub fn raycast_local(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<VoxelRaycastHit> {
        if self.dims[0] == 0
            || self.dims[1] == 0
            || self.dims[2] == 0
            || !origin.is_finite()
            || !dir.is_finite()
            || !max_dist.is_finite()
            || max_dist <= 0.0
            || !self.voxel_size.is_finite()
            || self.voxel_size <= 0.0
        {
            return None;
        }
        let dir_len_sq = dir.length_squared();
        if !dir_len_sq.is_finite() || dir_len_sq <= 1e-12 {
            return None;
        }
        let d = dir / dir_len_sq.sqrt();
        let (bmin, bmax) = self.local_bounds();

        // Slab intersection with the volume's outer AABB.
        const AXIS_EPS: f32 = 1e-9;
        let mut t_enter = f32::NEG_INFINITY;
        let mut t_exit = f32::INFINITY;
        let mut entry_normal = Vec3::Y;

        for axis in 0..3 {
            let o_a = origin[axis];
            let d_a = d[axis];
            let min_a = bmin[axis];
            let max_a = bmax[axis];
            if d_a.abs() <= AXIS_EPS {
                if o_a < min_a || o_a > max_a {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d_a;
                let mut t0 = (min_a - o_a) * inv_d;
                let mut t1 = (max_a - o_a) * inv_d;
                let mut n_sign = -1.0f32;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                    n_sign = 1.0;
                }
                if t0 > t_enter {
                    t_enter = t0;
                    let mut n = Vec3::ZERO;
                    n[axis] = n_sign;
                    entry_normal = n;
                }
                t_exit = t_exit.min(t1);
                if t_enter > t_exit {
                    return None;
                }
            }
        }

        let t_start = t_enter.max(0.0);
        if t_exit <= 0.0 || t_enter > max_dist || t_exit <= t_start {
            return None;
        }

        let vs = self.voxel_size;
        let p_start = origin + d * t_start;
        let g = (p_start - bmin) / vs;

        let mut ix = g.x.floor() as i32;
        let mut iy = g.y.floor() as i32;
        let mut iz = g.z.floor() as i32;

        // Nudge exact upper-face boundary landings cleanly inside the grid.
        if ix == self.dims[0] as i32 && d.x <= 0.0 {
            ix -= 1;
        }
        if iy == self.dims[1] as i32 && d.y <= 0.0 {
            iy -= 1;
        }
        if iz == self.dims[2] as i32 && d.z <= 0.0 {
            iz -= 1;
        }
        ix = ix.clamp(0, self.dims[0] as i32 - 1);
        iy = iy.clamp(0, self.dims[1] as i32 - 1);
        iz = iz.clamp(0, self.dims[2] as i32 - 1);

        // Check starting voxel immediately.
        let start_id = self.get_id(ix as u32, iy as u32, iz as u32);
        if start_id != EMPTY_MATERIAL_ID {
            let hit_normal = if t_enter > 0.0 { entry_normal } else { -d };
            return Some(VoxelRaycastHit {
                distance: t_start,
                position: p_start.to_array(),
                normal: hit_normal.to_array(),
                voxel: [ix as u32, iy as u32, iz as u32],
                material: self.palette.base_kind(start_id),
                material_id: start_id,
            });
        }

        let step_x = if d.x > AXIS_EPS {
            1
        } else if d.x < -AXIS_EPS {
            -1
        } else {
            0
        };
        let step_y = if d.y > AXIS_EPS {
            1
        } else if d.y < -AXIS_EPS {
            -1
        } else {
            0
        };
        let step_z = if d.z > AXIS_EPS {
            1
        } else if d.z < -AXIS_EPS {
            -1
        } else {
            0
        };

        let t_delta_x = if step_x != 0 {
            (vs / d.x).abs()
        } else {
            f32::INFINITY
        };
        let t_delta_y = if step_y != 0 {
            (vs / d.y).abs()
        } else {
            f32::INFINITY
        };
        let t_delta_z = if step_z != 0 {
            (vs / d.z).abs()
        } else {
            f32::INFINITY
        };

        let mut t_max_x = if step_x > 0 {
            ((bmin.x + (ix + 1) as f32 * vs - origin.x) / d.x).max(t_start)
        } else if step_x < 0 {
            ((bmin.x + ix as f32 * vs - origin.x) / d.x).max(t_start)
        } else {
            f32::INFINITY
        };
        let mut t_max_y = if step_y > 0 {
            ((bmin.y + (iy + 1) as f32 * vs - origin.y) / d.y).max(t_start)
        } else if step_y < 0 {
            ((bmin.y + iy as f32 * vs - origin.y) / d.y).max(t_start)
        } else {
            f32::INFINITY
        };
        let mut t_max_z = if step_z > 0 {
            ((bmin.z + (iz + 1) as f32 * vs - origin.z) / d.z).max(t_start)
        } else if step_z < 0 {
            ((bmin.z + iz as f32 * vs - origin.z) / d.z).max(t_start)
        } else {
            f32::INFINITY
        };

        let max_steps = (self.dims[0] + self.dims[1] + self.dims[2]) as usize + 4;
        for _ in 0..max_steps {
            let (t_curr, hit_normal) = if t_max_x <= t_max_y && t_max_x <= t_max_z {
                let t = t_max_x;
                ix += step_x;
                t_max_x += t_delta_x;
                (t, Vec3::new(-(step_x as f32), 0.0, 0.0))
            } else if t_max_y <= t_max_z {
                let t = t_max_y;
                iy += step_y;
                t_max_y += t_delta_y;
                (t, Vec3::new(0.0, -(step_y as f32), 0.0))
            } else {
                let t = t_max_z;
                iz += step_z;
                t_max_z += t_delta_z;
                (t, Vec3::new(0.0, 0.0, -(step_z as f32)))
            };

            if t_curr > max_dist || !t_curr.is_finite() {
                return None;
            }
            if ix < 0
                || iy < 0
                || iz < 0
                || ix >= self.dims[0] as i32
                || iy >= self.dims[1] as i32
                || iz >= self.dims[2] as i32
            {
                return None;
            }

            let hit_id = self.get_id(ix as u32, iy as u32, iz as u32);
            if hit_id != EMPTY_MATERIAL_ID {
                return Some(VoxelRaycastHit {
                    distance: t_curr,
                    position: (origin + d * t_curr).to_array(),
                    normal: hit_normal.to_array(),
                    voxel: [ix as u32, iy as u32, iz as u32],
                    material: self.palette.base_kind(hit_id),
                    material_id: hit_id,
                });
            }
        }

        None
    }
}

/// Serializable inspection summary for editor UI, CLI, and agent RPC queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DestructInspectSnapshot {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub initial_solid_count: usize,
    pub current_solid_count: usize,
    pub integrity: f32,
    pub total_mass: f32,
    pub center_of_mass: [f32; 3],
    pub brick_counts: [u32; 3],
    pub override_count: usize,
    pub generation: u32,
    pub anchor_policy: AnchorPolicy,
    pub fingerprint: u64,
    #[serde(default)]
    pub recipe_kind: String,
    #[serde(default)]
    pub asset_uri: Option<String>,
    #[serde(default)]
    pub custom_material_count: usize,
    #[serde(default)]
    pub used_material_ids: Vec<u8>,
}

/// Hydrated external voxel asset payload (populated by `engine-assets` / `engine-scene` for `VoxelRecipe::AssetRef`).
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedVoxelAsset {
    pub uri: String,
    pub asset_hash: u64,
    pub base_volume: VoxelVolume,
}

fn default_voxel_size() -> f32 {
    DEFAULT_VOXEL_SIZE
}

fn default_micro_debris_threshold() -> usize {
    12
}

fn default_max_spawned_islands() -> usize {
    6
}

fn default_splat_scale() -> f32 {
    1.05
}

fn default_outline_group_id() -> u16 {
    1
}

/// ECS-ready destructible voxel component with RON-friendly sparse damage overrides and
/// an optional 255-slot custom material `VoxelPalette`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct DestructibleVoxelComp {
    pub recipe: VoxelRecipe,
    #[serde(default = "default_voxel_size")]
    pub voxel_size: f32,
    pub anchor_policy: AnchorPolicy,
    #[serde(default = "default_micro_debris_threshold")]
    pub micro_debris_threshold: usize,
    #[serde(default = "default_max_spawned_islands")]
    pub max_spawned_islands: usize,
    #[serde(default = "default_splat_scale")]
    pub splat_scale: f32,
    #[serde(default = "default_outline_group_id")]
    pub outline_group_id: u16,
    /// Entity-level custom material palette (slots `1..=255`).
    /// For `VoxelRecipe::AssetRef`, entries act as delta overrides layered on top of the asset's base palette.
    #[serde(default)]
    pub palette: VoxelPalette,
    /// Sparse map of `linear_voxel_index -> VoxelMaterialId (0..=255)` for compact RON persistence.
    pub sparse_overrides: BTreeMap<u32, u8>,
    /// Fracture generation (`0` for original structure, `1+` for detached debris fragments).
    pub generation: u32,
    #[serde(skip)]
    pub resolved_asset: Option<ResolvedVoxelAsset>,
    #[serde(skip)]
    pub cached_volume: Option<Arc<VoxelVolume>>,
    #[serde(skip)]
    pub cached_fingerprint: u64,
}

impl Default for DestructibleVoxelComp {
    fn default() -> Self {
        Self::new(VoxelRecipe::default(), DEFAULT_VOXEL_SIZE)
    }
}

impl DestructibleVoxelComp {
    pub fn new(recipe: VoxelRecipe, voxel_size: f32) -> Self {
        Self {
            recipe,
            voxel_size: sanitize_voxel_size(voxel_size),
            anchor_policy: AnchorPolicy::BottomLayer,
            micro_debris_threshold: default_micro_debris_threshold(),
            max_spawned_islands: default_max_spawned_islands(),
            splat_scale: default_splat_scale(),
            outline_group_id: default_outline_group_id(),
            palette: VoxelPalette::default(),
            sparse_overrides: BTreeMap::new(),
            generation: 0,
            resolved_asset: None,
            cached_volume: None,
            cached_fingerprint: 0,
        }
    }

    pub fn with_anchor_policy(mut self, anchor_policy: AnchorPolicy) -> Self {
        self.anchor_policy = anchor_policy;
        self.reset_runtime_state();
        self
    }

    pub fn with_palette(mut self, palette: VoxelPalette) -> Self {
        self.palette = palette;
        self.reset_runtime_state();
        self
    }

    /// Inject a hydrated external voxel asset base volume (for `VoxelRecipe::AssetRef`).
    pub fn set_resolved_asset(&mut self, asset: ResolvedVoxelAsset) {
        let changed = self
            .resolved_asset
            .as_ref()
            .map(|prev| prev.uri != asset.uri || prev.asset_hash != asset.asset_hash)
            .unwrap_or(true);
        self.resolved_asset = Some(asset);
        if changed {
            self.reset_runtime_state();
        }
    }

    /// Clear any cached external asset hydration so the next sync reloads from disk/VFS.
    pub fn clear_resolved_asset(&mut self) {
        self.resolved_asset = None;
        self.reset_runtime_state();
    }

    /// Return `Some((uri, max_dim, preserve_palette))` when this component references an external
    /// voxel asset that is missing or stale relative to `self.resolved_asset`.
    pub fn external_asset_spec(&self) -> Option<(&str, u32, bool)> {
        match &self.recipe {
            VoxelRecipe::AssetRef {
                uri,
                max_dim,
                preserve_palette,
            } => Some((uri.as_str(), *max_dim, *preserve_palette)),
            _ => None,
        }
    }

    /// Return the external asset URI if this component has an unhydrated `AssetRef`.
    pub fn needs_asset_hydration(&self) -> Option<&str> {
        let (uri, _, _) = self.external_asset_spec()?;
        let hydrated_matches = self
            .resolved_asset
            .as_ref()
            .map(|a| a.uri == uri)
            .unwrap_or(false);
        if hydrated_matches { None } else { Some(uri) }
    }

    /// Resolve the merged effective palette (`built-in 1..7 < asset base palette < entity overrides`).
    pub fn effective_palette(&self) -> VoxelPalette {
        if let VoxelRecipe::AssetRef { uri, .. } = &self.recipe
            && let Some(ref resolved) = self.resolved_asset
            && resolved.uri == *uri
        {
            return resolved.base_volume.palette.merged_with_override(&self.palette);
        }
        self.palette.clone()
    }

    /// Convert any recipe (including `AssetRef` or built-in presets) into an inline,
    /// self-contained `VoxelRecipe::SparseCompressed` snapshot preserving current palette & voxels.
    pub fn bake_to_inline_compressed(&mut self) {
        let vol = self.volume_cow().into_owned();
        let used = vol.used_material_ids();
        self.palette = vol.palette.compact_for_used_ids(&used);
        self.recipe = VoxelRecipe::from_volume_compressed(&vol);
        self.sparse_overrides.clear();
        self.resolved_asset = None;
        self.reset_runtime_state();
    }

    /// Wrap a detached `DebrisIsland`'s cropped `VoxelVolume` into a free-floating,
    /// serializable, secondarily-destructible component using compact `SparseCompressed` encoding
    /// and preserving the island's custom `VoxelPalette`.
    pub fn from_fragment_volume(
        mut vol: VoxelVolume,
        splat_scale: f32,
        outline_group_id: u16,
        generation: u32,
    ) -> Self {
        vol.anchor_policy = AnchorPolicy::NoneFreeFloating;
        let used = vol.used_material_ids();
        let compact_palette = vol.palette.compact_for_used_ids(&used);
        vol.palette = compact_palette.clone();
        let recipe = VoxelRecipe::from_volume_compressed(&vol);
        let mut comp = Self {
            recipe,
            voxel_size: sanitize_voxel_size(vol.voxel_size),
            anchor_policy: AnchorPolicy::NoneFreeFloating,
            micro_debris_threshold: default_micro_debris_threshold(),
            max_spawned_islands: default_max_spawned_islands(),
            splat_scale: if splat_scale.is_finite() && splat_scale > 0.0 {
                splat_scale.clamp(0.25, 3.0)
            } else {
                default_splat_scale()
            },
            outline_group_id,
            palette: compact_palette,
            sparse_overrides: BTreeMap::new(),
            generation,
            resolved_asset: None,
            cached_volume: None,
            cached_fingerprint: 0,
        };
        let fp = comp.compute_fingerprint();
        comp.cached_fingerprint = fp;
        comp.cached_volume = Some(Arc::new(vol));
        comp
    }

    /// Clear transient runtime caches (safe for Edit/Play snapshot restore).
    pub fn reset_runtime_state(&mut self) {
        self.cached_volume = None;
        self.cached_fingerprint = 0;
    }

    /// Zero-allocation deterministic fingerprint of recipe, voxel size, anchor policy, and sparse overrides.
    pub fn compute_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        #[inline]
        fn mix_bytes(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        #[inline]
        fn mix_u32(h: &mut u64, v: u32) {
            mix_bytes(h, &v.to_le_bytes());
        }
        #[inline]
        fn mix_f32(h: &mut u64, v: f32) {
            let bits = if v.is_finite() { v.to_bits() } else { 0 };
            mix_u32(h, bits);
        }

        match &self.recipe {
            VoxelRecipe::Watchtower {
                width,
                height,
                depth,
            } => {
                mix_bytes(&mut h, &[1]);
                mix_u32(&mut h, *width);
                mix_u32(&mut h, *height);
                mix_u32(&mut h, *depth);
            }
            VoxelRecipe::WoodenBridge {
                length,
                width,
                thickness,
                pillar_height,
            } => {
                mix_bytes(&mut h, &[2]);
                mix_u32(&mut h, *length);
                mix_u32(&mut h, *width);
                mix_u32(&mut h, *thickness);
                mix_u32(&mut h, *pillar_height);
            }
            VoxelRecipe::StoneWall {
                width,
                height,
                depth,
                arch_opening,
            } => {
                mix_bytes(&mut h, &[3, u8::from(*arch_opening)]);
                mix_u32(&mut h, *width);
                mix_u32(&mut h, *height);
                mix_u32(&mut h, *depth);
            }
            VoxelRecipe::CrateStack {
                width,
                height,
                depth,
            } => {
                mix_bytes(&mut h, &[4]);
                mix_u32(&mut h, *width);
                mix_u32(&mut h, *height);
                mix_u32(&mut h, *depth);
            }
            VoxelRecipe::OilBarrel { radius_vox, height } => {
                mix_bytes(&mut h, &[5]);
                mix_u32(&mut h, *radius_vox);
                mix_u32(&mut h, *height);
            }
            VoxelRecipe::FromSdf {
                shape,
                dims,
                material,
            } => {
                mix_bytes(&mut h, &[6, *material as u8]);
                for d in dims {
                    mix_u32(&mut h, *d);
                }
                match shape {
                    engine_splat::sdf::SdfShape::Sphere { radius } => {
                        mix_bytes(&mut h, &[1]);
                        mix_f32(&mut h, *radius);
                    }
                    engine_splat::sdf::SdfShape::Box { half_extents } => {
                        mix_bytes(&mut h, &[2]);
                        for c in half_extents {
                            mix_f32(&mut h, *c);
                        }
                    }
                    engine_splat::sdf::SdfShape::RoundBox {
                        half_extents,
                        radius,
                    } => {
                        mix_bytes(&mut h, &[3]);
                        for c in half_extents {
                            mix_f32(&mut h, *c);
                        }
                        mix_f32(&mut h, *radius);
                    }
                    engine_splat::sdf::SdfShape::Ellipsoid { radii } => {
                        mix_bytes(&mut h, &[4]);
                        for c in radii {
                            mix_f32(&mut h, *c);
                        }
                    }
                    engine_splat::sdf::SdfShape::Cylinder {
                        radius,
                        half_height,
                    } => {
                        mix_bytes(&mut h, &[5]);
                        mix_f32(&mut h, *radius);
                        mix_f32(&mut h, *half_height);
                    }
                    engine_splat::sdf::SdfShape::Capsule {
                        radius,
                        half_height,
                    } => {
                        mix_bytes(&mut h, &[6]);
                        mix_f32(&mut h, *radius);
                        mix_f32(&mut h, *half_height);
                    }
                    engine_splat::sdf::SdfShape::Torus {
                        major_radius,
                        minor_radius,
                    } => {
                        mix_bytes(&mut h, &[7]);
                        mix_f32(&mut h, *major_radius);
                        mix_f32(&mut h, *minor_radius);
                    }
                    engine_splat::sdf::SdfShape::Cone { radius, height } => {
                        mix_bytes(&mut h, &[8]);
                        mix_f32(&mut h, *radius);
                        mix_f32(&mut h, *height);
                    }
                    engine_splat::sdf::SdfShape::RoundedCone { r1, r2, height } => {
                        mix_bytes(&mut h, &[9]);
                        mix_f32(&mut h, *r1);
                        mix_f32(&mut h, *r2);
                        mix_f32(&mut h, *height);
                    }
                    engine_splat::sdf::SdfShape::HexPrism {
                        radius,
                        half_height,
                    } => {
                        mix_bytes(&mut h, &[10]);
                        mix_f32(&mut h, *radius);
                        mix_f32(&mut h, *half_height);
                    }
                    engine_splat::sdf::SdfShape::Pyramid { half_width, height } => {
                        mix_bytes(&mut h, &[11]);
                        mix_f32(&mut h, *half_width);
                        mix_f32(&mut h, *height);
                    }
                    engine_splat::sdf::SdfShape::Link { length, r1, r2 } => {
                        mix_bytes(&mut h, &[12]);
                        mix_f32(&mut h, *length);
                        mix_f32(&mut h, *r1);
                        mix_f32(&mut h, *r2);
                    }
                    engine_splat::sdf::SdfShape::SplineTube {
                        points,
                        radii,
                        closed,
                    } => {
                        mix_bytes(&mut h, &[13, u8::from(*closed)]);
                        mix_u32(&mut h, points.len() as u32);
                        for p in points {
                            for c in p {
                                mix_f32(&mut h, *c);
                            }
                        }
                        mix_u32(&mut h, radii.len() as u32);
                        for r in radii {
                            mix_f32(&mut h, *r);
                        }
                    }
                    engine_splat::sdf::SdfShape::LatheProfile { points } => {
                        mix_bytes(&mut h, &[14]);
                        mix_u32(&mut h, points.len() as u32);
                        for p in points {
                            mix_f32(&mut h, p[0]);
                            mix_f32(&mut h, p[1]);
                        }
                    }
                    engine_splat::sdf::SdfShape::ExtrudePolygon {
                        points,
                        half_depth,
                        bevel,
                    } => {
                        mix_bytes(&mut h, &[15]);
                        mix_f32(&mut h, *half_depth);
                        mix_f32(&mut h, *bevel);
                        mix_u32(&mut h, points.len() as u32);
                        for p in points {
                            mix_f32(&mut h, p[0]);
                            mix_f32(&mut h, p[1]);
                        }
                    }
                    engine_splat::sdf::SdfShape::SplineSweep { spline, cap_ends, .. } => {
                        mix_bytes(&mut h, &[16, *cap_ends as u8]);
                        mix_bytes(&mut h, &spline.content_hash().to_le_bytes());
                    }
                    engine_splat::sdf::SdfShape::TextExtrude {
                        text,
                        font_path,
                        size,
                        depth,
                        bevel,
                        letter_spacing,
                        align,
                    } => {
                        mix_bytes(&mut h, &[17, *align as u8]);
                        mix_bytes(&mut h, text.as_bytes());
                        if let Some(fp) = font_path {
                            mix_bytes(&mut h, fp.as_bytes());
                        }
                        mix_f32(&mut h, *size);
                        mix_f32(&mut h, *depth);
                        mix_f32(&mut h, *bevel);
                        mix_f32(&mut h, *letter_spacing);
                    }
                }
            }
            VoxelRecipe::Custom { dims, cells } => {
                mix_bytes(&mut h, &[7]);
                for d in dims {
                    mix_u32(&mut h, *d);
                }
                mix_bytes(&mut h, &(cells.len() as u64).to_le_bytes());
                mix_bytes(&mut h, cells);
            }
            VoxelRecipe::SparseCompressed {
                dims,
                encoding,
                payload_b64,
            } => {
                mix_bytes(&mut h, &[8, *encoding as u8]);
                for d in dims {
                    mix_u32(&mut h, *d);
                }
                mix_bytes(&mut h, &(payload_b64.len() as u64).to_le_bytes());
                mix_bytes(&mut h, payload_b64.as_bytes());
            }
            VoxelRecipe::AssetRef {
                uri,
                max_dim,
                preserve_palette,
            } => {
                mix_bytes(&mut h, &[9, u8::from(*preserve_palette)]);
                mix_u32(&mut h, *max_dim);
                mix_bytes(&mut h, uri.as_bytes());
                if let Some(ref resolved) = self.resolved_asset
                    && resolved.uri == *uri
                {
                    mix_bytes(&mut h, &resolved.asset_hash.to_le_bytes());
                }
            }
        }
        mix_bytes(&mut h, &self.palette.content_hash().to_le_bytes());
        mix_bytes(&mut h, &sanitize_voxel_size(self.voxel_size).to_bits().to_le_bytes());
        match &self.anchor_policy {
            AnchorPolicy::BottomLayer => mix_bytes(&mut h, &[1]),
            AnchorPolicy::NoneFreeFloating => mix_bytes(&mut h, &[2]),
            AnchorPolicy::ExplicitCoords { coords } => {
                mix_bytes(&mut h, &[3]);
                mix_bytes(&mut h, &(coords.len() as u64).to_le_bytes());
                for c in coords {
                    mix_u32(&mut h, c[0]);
                    mix_u32(&mut h, c[1]);
                    mix_u32(&mut h, c[2]);
                }
            }
        }
        mix_bytes(&mut h, &(self.sparse_overrides.len() as u64).to_le_bytes());
        for (&idx, &mat) in &self.sparse_overrides {
            mix_bytes(&mut h, &idx.to_le_bytes());
            mix_bytes(&mut h, &[mat]);
        }
        h
    }

    /// Build the pristine base `VoxelVolume` (before `sparse_overrides`), resolving `AssetRef`
    /// hydration and merging `self.palette` overrides.
    pub(crate) fn build_base_volume(&self) -> VoxelVolume {
        let vs = sanitize_voxel_size(self.voxel_size);
        if let VoxelRecipe::AssetRef { uri, .. } = &self.recipe
            && let Some(ref resolved) = self.resolved_asset
            && resolved.uri == *uri
        {
            let mut vol = resolved.base_volume.clone();
            vol.voxel_size = vs;
            vol.anchor_policy = self.anchor_policy.clone();
            vol.palette = vol.palette.merged_with_override(&self.palette);
            return vol;
        }
        build_recipe_volume_with_palette(
            &self.recipe,
            vs,
            self.anchor_policy.clone(),
            self.palette.clone(),
        )
    }

    /// Materialize the current `VoxelVolume` from `recipe` + `palette` + `sparse_overrides`.
    pub(crate) fn build_volume_with_overrides(&self) -> VoxelVolume {
        let mut vol = self.build_base_volume();
        let total = vol.total_cells();
        let mut carved_coords: Vec<[u32; 3]> = Vec::new();

        for (&idx_u32, &mat_u8) in &self.sparse_overrides {
            let idx = idx_u32 as usize;
            if idx >= total {
                continue;
            }
            let Some([x, y, z]) = vol.coords_from_index(idx) else {
                continue;
            };
            let prev = vol.get_id(x, y, z);
            vol.set_id(x, y, z, mat_u8);
            if prev != EMPTY_MATERIAL_ID && mat_u8 == EMPTY_MATERIAL_ID {
                carved_coords.push([x, y, z]);
            }
        }

        for [x, y, z] in carved_coords {
            for [dx, dy, dz] in NEIGHBORS_6 {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                let nz = z as i32 + dz;
                if vol.is_solid_i32(nx, ny, nz) {
                    vol.set_exposed_damage(nx as u32, ny as u32, nz as u32, true);
                }
            }
        }

        vol
    }

    /// Ensure `cached_volume` is up-to-date and return a shared reference.
    pub fn ensure_volume(&mut self) -> &VoxelVolume {
        let fp = self.compute_fingerprint();
        if self.cached_volume.is_none() || self.cached_fingerprint != fp {
            self.cached_volume = Some(Arc::new(self.build_volume_with_overrides()));
            self.cached_fingerprint = fp;
        }
        self.cached_volume.as_deref().unwrap()
    }

    /// Ensure `cached_volume` is up-to-date and return a mutable reference.
    pub(crate) fn ensure_volume_mut(&mut self) -> &mut VoxelVolume {
        let fp = self.compute_fingerprint();
        if self.cached_volume.is_none() || self.cached_fingerprint != fp {
            self.cached_volume = Some(Arc::new(self.build_volume_with_overrides()));
            self.cached_fingerprint = fp;
        }
        Arc::make_mut(self.cached_volume.as_mut().unwrap())
    }

    /// Share the cached volume via O(1) `Arc::clone` if fresh, or build a fresh volume otherwise.
    pub fn volume_arc(&self) -> Arc<VoxelVolume> {
        let fp = self.compute_fingerprint();
        if self.cached_fingerprint == fp
            && let Some(ref vol) = self.cached_volume
        {
            return Arc::clone(vol);
        }
        Arc::new(self.build_volume_with_overrides())
    }

    /// Borrow the cached volume if fresh, or build an owned copy without mutating `self`.
    pub fn volume_cow(&self) -> Cow<'_, VoxelVolume> {
        let fp = self.compute_fingerprint();
        if self.cached_fingerprint == fp
            && let Some(ref vol) = self.cached_volume
        {
            return Cow::Borrowed(vol.as_ref());
        }
        Cow::Owned(self.build_volume_with_overrides())
    }

    /// Structural integrity ratio `current_solids / initial_solids` in `[0.0, 1.0]`.
    pub fn integrity(&self) -> f32 {
        let initial = self.build_base_volume().solid_count();
        if initial == 0 {
            return 0.0;
        }
        let current = self.volume_cow().solid_count();
        (current as f32 / initial as f32).clamp(0.0, 1.0)
    }

    /// Build a complete diagnostic snapshot of this destructible structure.
    pub fn inspect_snapshot(&self) -> DestructInspectSnapshot {
        let initial_solid_count = self.build_base_volume().solid_count();
        let vol = self.volume_cow();
        let current_solid_count = vol.solid_count();
        let integrity = if initial_solid_count == 0 {
            0.0
        } else {
            (current_solid_count as f32 / initial_solid_count as f32).clamp(0.0, 1.0)
        };
        let (total_mass, com) = vol.compute_mass_and_com();
        let used_flags = vol.used_material_ids();
        let used_material_ids: Vec<u8> = (1u8..=u8::MAX)
            .filter(|&id| used_flags[id as usize])
            .collect();
        let asset_uri = match &self.recipe {
            VoxelRecipe::AssetRef { uri, .. } => Some(uri.clone()),
            _ => None,
        };
        DestructInspectSnapshot {
            dims: vol.dims,
            voxel_size: vol.voxel_size,
            initial_solid_count,
            current_solid_count,
            integrity,
            total_mass,
            center_of_mass: com.to_array(),
            brick_counts: vol.brick_counts(),
            override_count: self.sparse_overrides.len(),
            generation: self.generation,
            anchor_policy: self.anchor_policy.clone(),
            fingerprint: self.compute_fingerprint(),
            recipe_kind: self.recipe.kind_name().to_string(),
            asset_uri,
            custom_material_count: vol.palette.len(),
            used_material_ids,
        }
    }
}
