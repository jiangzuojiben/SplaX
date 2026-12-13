//! `.cvol` Smolder-inspired Single-Level Sparse Brick Runtime Volume Format.
//!
//! Layout inspired by Alexander Mueller's *Smolder* (SIGGRAPH 2026, Slides 53-62, 95-96):
//! - Upgraded `u32` indirection indices (`0xFFFF_FFFF` = empty) to avoid the 65,535 brick cap.
//! - `4x4x4` logical voxels stored as `5x5x5` (+1 positive border halo) for branchless in-brick trilinear filtering.
//! - 4-bit block compression per brick with `BrickMetaGpu` `(min, max)` f16/u16 endpoints (64B density + optional 64B temperature).
//! - `4x4x2` bricks packed into 1 `u32` Occupancy Bitmask Grid for Amanatides-Woo 3D DDA empty-space skipping.
//! - `8x8x8` bricks per 1-byte prebaked GI Occlusion Grid to prevent flat GI inside dense smoke/clouds.
//! - Multi-mip support (Mip 0 full-res + Mip 1 half-res, ~80-85% VRAM reduction for low-end / distant LOD).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

pub const CVOL_MAGIC: [u8; 4] = *b"CVOL";
pub const CVOL_VERSION: u32 = 1;

pub const BRICK_LOGICAL_DIM: u32 = 4;
pub const BRICK_PADDED_DIM: u32 = 5;
pub const BRICK_VOXELS_PADDED: usize = 125; // 5 * 5 * 5
/// 125 nibbles = 63 bytes, padded to 64 bytes = 16 u32 words per channel per brick.
pub const BRICK_DATA_U32S_4BIT: usize = 16;
pub const EMPTY_BRICK_INDEX: u32 = 0xFFFF_FFFF;

/// Bitmask group dimensions: 4 * 4 * 2 = 32 bricks per u32 bitmask word.
pub const BITMASK_GROUP_X: u32 = 4;
pub const BITMASK_GROUP_Y: u32 = 4;
pub const BITMASK_GROUP_Z: u32 = 2;

/// GI Occlusion block size in bricks (8x8x8 bricks = 32x32x32 voxels per occlusion texel).
pub const GI_OCC_BRICKS_PER_CELL: u32 = 8;

/// 8-byte GPU brick metadata for 4-bit block decompression (density + optional temperature/emissive).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct BrickMetaGpu {
    /// Lower 16 bits = min density (unorm16 in [0, 1]), upper 16 bits = max density (unorm16 in [0, 1]).
    pub density_min_max: u32,
    /// Lower 16 bits = min temperature (unorm16), upper 16 bits = max temperature (unorm16). 0 = no temp.
    pub temp_min_max: u32,
}

impl BrickMetaGpu {
    #[inline]
    pub fn pack_unorm16_pair(min_v: f32, max_v: f32) -> u32 {
        let lo = (min_v.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let hi = (max_v.clamp(0.0, 1.0) * 65535.0).round() as u32;
        (lo & 0xFFFF) | ((hi & 0xFFFF) << 16)
    }

    #[inline]
    pub fn unpack_unorm16_pair(packed: u32) -> (f32, f32) {
        let lo = (packed & 0xFFFF) as f32 / 65535.0;
        let hi = ((packed >> 16) & 0xFFFF) as f32 / 65535.0;
        (lo, hi)
    }

    #[inline]
    pub fn density_range(self) -> (f32, f32) {
        Self::unpack_unorm16_pair(self.density_min_max)
    }

    #[inline]
    pub fn temp_range(self) -> (f32, f32) {
        Self::unpack_unorm16_pair(self.temp_min_max)
    }
}

/// One frame of sparse brick data at a specific mip level.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SparseVolumeFrame {
    /// Tight active bounding box in normalized local volume space `[-0.5, 0.5]^3`.
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// Logical voxel dimensions `(vx, vy, vz)`.
    pub voxel_dims: [u32; 3],
    /// Brick grid dimensions `ceil(voxel_dims / 4)`.
    pub brick_dims: [u32; 3],
    /// Occupancy bitmask grid dimensions `ceil(brick_dims / (4, 4, 2))`.
    pub bitmask_dims: [u32; 3],
    /// GI occlusion grid dimensions `ceil(brick_dims / 8)`.
    pub gi_occ_dims: [u32; 3],
    /// Number of non-empty bricks in this frame.
    pub brick_count: u32,
    /// Whether temperature/emissive 4-bit bricks are stored alongside density bricks.
    pub has_temperature: bool,
    /// `bitmask_dims.x * bitmask_dims.y * bitmask_dims.z` words (1 bit per brick in `4x4x2` groups).
    pub bitmask_grid: Vec<u32>,
    /// `brick_dims.x * brick_dims.y * brick_dims.z` entries (`0..brick_count` or `EMPTY_BRICK_INDEX`).
    pub indirection_grid: Vec<u32>,
    /// `gi_occ_dims.x * gi_occ_dims.y * gi_occ_dims.z` packed u8 occlusion values (`0..255` -> `[0, 1]`).
    pub gi_occlusion_grid: Vec<u8>,
    /// `brick_count` metadata entries (8 bytes each).
    pub brick_meta: Vec<BrickMetaGpu>,
    /// Packed 4-bit brick voxel data: `brick_count * 16` u32s for density,
    /// followed by `brick_count * 16` u32s for temperature if `has_temperature == true`.
    pub brick_data: Vec<u32>,
}

impl SparseVolumeFrame {
    pub fn memory_bytes(&self) -> usize {
        self.bitmask_grid.len() * 4
            + self.indirection_grid.len() * 4
            + self.gi_occlusion_grid.len()
            + self.brick_meta.len() * std::mem::size_of::<BrickMetaGpu>()
            + self.brick_data.len() * 4
    }

    /// Pack `gi_occlusion_grid` bytes into little-endian `u32` words for WGSL storage buffer upload.
    pub fn gi_occlusion_u32_words(&self) -> Vec<u32> {
        let word_count = self.gi_occlusion_grid.len().div_ceil(4).max(1);
        let mut out = vec![0u32; word_count];
        for (i, &b) in self.gi_occlusion_grid.iter().enumerate() {
            out[i >> 2] |= (b as u32) << ((i & 3) * 8);
        }
        out
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct FrameIdentity {
    brick_data_ptr: usize,
    brick_data_len: usize,
    indirection_ptr: usize,
    indirection_len: usize,
    brick_count: u32,
    voxel_dims: [u32; 3],
}

impl FrameIdentity {
    #[inline]
    fn of(frame: &SparseVolumeFrame) -> Self {
        Self {
            brick_data_ptr: frame.brick_data.as_ptr() as usize,
            brick_data_len: frame.brick_data.len(),
            indirection_ptr: frame.indirection_grid.as_ptr() as usize,
            indirection_len: frame.indirection_grid.len(),
            brick_count: frame.brick_count,
            voxel_dims: frame.voxel_dims,
        }
    }
}

type MipFrameArcSlots = Vec<Option<(FrameIdentity, Arc<SparseVolumeFrame>)>>;
static MIP_FRAME_ARC_CACHE: OnceLock<RwLock<HashMap<usize, MipFrameArcSlots>>> = OnceLock::new();

/// Complete mip level (all animation frames at one voxel resolution).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolumeMipLevel {
    pub voxel_size: f32,
    pub frames: Vec<SparseVolumeFrame>,
}

impl VolumeMipLevel {
    pub fn total_memory_bytes(&self) -> usize {
        self.frames.iter().map(SparseVolumeFrame::memory_bytes).sum()
    }

    /// Return a cached `Arc<SparseVolumeFrame>` for `idx` in O(1) without cloning brick buffers
    /// every render frame. Works through shared `&VolumeMipLevel` (e.g. `Arc<VolumeAsset>`), and
    /// automatically evicts entries when `VolumeMipLevel` is dropped.
    pub fn frame_arc(&self, idx: usize) -> Option<Arc<SparseVolumeFrame>> {
        let frame = self.frames.get(idx)?;
        let key = self.frames.as_ptr() as usize;
        let sig = FrameIdentity::of(frame);
        let cache = MIP_FRAME_ARC_CACHE.get_or_init(|| RwLock::new(HashMap::new()));

        if let Ok(map) = cache.read() {
            if let Some(slots) = map.get(&key) {
                if let Some(Some((cached_sig, arc))) = slots.get(idx) {
                    if *cached_sig == sig {
                        return Some(Arc::clone(arc));
                    }
                }
            }
        }

        let arc = Arc::new(frame.clone());
        if let Ok(mut map) = cache.write() {
            let slots = map.entry(key).or_default();
            if slots.len() < self.frames.len() {
                slots.resize_with(self.frames.len(), || None);
            } else if slots.len() > self.frames.len() {
                slots.truncate(self.frames.len());
            }
            if let Some(Some((cached_sig, existing))) = slots.get(idx) {
                if *cached_sig == sig {
                    return Some(Arc::clone(existing));
                }
            }
            slots[idx] = Some((sig, Arc::clone(&arc)));
        }
        Some(arc)
    }

    /// Explicitly clear cached `Arc<SparseVolumeFrame>` handles for this mip level
    /// (useful if `self.frames` is mutated in place).
    pub fn clear_frame_arc_cache(&self) {
        if self.frames.capacity() == 0 {
            return;
        }
        let Some(cache) = MIP_FRAME_ARC_CACHE.get() else {
            return;
        };
        let key = self.frames.as_ptr() as usize;
        let removed = cache.write().ok().and_then(|mut map| map.remove(&key));
        drop(removed);
    }
}

impl Drop for VolumeMipLevel {
    fn drop(&mut self) {
        self.clear_frame_arc_cache();
    }
}

/// Full `.cvol` multi-frame, multi-mip sparse volumetric asset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolumeAsset {
    pub name: String,
    pub frame_rate: f32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// Mip 0 = full resolution; Mip 1 = half resolution (~80-85% smaller VRAM).
    pub mips: Vec<VolumeMipLevel>,
}

impl VolumeAsset {
    pub fn frame_count(&self) -> usize {
        self.mips.first().map(|m| m.frames.len()).unwrap_or(0)
    }

    pub fn mip(&self, level: usize) -> Option<&VolumeMipLevel> {
        self.mips.get(level).or_else(|| self.mips.first())
    }

    pub fn frame_at(&self, mip_level: usize, frame_idx: usize) -> Option<&SparseVolumeFrame> {
        let mip = self.mip(mip_level)?;
        if mip.frames.is_empty() {
            return None;
        }
        Some(&mip.frames[frame_idx % mip.frames.len()])
    }

    /// Zero-copy cached `Arc<SparseVolumeFrame>` accessor mirroring `frame_at`.
    pub fn frame_arc_at(&self, mip_level: usize, frame_idx: usize) -> Option<Arc<SparseVolumeFrame>> {
        let mip = self.mip(mip_level)?;
        if mip.frames.is_empty() {
            return None;
        }
        mip.frame_arc(frame_idx % mip.frames.len())
    }

    pub fn bounds_vec3(&self) -> (Vec3, Vec3) {
        (Vec3::from(self.bounds_min), Vec3::from(self.bounds_max))
    }

    /// Serialize to compact binary `.cvol` format (little-endian).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(&CVOL_MAGIC);
        write_u32(&mut buf, CVOL_VERSION);
        let name_bytes = self.name.as_bytes();
        write_u32(&mut buf, name_bytes.len() as u32);
        buf.extend_from_slice(name_bytes);
        write_f32(&mut buf, self.frame_rate);
        for v in self.bounds_min {
            write_f32(&mut buf, v);
        }
        for v in self.bounds_max {
            write_f32(&mut buf, v);
        }
        write_u32(&mut buf, self.mips.len() as u32);
        for mip in &self.mips {
            write_f32(&mut buf, mip.voxel_size);
            write_u32(&mut buf, mip.frames.len() as u32);
            for f in &mip.frames {
                for v in f.bounds_min {
                    write_f32(&mut buf, v);
                }
                for v in f.bounds_max {
                    write_f32(&mut buf, v);
                }
                for v in f.voxel_dims {
                    write_u32(&mut buf, v);
                }
                for v in f.brick_dims {
                    write_u32(&mut buf, v);
                }
                for v in f.bitmask_dims {
                    write_u32(&mut buf, v);
                }
                for v in f.gi_occ_dims {
                    write_u32(&mut buf, v);
                }
                write_u32(&mut buf, f.brick_count);
                write_u32(&mut buf, u32::from(f.has_temperature));

                write_u32(&mut buf, f.bitmask_grid.len() as u32);
                for &w in &f.bitmask_grid {
                    write_u32(&mut buf, w);
                }
                write_u32(&mut buf, f.indirection_grid.len() as u32);
                for &w in &f.indirection_grid {
                    write_u32(&mut buf, w);
                }
                write_u32(&mut buf, f.gi_occlusion_grid.len() as u32);
                buf.extend_from_slice(&f.gi_occlusion_grid);
                write_u32(&mut buf, f.brick_meta.len() as u32);
                for m in &f.brick_meta {
                    write_u32(&mut buf, m.density_min_max);
                    write_u32(&mut buf, m.temp_min_max);
                }
                write_u32(&mut buf, f.brick_data.len() as u32);
                for &w in &f.brick_data {
                    write_u32(&mut buf, w);
                }
            }
        }
        buf
    }

    /// Deserialize from binary `.cvol` bytes with full bounds checking.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cur = 0usize;
        if bytes.len() < 8 || bytes[0..4] != CVOL_MAGIC {
            return Err("Invalid CVOL magic header".into());
        }
        cur += 4;
        let version = read_u32(bytes, &mut cur)?;
        if version != CVOL_VERSION {
            return Err(format!("Unsupported CVOL version {version} (expected {CVOL_VERSION})"));
        }
        let name_len = read_u32(bytes, &mut cur)? as usize;
        if cur + name_len > bytes.len() {
            return Err("Truncated CVOL name".into());
        }
        let name = String::from_utf8(bytes[cur..cur + name_len].to_vec())
            .map_err(|e| format!("Invalid UTF-8 in CVOL name: {e}"))?;
        cur += name_len;
        let frame_rate = read_f32(bytes, &mut cur)?;
        let bounds_min = [
            read_f32(bytes, &mut cur)?,
            read_f32(bytes, &mut cur)?,
            read_f32(bytes, &mut cur)?,
        ];
        let bounds_max = [
            read_f32(bytes, &mut cur)?,
            read_f32(bytes, &mut cur)?,
            read_f32(bytes, &mut cur)?,
        ];
        let mip_count = read_u32(bytes, &mut cur)? as usize;
        let mut mips = Vec::with_capacity(mip_count);
        for _ in 0..mip_count {
            let voxel_size = read_f32(bytes, &mut cur)?;
            let frame_count = read_u32(bytes, &mut cur)? as usize;
            let mut frames = Vec::with_capacity(frame_count);
            for _ in 0..frame_count {
                let f_bmin = [
                    read_f32(bytes, &mut cur)?,
                    read_f32(bytes, &mut cur)?,
                    read_f32(bytes, &mut cur)?,
                ];
                let f_bmax = [
                    read_f32(bytes, &mut cur)?,
                    read_f32(bytes, &mut cur)?,
                    read_f32(bytes, &mut cur)?,
                ];
                let voxel_dims = [
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                ];
                let brick_dims = [
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                ];
                let bitmask_dims = [
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                ];
                let gi_occ_dims = [
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                    read_u32(bytes, &mut cur)?,
                ];
                let brick_count = read_u32(bytes, &mut cur)?;
                let has_temperature = read_u32(bytes, &mut cur)? != 0;

                let bm_len = read_u32(bytes, &mut cur)? as usize;
                let mut bitmask_grid = Vec::with_capacity(bm_len);
                for _ in 0..bm_len {
                    bitmask_grid.push(read_u32(bytes, &mut cur)?);
                }
                let ind_len = read_u32(bytes, &mut cur)? as usize;
                let mut indirection_grid = Vec::with_capacity(ind_len);
                for _ in 0..ind_len {
                    indirection_grid.push(read_u32(bytes, &mut cur)?);
                }
                let occ_len = read_u32(bytes, &mut cur)? as usize;
                if cur + occ_len > bytes.len() {
                    return Err("Truncated CVOL GI occlusion grid".into());
                }
                let gi_occlusion_grid = bytes[cur..cur + occ_len].to_vec();
                cur += occ_len;

                let meta_len = read_u32(bytes, &mut cur)? as usize;
                let mut brick_meta = Vec::with_capacity(meta_len);
                for _ in 0..meta_len {
                    let density_min_max = read_u32(bytes, &mut cur)?;
                    let temp_min_max = read_u32(bytes, &mut cur)?;
                    brick_meta.push(BrickMetaGpu {
                        density_min_max,
                        temp_min_max,
                    });
                }
                let data_len = read_u32(bytes, &mut cur)? as usize;
                let mut brick_data = Vec::with_capacity(data_len);
                for _ in 0..data_len {
                    brick_data.push(read_u32(bytes, &mut cur)?);
                }
                frames.push(SparseVolumeFrame {
                    bounds_min: f_bmin,
                    bounds_max: f_bmax,
                    voxel_dims,
                    brick_dims,
                    bitmask_dims,
                    gi_occ_dims,
                    brick_count,
                    has_temperature,
                    bitmask_grid,
                    indirection_grid,
                    gi_occlusion_grid,
                    brick_meta,
                    brick_data,
                });
            }
            mips.push(VolumeMipLevel { voxel_size, frames });
        }
        Ok(Self {
            name,
            frame_rate,
            bounds_min,
            bounds_max,
            mips,
        })
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
            }
        }
        std::fs::write(path, self.to_bytes())
            .map_err(|e| format!("Failed to write {}: {e}", path.display()))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
}

#[inline]
fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > bytes.len() {
        return Err("Unexpected EOF reading u32 from CVOL".into());
    }
    let v = u32::from_le_bytes(bytes[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

#[inline]
fn read_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32(bytes, cur)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dummy_frame(brick_count: u32) -> SparseVolumeFrame {
        SparseVolumeFrame {
            bounds_min: [-0.5; 3],
            bounds_max: [0.5; 3],
            voxel_dims: [4, 4, 4],
            brick_dims: [1, 1, 1],
            bitmask_dims: [1, 1, 1],
            gi_occ_dims: [1, 1, 1],
            brick_count,
            has_temperature: false,
            bitmask_grid: vec![1],
            indirection_grid: vec![0],
            gi_occlusion_grid: vec![255],
            brick_meta: vec![BrickMetaGpu::default(); brick_count as usize],
            brick_data: vec![0x1111_1111; brick_count as usize * BRICK_DATA_U32S_4BIT],
        }
    }

    #[test]
    fn volume_mip_frame_arc_caches_zero_copy_and_evicts_on_drop() {
        let asset = VolumeAsset {
            name: "arc_cache_test".into(),
            frame_rate: 12.0,
            bounds_min: [-0.5; 3],
            bounds_max: [0.5; 3],
            mips: vec![VolumeMipLevel {
                voxel_size: 0.25,
                frames: vec![make_dummy_frame(1), make_dummy_frame(2)],
            }],
        };

        let key = asset.mips[0].frames.as_ptr() as usize;
        let a0 = asset.mips[0].frame_arc(0).unwrap();
        let a1 = asset.mips[0].frame_arc(0).unwrap();
        let a2 = asset.frame_arc_at(0, 0).unwrap();
        assert!(Arc::ptr_eq(&a0, &a1));
        assert!(Arc::ptr_eq(&a0, &a2));
        assert_eq!(a0.brick_count, 1);

        let b0 = asset.frame_arc_at(0, 1).unwrap();
        assert_eq!(b0.brick_count, 2);
        assert!(asset.mips[0].frame_arc(99).is_none());

        let bytes = asset.to_bytes();
        let rt = VolumeAsset::from_bytes(&bytes).unwrap();
        assert_eq!(rt.frame_arc_at(0, 1).unwrap().brick_count, 2);

        drop(asset);
        let evicted = MIP_FRAME_ARC_CACHE
            .get()
            .and_then(|c| c.read().ok())
            .map(|m| !m.contains_key(&key))
            .unwrap_or(true);
        assert!(evicted, "dropping VolumeMipLevel must evict its Arc cache entry");
    }
}
