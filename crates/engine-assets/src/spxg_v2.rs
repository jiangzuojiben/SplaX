//! `SPXG v2` Random-Access Chunked LZ4 Container & Coarse-First Progressive Streamer (M5).
//!
//! Layout (little-endian, uncompressed header/tables + independently seekable LZ4 pages):
//! 1. `SpxgV2Header` (96 bytes, `magic = "SPXG"`, `version = 2`)
//! 2. `MaterialGpu[mat_count]` (64 bytes each)
//! 3. `SpxgV2ChunkEntry[total_chunks]` (48 bytes each, ordered coarse-to-fine)
//! 4. `SpxgV2PageEntry[page_count]` (32 bytes each, up to 16 chunks = 4,096 splats per page)
//! 5. LZ4-compressed page payloads (`lz4_flex::block::compress_prepend_size`):
//!    - Pages `[0..coarse_page_count]` sit contiguously at the front of the payload section
//!      so opening a 4M+ splat scene achieves instant Time-To-First-Frame (TTFF) with a
//!      single sequential read + microsecond LZ4 decode!
//!    - Fine LOD pages (`LOD max-1` down to `LOD 0`) stream progressively on a background
//!      worker thread prioritized by `(lod_level DESC, distance_to_camera ASC)`.

use bytemuck::{Pod, Zeroable};
use engine_splat::chunk_lod::{
    CHUNK_LOD_SIZE, ChunkLodConfig, ChunkLodTree, build_boundary_aware_chunk_lod_with_pbr,
    compute_chunk_aabb_3sigma, kd_split_indices_by_axis,
    sort_chunk_by_boundary_importance_indexed,
};
use engine_splat::types::{
    GstexMaterialLayer, MaterialGpu, SplatGpu, SplatGstexData, SplatGstexUvGpu, SplatPbrData,
    SplatShData, WorldBuffer,
};
use glam::Vec3;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Condvar, Mutex, OnceLock, mpsc};
use web_time::Instant;

pub const SPXG_MAGIC: [u8; 4] = *b"SPXG";
pub const SPXG_VERSION_2: u32 = 2;
pub const SPXG_V2_FLAG_MORTON_SORTED: u32 = 1 << 0;
pub const SPXG_V2_FLAG_BOUNDARY_ORDERED: u32 = 1 << 1;
pub const SPXG_V2_FLAG_LZ4_PAGES: u32 = 1 << 2;
pub const SPXG_V2_FLAG_HAS_SH: u32 = 1 << 3;
pub const SPXG_V2_FLAG_HAS_SKIN: u32 = 1 << 4;
pub const SPXG_V2_FLAG_OCT12_NORMALS: u32 = 1 << 5;
pub const SPXG_V2_FLAG_HAS_PBR_SIDEBAND: u32 = 1 << 6;
pub const SPXG_V2_FLAG_HAS_GSTEX: u32 = 1 << 7;
/// Option 2B Phase 1: LOD 0 leaf chunks were packed via longest-axis median KD-split (<= 256 splats/leaf).
/// Legacy `.spxg2` files without this bit trigger automatic lightweight load/stream-time KD-split!
pub const SPXG_V2_FLAG_KD_SPLIT: u32 = 1 << 8;
/// Phase 1 GPU Cluster-Tree Cut: trailing LZ4-compressed `SpxgV2ChunkLodError[total_chunks]` sideband
/// storing monotonic `(self_error, parent_error, parent_sphere)` for every chunk node.
pub const SPXG_V2_FLAG_HAS_LOD_ERROR: u32 = 1 << 9;
/// InstantGS Phase 1: trailing SH1-3 sideband stores 32-splat Microscaling (`MXINT8`) block-transposed
/// `u32` words instead of legacy single-scale AoS `coeffs_u8` bytes.
pub const SPXG_V2_FLAG_SH_MXINT8_BLOCKS: u32 = 1 << 10;
pub const SPXG_V2_CHUNKS_PER_PAGE: usize = 16;

/// 24-byte per-chunk monotonic LOD error & parent sphere sideband entry for GPU Cluster-Tree Cut.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SpxgV2ChunkLodError {
    pub self_error: f32,
    pub parent_error: f32,
    pub parent_sphere: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SpxgV2ChunkLodError>() == 24);

const MAX_SPXG_V2_MATERIALS: usize = 4096;
const MAX_SPXG_V2_CHUNKS: usize = 262_144;
const MAX_SPXG_V2_PAGES: usize = 65_536;

/// 96-byte uncompressed `SPXG v2` file header.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SpxgV2Header {
    pub magic: [u8; 4],
    pub version: u32,
    pub flags: u32,
    pub total_chunks: u32,
    pub coarse_chunk_count: u32,
    pub leaf_chunk_start: u32,
    pub leaf_chunk_count: u32,
    pub total_splats: u32,
    pub leaf_splat_count: u32,
    pub mat_count: u32,
    pub page_count: u32,
    pub coarse_page_count: u32,
    pub max_lod: u32,
    pub sh_degree: u32,
    pub sh_scale: f32,
    pub reserved: u32,
    pub bounds_min: [f32; 3],
    pub _pad0: f32,
    pub bounds_max: [f32; 3],
    pub _pad1: f32,
}

/// 48-byte random-access chunk directory entry (ordered coarse-to-fine).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SpxgV2ChunkEntry {
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub parent_chunk: u32,
    pub first_child: u32,
    pub page_index: u32,
    pub in_page_splat_offset: u32,
    /// `splat_count:16 | (child_count:16 << 16)`
    pub packed_counts: u32,
    /// `lod_level:8 | (boundary_count:8 << 8) | (flags:16 << 16)`
    pub packed_lod: u32,
}

impl SpxgV2ChunkEntry {
    #[inline]
    pub fn splat_count(&self) -> u16 {
        (self.packed_counts & 0xFFFF) as u16
    }

    #[inline]
    pub fn child_count(&self) -> u16 {
        (self.packed_counts >> 16) as u16
    }

    #[inline]
    pub fn lod_level(&self) -> u8 {
        (self.packed_lod & 0xFF) as u8
    }

    #[inline]
    pub fn boundary_count(&self) -> u8 {
        ((self.packed_lod >> 8) & 0xFF) as u8
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        Vec3::new(
            0.5 * (self.aabb_min[0] + self.aabb_max[0]),
            0.5 * (self.aabb_min[1] + self.aabb_max[1]),
            0.5 * (self.aabb_min[2] + self.aabb_max[2]),
        )
    }

    /// Precomputed bounding sphere `(center, radius)` derived directly from stored `aabb_min`/`aabb_max`
    /// so `GpuSplatPool` streaming can populate cluster bounds in O(1) without scanning all splats.
    #[inline]
    pub fn bounds_sphere(&self) -> ([f32; 3], f32) {
        let min = Vec3::from(self.aabb_min);
        let max = Vec3::from(self.aabb_max);
        let center = 0.5 * (min + max);
        let radius = 0.5 * (max - min).length();
        (center.to_array(), radius)
    }
}

/// 32-byte LZ4 page directory entry.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SpxgV2PageEntry {
    pub file_offset_lo: u32,
    pub file_offset_hi: u32,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
    pub first_chunk: u32,
    pub chunk_count: u32,
    pub splat_count: u32,
    /// `lod_level:8 | (flags:24 << 8)`
    pub lod_and_flags: u32,
}

impl SpxgV2PageEntry {
    #[inline]
    pub fn file_offset(&self) -> u64 {
        (self.file_offset_lo as u64) | ((self.file_offset_hi as u64) << 32)
    }

    #[inline]
    pub fn lod_level(&self) -> u8 {
        (self.lod_and_flags & 0xFF) as u8
    }
}

const _: () = assert!(std::mem::size_of::<SpxgV2Header>() == 96);
const _: () = assert!(std::mem::size_of::<SpxgV2ChunkEntry>() == 48);
const _: () = assert!(std::mem::size_of::<SpxgV2PageEntry>() == 32);

/// Statistics returned when encoding/writing an `SPXG v2` file.
#[derive(Clone, Debug)]
pub struct SpxgV2WriteStats {
    pub leaf_splat_count: u32,
    pub total_splats_all_lods: u32,
    pub coarse_splat_count: u32,
    pub total_chunks: u32,
    pub coarse_chunk_count: u32,
    pub page_count: u32,
    pub coarse_page_count: u32,
    pub max_lod: u8,
    pub file_bytes: usize,
    pub coarse_payload_bytes: usize,
    pub build_lod_ms: f32,
    pub compress_ms: f32,
}

/// Fast magic + version sniff for `SPXG v2` payloads.
#[inline]
pub fn is_spxg_v2_bytes(bytes: &[u8]) -> bool {
    if bytes.len() < std::mem::size_of::<SpxgV2Header>() {
        return false;
    }
    bytes[0..4] == SPXG_MAGIC && u32::from_le_bytes(bytes[4..8].try_into().unwrap()) == SPXG_VERSION_2
}

/// Check whether a file on disk is an `SPXG v2` container by reading only its first 8 bytes.
pub fn is_spxg_v2_file(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    magic[0..4] == SPXG_MAGIC && u32::from_le_bytes(magic[4..8].try_into().unwrap()) == SPXG_VERSION_2
}

/// Encode a `WorldBuffer` into a random-access, coarse-first, LZ4-paged `SPXG v2` byte vector.
pub fn encode_spxg_v2_from_world(
    world: &WorldBuffer,
    config: ChunkLodConfig,
) -> Result<(Vec<u8>, SpxgV2WriteStats), String> {
    if world.splats.is_empty() {
        return Err("Cannot encode SPXG v2 with 0 splats".to_string());
    }
    if world.materials.len() > MAX_SPXG_V2_MATERIALS {
        return Err(format!(
            "SPXG v2 material count {} exceeds maximum {MAX_SPXG_V2_MATERIALS}",
            world.materials.len()
        ));
    }

    let t_lod = Instant::now();
    let mut cfg = config;
    cfg.oct12_normals = world.oct12_normals;
    let pbr_opt = (!world.pbr.is_empty() && world.pbr.splat_count() == world.splats.len())
        .then_some(world.pbr.packed_u32.as_slice());
    let tree = build_boundary_aware_chunk_lod_with_pbr(world.splats.clone(), pbr_opt, cfg);
    let build_lod_ms = t_lod.elapsed().as_secs_f32() * 1000.0;

    let t_comp = Instant::now();
    let sh_opt = (world.sh.degree > 0
        && world.sh.degree <= 3
        && world.sh.splat_count() == world.splats.len())
    .then_some(&world.sh);
    let skin_opt = (world.skin_weights.len() == world.splats.len()
        && !world.skin_weights.is_empty())
    .then_some(world.skin_weights.as_slice());
    let gstex_opt = (!world.gstex.is_empty() && world.gstex.splat_count() == world.splats.len())
        .then_some(&world.gstex);
    let (bytes, mut stats) = encode_spxg_v2_from_tree_with_gstex(
        &tree,
        &world.materials,
        sh_opt,
        skin_opt,
        world.oct12_normals,
        gstex_opt,
    )?;
    stats.build_lod_ms = build_lod_ms;
    stats.compress_ms = t_comp.elapsed().as_secs_f32() * 1000.0;
    Ok((bytes, stats))
}

/// Encode a pre-built `ChunkLodTree` + `MaterialGpu` table into `SPXG v2` bytes.
pub fn encode_spxg_v2_from_tree(
    tree: &ChunkLodTree,
    materials: &[MaterialGpu],
) -> Result<(Vec<u8>, SpxgV2WriteStats), String> {
    encode_spxg_v2_from_tree_with_sidebands(tree, materials, None, None)
}

/// Encode a pre-built `ChunkLodTree` + `MaterialGpu` table + optional SH1-3 & `skin_weights` sidebands.
pub fn encode_spxg_v2_from_tree_with_sidebands(
    tree: &ChunkLodTree,
    materials: &[MaterialGpu],
    sh: Option<&SplatShData>,
    skin_weights: Option<&[([u16; 4], [f32; 4])]>,
) -> Result<(Vec<u8>, SpxgV2WriteStats), String> {
    encode_spxg_v2_from_tree_with_all_sidebands(tree, materials, sh, skin_weights, false)
}

/// P0: Encode a pre-built `ChunkLodTree` + `MaterialGpu` table + SH1-3, `skin_weights`, `oct12_normals`,
/// and `tree.pbr_packed` continuous PBR sidebands.
pub fn encode_spxg_v2_from_tree_with_all_sidebands(
    tree: &ChunkLodTree,
    materials: &[MaterialGpu],
    sh: Option<&SplatShData>,
    skin_weights: Option<&[([u16; 4], [f32; 4])]>,
    oct12_normals: bool,
) -> Result<(Vec<u8>, SpxgV2WriteStats), String> {
    encode_spxg_v2_from_tree_with_gstex(tree, materials, sh, skin_weights, oct12_normals, None)
}

/// P1: Encode a pre-built `ChunkLodTree` + `MaterialGpu` table + optional SH1-3, `skin_weights`,
/// `oct12_normals`, `tree.pbr_packed`, and GStex UV + texture layer sidebands.
pub fn encode_spxg_v2_from_tree_with_gstex(
    tree: &ChunkLodTree,
    materials: &[MaterialGpu],
    sh: Option<&SplatShData>,
    skin_weights: Option<&[([u16; 4], [f32; 4])]>,
    oct12_normals: bool,
    gstex: Option<&SplatGstexData>,
) -> Result<(Vec<u8>, SpxgV2WriteStats), String> {
    if tree.chunks.is_empty() {
        return Err("Cannot encode empty ChunkLodTree".to_string());
    }

    // Partition chunks into pages without crossing LOD level boundaries so coarse pages
    // `[0..coarse_page_count]` are 100% pure coarse-root LOD!
    struct RawPagePlan {
        first_chunk: usize,
        chunk_count: usize,
        lod_level: u8,
        splat_start: usize,
        splat_count: usize,
    }

    let mut page_plans: Vec<RawPagePlan> = Vec::new();
    let mut ci = 0usize;
    while ci < tree.chunks.len() {
        let lod = tree.chunks[ci].lod_level;
        let first_chunk = ci;
        let splat_start = tree.chunks[ci].splat_offset as usize;
        let mut splat_count = 0usize;
        let mut chunk_count = 0usize;
        while ci < tree.chunks.len()
            && tree.chunks[ci].lod_level == lod
            && chunk_count < SPXG_V2_CHUNKS_PER_PAGE
        {
            splat_count += tree.chunks[ci].splat_count as usize;
            chunk_count += 1;
            ci += 1;
        }
        page_plans.push(RawPagePlan {
            first_chunk,
            chunk_count,
            lod_level: lod,
            splat_start,
            splat_count,
        });
    }

    let coarse_page_count = page_plans
        .iter()
        .take_while(|p| p.lod_level == tree.max_lod)
        .count();

    // Compress all pages via LZ4 (parallelized on native!).
    let page_ranges: Vec<PageRange> = page_plans
        .iter()
        .map(|p| PageRange {
            splat_start: p.splat_start,
            splat_count: p.splat_count,
        })
        .collect();
    let compressed_pages: Vec<Vec<u8>> = compress_pages_parallel(&tree.splats, &page_ranges);

    let header_size = std::mem::size_of::<SpxgV2Header>();
    let mat_bytes = materials.len() * std::mem::size_of::<MaterialGpu>();
    let chunk_table_bytes = tree.chunks.len() * std::mem::size_of::<SpxgV2ChunkEntry>();
    let page_table_bytes = page_plans.len() * std::mem::size_of::<SpxgV2PageEntry>();
    let payload_start = header_size + mat_bytes + chunk_table_bytes + page_table_bytes;

    let mut chunk_entries = Vec::with_capacity(tree.chunks.len());
    let mut page_entries = Vec::with_capacity(page_plans.len());
    let mut cur_offset = payload_start as u64;
    let mut coarse_payload_bytes = 0usize;

    for (page_idx, (plan, comp)) in page_plans.iter().zip(compressed_pages.iter()).enumerate() {
        let comp_len = comp.len() as u32;
        let uncomp_len = (plan.splat_count * std::mem::size_of::<SplatGpu>()) as u32;
        if page_idx < coarse_page_count {
            coarse_payload_bytes += comp.len();
        }
        page_entries.push(SpxgV2PageEntry {
            file_offset_lo: cur_offset as u32,
            file_offset_hi: (cur_offset >> 32) as u32,
            compressed_len: comp_len,
            uncompressed_len: uncomp_len,
            first_chunk: plan.first_chunk as u32,
            chunk_count: plan.chunk_count as u32,
            splat_count: plan.splat_count as u32,
            lod_and_flags: plan.lod_level as u32,
        });
        cur_offset += comp.len() as u64;

        let mut in_page_off = 0u32;
        for c_idx in plan.first_chunk..(plan.first_chunk + plan.chunk_count) {
            let node = &tree.chunks[c_idx];
            let packed_counts =
                (node.splat_count as u32) | ((node.child_count as u32) << 16);
            let b_u8 = node.boundary_count.min(255) as u32;
            let packed_lod = (node.lod_level as u32) | (b_u8 << 8);
            chunk_entries.push(SpxgV2ChunkEntry {
                aabb_min: node.aabb_min,
                aabb_max: node.aabb_max,
                parent_chunk: node.parent_chunk,
                first_child: node.first_child,
                page_index: page_idx as u32,
                in_page_splat_offset: in_page_off,
                packed_counts,
                packed_lod,
            });
            in_page_off += node.splat_count as u32;
        }
    }

    // Optional trailing LZ4-compressed sidebands for LOD 0 leaf SH1-3 & skin_weights (reordered to match leaf order!).
    let mut flags = SPXG_V2_FLAG_MORTON_SORTED
        | SPXG_V2_FLAG_BOUNDARY_ORDERED
        | SPXG_V2_FLAG_LZ4_PAGES
        | SPXG_V2_FLAG_KD_SPLIT;
    if oct12_normals {
        flags |= SPXG_V2_FLAG_OCT12_NORMALS;
    }
    let mut sh_degree: u32 = 0;
    let mut sh_scale: f32 = 1.0;
    let mut sh_comp: Vec<u8> = Vec::new();
    let mut skin_comp: Vec<u8> = Vec::new();
    let mut pbr_comp: Vec<u8> = Vec::new();
    let mut gstex_blob: Vec<u8> = Vec::new();
    let mut lod_err_comp: Vec<u8> = Vec::new();
    let leaf_n = tree.leaf_splat_count as usize;
    let has_leaf_perm = tree.leaf_source_indices.len() == leaf_n;

    if let Some(sh_data) = sh {
        if sh_data.degree > 0 && sh_data.degree <= 3 && sh_data.splat_count() == leaf_n {
            let ordered_sh = if has_leaf_perm {
                sh_data.permuted(&tree.leaf_source_indices)
            } else {
                sh_data.clone()
            };
            let mx_words = ordered_sh.to_mxint8_blocks_u32();
            sh_comp = lz4_flex::block::compress_prepend_size(bytemuck::cast_slice(&mx_words));
            sh_degree = ordered_sh.degree as u32;
            sh_scale = ordered_sh.scale;
            flags |= SPXG_V2_FLAG_HAS_SH | SPXG_V2_FLAG_SH_MXINT8_BLOCKS;
        }
    }

    if let Some(sw) = skin_weights {
        if sw.len() == leaf_n && leaf_n > 0 {
            let mut raw_skin = Vec::with_capacity(leaf_n * 24);
            for i in 0..leaf_n {
                let src_i = if has_leaf_perm {
                    tree.leaf_source_indices[i] as usize
                } else {
                    i
                };
                let (j, w) = sw[src_i];
                for jj in j {
                    raw_skin.extend_from_slice(&jj.to_le_bytes());
                }
                for ww in w {
                    raw_skin.extend_from_slice(&ww.to_le_bytes());
                }
            }
            skin_comp = lz4_flex::block::compress_prepend_size(&raw_skin);
            flags |= SPXG_V2_FLAG_HAS_SKIN;
        }
    }

    if tree.pbr_packed.len() == tree.splats.len() && !tree.pbr_packed.is_empty() {
        // Store full-tree PBR sideband (coarse Toksvig LODs + fine leaves) so streaming gets PBR from Frame 0!
        pbr_comp = lz4_flex::block::compress_prepend_size(bytemuck::cast_slice(&tree.pbr_packed));
        flags |= SPXG_V2_FLAG_HAS_PBR_SIDEBAND;
    }

    if let Some(gx) = gstex {
        if !gx.is_empty() && tree.leaf_source_indices.len() == leaf_n && leaf_n > 0 {
            let total_n = tree.splats.len();
            let leaf_start = tree
                .chunks
                .get(tree.leaf_chunk_start as usize)
                .map(|c| c.splat_offset as usize)
                .unwrap_or(0);
            if leaf_start + leaf_n <= total_n {
                let mut all_uvs = vec![SplatGstexUvGpu::default(); total_n];
                for (i, &src_idx) in tree.leaf_source_indices.iter().enumerate() {
                    if let Some(&uv) = gx.uvs.get(src_idx as usize) {
                        all_uvs[leaf_start + i] = uv;
                    }
                }
                gstex_blob = encode_spxg_v2_gstex_blob(gx.atlas_dim, &gx.layers, &all_uvs);
                flags |= SPXG_V2_FLAG_HAS_GSTEX;
            }
        }
    }

    if !tree.chunks.is_empty() {
        let lod_errs: Vec<SpxgV2ChunkLodError> = tree
            .chunks
            .iter()
            .map(|c| SpxgV2ChunkLodError {
                self_error: c.self_error,
                parent_error: c.parent_error,
                parent_sphere: c.parent_sphere,
            })
            .collect();
        lod_err_comp = lz4_flex::block::compress_prepend_size(bytemuck::cast_slice(&lod_errs));
        flags |= SPXG_V2_FLAG_HAS_LOD_ERROR;
    }

    let header = SpxgV2Header {
        magic: SPXG_MAGIC,
        version: SPXG_VERSION_2,
        flags,
        total_chunks: tree.chunks.len() as u32,
        coarse_chunk_count: tree.coarse_chunk_count,
        leaf_chunk_start: tree.leaf_chunk_start,
        leaf_chunk_count: tree.leaf_chunk_count,
        total_splats: tree.splats.len() as u32,
        leaf_splat_count: tree.leaf_splat_count,
        mat_count: materials.len() as u32,
        page_count: page_entries.len() as u32,
        coarse_page_count: coarse_page_count as u32,
        max_lod: tree.max_lod as u32,
        sh_degree,
        sh_scale,
        reserved: 0,
        bounds_min: tree.bounds_min,
        _pad0: 0.0,
        bounds_max: tree.bounds_max,
        _pad1: 0.0,
    };

    let sideband_bytes = (if !sh_comp.is_empty() { 4 + sh_comp.len() } else { 0 })
        + (if !skin_comp.is_empty() { 4 + skin_comp.len() } else { 0 })
        + (if !pbr_comp.is_empty() { 4 + pbr_comp.len() } else { 0 })
        + (if !gstex_blob.is_empty() { 4 + gstex_blob.len() } else { 0 })
        + (if !lod_err_comp.is_empty() { 4 + lod_err_comp.len() } else { 0 });
    let total_file_bytes = cur_offset as usize + sideband_bytes;
    let mut out = Vec::with_capacity(total_file_bytes);
    out.extend_from_slice(bytemuck::bytes_of(&header));
    if !materials.is_empty() {
        out.extend_from_slice(bytemuck::cast_slice(materials));
    }
    out.extend_from_slice(bytemuck::cast_slice(&chunk_entries));
    out.extend_from_slice(bytemuck::cast_slice(&page_entries));
    for comp in &compressed_pages {
        out.extend_from_slice(comp);
    }
    if !sh_comp.is_empty() {
        out.extend_from_slice(&(sh_comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&sh_comp);
    }
    if !skin_comp.is_empty() {
        out.extend_from_slice(&(skin_comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&skin_comp);
    }
    if !pbr_comp.is_empty() {
        out.extend_from_slice(&(pbr_comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&pbr_comp);
    }
    if !gstex_blob.is_empty() {
        out.extend_from_slice(&(gstex_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&gstex_blob);
    }
    if !lod_err_comp.is_empty() {
        out.extend_from_slice(&(lod_err_comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&lod_err_comp);
    }

    let stats = SpxgV2WriteStats {
        leaf_splat_count: tree.leaf_splat_count,
        total_splats_all_lods: tree.splats.len() as u32,
        coarse_splat_count: tree.coarse_splat_count,
        total_chunks: tree.chunks.len() as u32,
        coarse_chunk_count: tree.coarse_chunk_count,
        page_count: page_entries.len() as u32,
        coarse_page_count: coarse_page_count as u32,
        max_lod: tree.max_lod,
        file_bytes: out.len(),
        coarse_payload_bytes,
        build_lod_ms: 0.0,
        compress_ms: 0.0,
    };
    Ok((out, stats))
}

fn compress_pages_parallel(
    all_splats: &[SplatGpu],
    plans: &[impl PagePlanSlice],
) -> Vec<Vec<u8>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let n = plans.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(8);
        if threads > 1 && n >= 16 {
            let per_thread = n.div_ceil(threads);
            let mut results: Vec<Vec<u8>> = vec![Vec::new(); n];
            std::thread::scope(|s| {
                let mut offset = 0usize;
                for slice in results.chunks_mut(per_thread) {
                    let start = offset;
                    offset += slice.len();
                    s.spawn(move || {
                        for (i, dst) in slice.iter_mut().enumerate() {
                            let (sp_start, sp_cnt) = plans[start + i].splat_range();
                            let raw: &[u8] =
                                bytemuck::cast_slice(&all_splats[sp_start..sp_start + sp_cnt]);
                            *dst = lz4_flex::block::compress_prepend_size(raw);
                        }
                    });
                }
            });
            return results;
        }
    }
    plans
        .iter()
        .map(|p| {
            let (sp_start, sp_cnt) = p.splat_range();
            let raw: &[u8] = bytemuck::cast_slice(&all_splats[sp_start..sp_start + sp_cnt]);
            lz4_flex::block::compress_prepend_size(raw)
        })
        .collect()
}

trait PagePlanSlice: Sync {
    fn splat_range(&self) -> (usize, usize);
}

// Local helper wrapper for `RawPagePlan` inside `encode_spxg_v2_from_tree`.
// (Implemented via closure-free helper struct below.)

/// Save a `WorldBuffer` directly to disk in `SPXG v2` format.
pub fn save_spxg_v2(
    path: &Path,
    world: &WorldBuffer,
    config: ChunkLodConfig,
) -> Result<SpxgV2WriteStats, String> {
    let (bytes, stats) = encode_spxg_v2_from_world(world, config)?;
    std::fs::write(path, &bytes)
        .map_err(|e| format!("Failed to write SPXG v2 '{}': {e}", path.display()))?;
    Ok(stats)
}

/// Parsed directory metadata of an `SPXG v2` container (header + materials + chunk/page tables).
#[derive(Clone, Debug)]
pub struct SpxgV2Metadata {
    pub header: SpxgV2Header,
    pub materials: Vec<MaterialGpu>,
    pub chunks: Vec<SpxgV2ChunkEntry>,
    pub pages: Vec<SpxgV2PageEntry>,
}

fn validate_and_parse_header(bytes: &[u8]) -> Result<SpxgV2Header, String> {
    let h_size = std::mem::size_of::<SpxgV2Header>();
    if bytes.len() < h_size {
        return Err(format!("Truncated SPXG v2 header: got {} bytes", bytes.len()));
    }
    let mut header = SpxgV2Header::zeroed();
    bytemuck::bytes_of_mut(&mut header).copy_from_slice(&bytes[..h_size]);
    if header.magic != SPXG_MAGIC || header.version != SPXG_VERSION_2 {
        return Err(format!(
            "Invalid SPXG v2 magic/version: {:?} v{}",
            header.magic, header.version
        ));
    }
    if header.mat_count as usize > MAX_SPXG_V2_MATERIALS {
        return Err(format!("SPXG v2 mat_count {} exceeds cap", header.mat_count));
    }
    if header.total_chunks == 0 || header.total_chunks as usize > MAX_SPXG_V2_CHUNKS {
        return Err(format!(
            "SPXG v2 total_chunks {} out of range",
            header.total_chunks
        ));
    }
    if header.page_count == 0 || header.page_count as usize > MAX_SPXG_V2_PAGES {
        return Err(format!("SPXG v2 page_count {} out of range", header.page_count));
    }
    if header.coarse_page_count == 0 || header.coarse_page_count > header.page_count {
        return Err(format!(
            "SPXG v2 coarse_page_count {} invalid (page_count={})",
            header.coarse_page_count, header.page_count
        ));
    }
    Ok(header)
}

/// Parse `SpxgV2Metadata` from an in-memory byte slice (does not touch page payloads).
pub fn parse_spxg_v2_metadata_from_bytes(bytes: &[u8]) -> Result<SpxgV2Metadata, String> {
    let header = validate_and_parse_header(bytes)?;
    let h_size = std::mem::size_of::<SpxgV2Header>();
    let mat_bytes = header.mat_count as usize * std::mem::size_of::<MaterialGpu>();
    let chunk_bytes = header.total_chunks as usize * std::mem::size_of::<SpxgV2ChunkEntry>();
    let page_bytes = header.page_count as usize * std::mem::size_of::<SpxgV2PageEntry>();
    let tables_end = h_size + mat_bytes + chunk_bytes + page_bytes;
    if bytes.len() < tables_end {
        return Err(format!(
            "Truncated SPXG v2 directory tables: need {tables_end} bytes, got {}",
            bytes.len()
        ));
    }

    let mut cur = h_size;
    let mut materials = vec![MaterialGpu::default(); header.mat_count as usize];
    if mat_bytes > 0 {
        bytemuck::cast_slice_mut(&mut materials).copy_from_slice(&bytes[cur..cur + mat_bytes]);
    }
    cur += mat_bytes;

    let mut chunks = vec![SpxgV2ChunkEntry::zeroed(); header.total_chunks as usize];
    bytemuck::cast_slice_mut(&mut chunks).copy_from_slice(&bytes[cur..cur + chunk_bytes]);
    cur += chunk_bytes;

    let mut pages = vec![SpxgV2PageEntry::zeroed(); header.page_count as usize];
    bytemuck::cast_slice_mut(&mut pages).copy_from_slice(&bytes[cur..cur + page_bytes]);

    Ok(SpxgV2Metadata {
        header,
        materials,
        chunks,
        pages,
    })
}

/// Read ONLY the `SPXG v2` header + materials + chunk/page directory tables from a file on disk.
pub fn read_spxg_v2_metadata_from_file(file: &mut std::fs::File) -> Result<SpxgV2Metadata, String> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Failed to seek SPXG v2 header: {e}"))?;
    let h_size = std::mem::size_of::<SpxgV2Header>();
    let mut h_buf = vec![0u8; h_size];
    file.read_exact(&mut h_buf)
        .map_err(|e| format!("Failed to read SPXG v2 header: {e}"))?;
    let header = validate_and_parse_header(&h_buf)?;

    let mat_bytes = header.mat_count as usize * std::mem::size_of::<MaterialGpu>();
    let chunk_bytes = header.total_chunks as usize * std::mem::size_of::<SpxgV2ChunkEntry>();
    let page_bytes = header.page_count as usize * std::mem::size_of::<SpxgV2PageEntry>();
    let rest_len = mat_bytes + chunk_bytes + page_bytes;

    let mut dir_buf = vec![0u8; h_size + rest_len];
    dir_buf[..h_size].copy_from_slice(&h_buf);
    file.read_exact(&mut dir_buf[h_size..])
        .map_err(|e| format!("Failed to read SPXG v2 directory tables: {e}"))?;
    parse_spxg_v2_metadata_from_bytes(&dir_buf)
}

/// Decompress a single LZ4 `SPXG v2` page directly into a `Vec<SplatGpu>` (zero intermediate
/// `Vec<u8>` allocation or memcpy).
pub fn decompress_spxg_v2_page(
    compressed: &[u8],
    page: &SpxgV2PageEntry,
) -> Result<Vec<SplatGpu>, String> {
    let (prepended_len, payload) = lz4_flex::block::uncompressed_size(compressed)
        .map_err(|e| format!("SPXG v2 LZ4 page decompression failed: {e}"))?;
    let expected = page.splat_count as usize * std::mem::size_of::<SplatGpu>();
    if prepended_len != expected {
        return Err(format!(
            "SPXG v2 page byte length mismatch: expected {expected}, got {prepended_len}"
        ));
    }
    let mut splats = vec![SplatGpu::zeroed(); page.splat_count as usize];
    if expected > 0 {
        let written = lz4_flex::block::decompress_into(
            payload,
            bytemuck::cast_slice_mut(&mut splats),
        )
        .map_err(|e| format!("SPXG v2 LZ4 page decompression failed: {e}"))?;
        if written != expected {
            return Err(format!(
                "SPXG v2 page byte length mismatch: expected {expected}, got {written}"
            ));
        }
    }
    Ok(splats)
}

/// Fast full-detail (`LOD 0`) decode of an `SPXG v2` byte buffer into a standard `WorldBuffer`.
/// Used automatically by `parse_ink_raw_bytes` / `AssetServer` for backward-compatible callers,
/// decompressing LZ4 pages in parallel (5x-10x faster than GZip SPXG v1!).
pub fn decode_spxg_v2_full_leaf_world(
    name: impl Into<String>,
    bytes: &[u8],
) -> Result<WorldBuffer, String> {
    let meta = parse_spxg_v2_metadata_from_bytes(bytes)?;
    let leaf_pages: Vec<usize> = meta
        .pages
        .iter()
        .enumerate()
        .filter(|(_, p)| p.lod_level() == 0)
        .map(|(i, _)| i)
        .collect();

    let decoded_pages: Result<Vec<Vec<SplatGpu>>, String> =
        decompress_page_indices_parallel(bytes, &meta.pages, &leaf_pages);
    let decoded_pages = decoded_pages?;

    let mut splats = Vec::with_capacity(meta.header.leaf_splat_count as usize);
    for page_splats in decoded_pages {
        splats.extend_from_slice(&page_splats);
    }

    let mut wb = WorldBuffer::from_splats(name, splats);
    wb.materials = meta.materials;
    wb.oct12_normals = (meta.header.flags & SPXG_V2_FLAG_OCT12_NORMALS) != 0;

    // Decode optional trailing LZ4 sidebands (SH1-3 & skin_weights) appended after the last page.
    let mut tail_off = meta
        .pages
        .iter()
        .map(|p| p.file_offset() as usize + p.compressed_len as usize)
        .max()
        .unwrap_or(bytes.len());
    if (meta.header.flags & SPXG_V2_FLAG_HAS_SH) != 0 && tail_off + 4 <= bytes.len() {
        let comp_len = u32::from_le_bytes(bytes[tail_off..tail_off + 4].try_into().unwrap()) as usize;
        tail_off += 4;
        if tail_off + comp_len <= bytes.len() {
            if let Ok(raw_sh) =
                lz4_flex::block::decompress_size_prepended(&bytes[tail_off..tail_off + comp_len])
            {
                let deg = (meta.header.sh_degree as u8).min(3);
                if deg > 0 {
                    if (meta.header.flags & SPXG_V2_FLAG_SH_MXINT8_BLOCKS) != 0 {
                        let wpb = SplatShData::words_per_mxint8_block(deg);
                        let expected_words =
                            wb.splats.len().div_ceil(engine_splat::types::SH_MX_BLOCK_SPLATS) * wpb;
                        if raw_sh.len() == expected_words * 4 {
                            let mut words = Vec::with_capacity(expected_words);
                            for ch in raw_sh.chunks_exact(4) {
                                words.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                            }
                            wb.sh = SplatShData::from_mxint8_words(deg, wb.splats.len(), words);
                        }
                    } else {
                        let expected = wb.splats.len() * SplatShData::bytes_per_splat(deg);
                        if raw_sh.len() == expected {
                            wb.sh = SplatShData::from_quantized_u8(
                                deg,
                                if meta.header.sh_scale.is_finite() && meta.header.sh_scale > 0.0 {
                                    meta.header.sh_scale
                                } else {
                                    1.0
                                },
                                raw_sh,
                            );
                        }
                    }
                }
            }
            tail_off += comp_len;
        }
    }
    if (meta.header.flags & SPXG_V2_FLAG_HAS_SKIN) != 0 && tail_off + 4 <= bytes.len() {
        let comp_len = u32::from_le_bytes(bytes[tail_off..tail_off + 4].try_into().unwrap()) as usize;
        tail_off += 4;
        if tail_off + comp_len <= bytes.len() {
            if let Ok(raw_skin) =
                lz4_flex::block::decompress_size_prepended(&bytes[tail_off..tail_off + comp_len])
            {
                if raw_skin.len() == wb.splats.len() * 24 {
                    let mut sw = Vec::with_capacity(wb.splats.len());
                    for rec in raw_skin.chunks_exact(24) {
                        let j = [
                            u16::from_le_bytes(rec[0..2].try_into().unwrap()),
                            u16::from_le_bytes(rec[2..4].try_into().unwrap()),
                            u16::from_le_bytes(rec[4..6].try_into().unwrap()),
                            u16::from_le_bytes(rec[6..8].try_into().unwrap()),
                        ];
                        let w = [
                            f32::from_le_bytes(rec[8..12].try_into().unwrap()),
                            f32::from_le_bytes(rec[12..16].try_into().unwrap()),
                            f32::from_le_bytes(rec[16..20].try_into().unwrap()),
                            f32::from_le_bytes(rec[20..24].try_into().unwrap()),
                        ];
                        sw.push((j, w));
                    }
                    wb.skin_weights = sw;
                }
            }
            tail_off += comp_len;
        }
    }
    if (meta.header.flags & SPXG_V2_FLAG_HAS_PBR_SIDEBAND) != 0 && tail_off + 4 <= bytes.len() {
        let comp_len = u32::from_le_bytes(bytes[tail_off..tail_off + 4].try_into().unwrap()) as usize;
        tail_off += 4;
        if tail_off + comp_len <= bytes.len() {
            if let Ok(raw_pbr) =
                lz4_flex::block::decompress_size_prepended(&bytes[tail_off..tail_off + comp_len])
            {
                let total_n = meta.header.total_splats as usize;
                let leaf_n = wb.splats.len();
                if raw_pbr.len() == total_n * 4 {
                    let leaf_start: usize = meta
                        .chunks
                        .iter()
                        .take(meta.header.leaf_chunk_start as usize)
                        .map(|c| c.splat_count() as usize)
                        .sum();
                    if leaf_start + leaf_n <= total_n {
                        let byte_start = leaf_start * 4;
                        let byte_end = (leaf_start + leaf_n) * 4;
                        let mut packed_u32 = Vec::with_capacity(leaf_n);
                        for ch in raw_pbr[byte_start..byte_end].chunks_exact(4) {
                            packed_u32.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                        }
                        wb.pbr = SplatPbrData { packed_u32 };
                    }
                } else if raw_pbr.len() == leaf_n * 4 {
                    let mut packed_u32 = Vec::with_capacity(leaf_n);
                    for ch in raw_pbr.chunks_exact(4) {
                        packed_u32.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                    wb.pbr = SplatPbrData { packed_u32 };
                }
            }
            tail_off += comp_len;
        }
    }
    if (meta.header.flags & SPXG_V2_FLAG_HAS_GSTEX) != 0 && tail_off + 4 <= bytes.len() {
        let blob_len = u32::from_le_bytes(bytes[tail_off..tail_off + 4].try_into().unwrap()) as usize;
        tail_off += 4;
        if tail_off + blob_len <= bytes.len() {
            if let Some(full_gx) = decode_spxg_v2_gstex_blob(&bytes[tail_off..tail_off + blob_len]) {
                let total_n = meta.header.total_splats as usize;
                let leaf_n = wb.splats.len();
                if full_gx.uvs.len() == total_n {
                    let leaf_start: usize = meta
                        .chunks
                        .iter()
                        .take(meta.header.leaf_chunk_start as usize)
                        .map(|c| c.splat_count() as usize)
                        .sum();
                    if leaf_start + leaf_n <= total_n {
                        wb.gstex = SplatGstexData {
                            atlas_dim: full_gx.atlas_dim,
                            layers: full_gx.layers,
                            uvs: full_gx.uvs[leaf_start..leaf_start + leaf_n].to_vec(),
                        };
                    }
                } else if full_gx.uvs.len() == leaf_n {
                    wb.gstex = full_gx;
                }
            }
        }
    }
    // Legacy `.spxg2` compatibility: assets cooked before Option 2B Phase 1 (without `SPXG_V2_FLAG_KD_SPLIT`)
    // used anisotropic Morton chunking that causes huge leaf overlap on elongated/thin structures.
    // Re-pack leaf splats with 256-aligned longest-axis median KD-split while keeping all sidebands exact!
    if (meta.header.flags & SPXG_V2_FLAG_KD_SPLIT) == 0 && wb.splats.len() > CHUNK_LOD_SIZE {
        let (order, _ranges) = kd_split_indices_by_axis(&wb.splats, Vec3::ONE, CHUNK_LOD_SIZE);
        let n = wb.splats.len();
        let mut new_splats = Vec::with_capacity(n);
        for &src in &order {
            new_splats.push(wb.splats[src as usize]);
        }
        wb.splats = new_splats;
        if wb.sh.degree > 0 && wb.sh.splat_count() == n {
            wb.sh = wb.sh.permuted(&order);
        }
        if wb.skin_weights.len() == n {
            let mut new_skin = Vec::with_capacity(n);
            for &src in &order {
                new_skin.push(wb.skin_weights[src as usize]);
            }
            wb.skin_weights = new_skin;
        }
        if wb.pbr.packed_u32.len() == n {
            let mut new_pbr = Vec::with_capacity(n);
            for &src in &order {
                new_pbr.push(wb.pbr.packed_u32[src as usize]);
            }
            wb.pbr.packed_u32 = new_pbr;
        }
        if wb.gstex.uvs.len() == n {
            let mut new_uvs = Vec::with_capacity(n);
            for &src in &order {
                new_uvs.push(wb.gstex.uvs[src as usize]);
            }
            wb.gstex.uvs = new_uvs;
        }
    }
    Ok(wb)
}

fn encode_spxg_v2_gstex_blob(
    atlas_dim: u32,
    layers: &[GstexMaterialLayer],
    all_uvs: &[SplatGstexUvGpu],
) -> Vec<u8> {
    let uv_comp = lz4_flex::block::compress_prepend_size(bytemuck::cast_slice(all_uvs));
    let mut blob = Vec::with_capacity(16 + uv_comp.len() + layers.len() * 64);
    blob.extend_from_slice(&atlas_dim.to_le_bytes());
    blob.extend_from_slice(&(layers.len() as u32).to_le_bytes());
    blob.extend_from_slice(&(all_uvs.len() as u32).to_le_bytes());
    blob.extend_from_slice(&(uv_comp.len() as u32).to_le_bytes());
    blob.extend_from_slice(&uv_comp);
    for layer in layers {
        blob.extend_from_slice(&layer.flags.to_le_bytes());
        blob.extend_from_slice(&layer.normal_scale.to_le_bytes());
        for buf in [&layer.albedo_srgba, &layer.normal_rgba, &layer.orm_rgba] {
            if buf.is_empty() {
                blob.extend_from_slice(&0u32.to_le_bytes());
            } else {
                let comp = lz4_flex::block::compress_prepend_size(buf);
                blob.extend_from_slice(&(comp.len() as u32).to_le_bytes());
                blob.extend_from_slice(&comp);
            }
        }
    }
    blob
}

fn decode_spxg_v2_gstex_blob(blob: &[u8]) -> Option<SplatGstexData> {
    if blob.len() < 16 {
        return None;
    }
    let atlas_dim = u32::from_le_bytes(blob[0..4].try_into().ok()?);
    let layer_count = u32::from_le_bytes(blob[4..8].try_into().ok()?) as usize;
    let uv_count = u32::from_le_bytes(blob[8..12].try_into().ok()?) as usize;
    let uv_comp_len = u32::from_le_bytes(blob[12..16].try_into().ok()?) as usize;
    if atlas_dim == 0 || atlas_dim > 4096 || layer_count == 0 || layer_count > 256 {
        return None;
    }
    let mut off = 16usize;
    if off.checked_add(uv_comp_len)? > blob.len() {
        return None;
    }
    let uv_raw = lz4_flex::block::decompress_size_prepended(&blob[off..off + uv_comp_len]).ok()?;
    off += uv_comp_len;
    let uv_stride = std::mem::size_of::<SplatGstexUvGpu>();
    if uv_raw.len() != uv_count.checked_mul(uv_stride)? {
        return None;
    }
    let mut uvs = vec![SplatGstexUvGpu::default(); uv_count];
    bytemuck::cast_slice_mut::<SplatGstexUvGpu, u8>(&mut uvs).copy_from_slice(&uv_raw);

    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        if off + 8 > blob.len() {
            return None;
        }
        let flags = u32::from_le_bytes(blob[off..off + 4].try_into().ok()?);
        let normal_scale = f32::from_le_bytes(blob[off + 4..off + 8].try_into().ok()?);
        off += 8;
        let mut planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for plane in &mut planes {
            if off + 4 > blob.len() {
                return None;
            }
            let clen = u32::from_le_bytes(blob[off..off + 4].try_into().ok()?) as usize;
            off += 4;
            if clen > 0 {
                if off.checked_add(clen)? > blob.len() {
                    return None;
                }
                *plane = lz4_flex::block::decompress_size_prepended(&blob[off..off + clen]).ok()?;
                off += clen;
            }
        }
        let [albedo_srgba, normal_rgba, orm_rgba] = planes;
        layers.push(GstexMaterialLayer {
            albedo_srgba,
            normal_rgba,
            orm_rgba,
            flags,
            normal_scale,
        });
    }
    Some(SplatGstexData {
        atlas_dim,
        layers,
        uvs,
    })
}

/// Derive conservative monotonic `SpxgV2ChunkLodError` entries for legacy `.spxg2` archives
/// that predate `SPXG_V2_FLAG_HAS_LOD_ERROR` or leaf-only rewritten archives.
pub fn derive_fallback_chunk_lod_errors(meta: &SpxgV2Metadata) -> Vec<SpxgV2ChunkLodError> {
    let n = meta.chunks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut self_errs = vec![0.0f32; n];
    // Chunks are stored coarse-to-fine; iterate reverse (fine-to-coarse) so children precede parents.
    for i in (0..n).rev() {
        let ce = &meta.chunks[i];
        let lvl = ce.lod_level();
        if lvl == 0 {
            self_errs[i] = 0.0;
        } else {
            let (_, r) = ce.bounds_sphere();
            let mut max_child = 0.0f32;
            let fc = ce.first_child as usize;
            let cc = ce.child_count() as usize;
            if ce.first_child != u32::MAX && fc + cc <= n {
                for &ch_e in &self_errs[fc..fc + cc] {
                    max_child = max_child.max(ch_e);
                }
            }
            let est = (r * 0.04 * (1u32 << (lvl.min(6) - 1)) as f32).max(1e-4);
            self_errs[i] = (max_child * 1.15 + 1e-4).max(est);
        }
    }
    let spheres: Vec<[f32; 4]> = meta
        .chunks
        .iter()
        .map(|ce| {
            let (c, r) = ce.bounds_sphere();
            [c[0], c[1], c[2], r]
        })
        .collect();
    let mut out = Vec::with_capacity(n);
    for (i, ce) in meta.chunks.iter().enumerate() {
        let (p_err, p_sph) = if ce.parent_chunk != u32::MAX && (ce.parent_chunk as usize) < n {
            let pi = ce.parent_chunk as usize;
            (self_errs[pi], spheres[pi])
        } else {
            (f32::INFINITY, spheres[i])
        };
        out.push(SpxgV2ChunkLodError {
            self_error: self_errs[i],
            parent_error: p_err,
            parent_sphere: p_sph,
        });
    }
    out
}

fn read_spxg_v2_pbr_and_gstex_from_file(
    file: &mut std::fs::File,
    meta: &SpxgV2Metadata,
) -> (Vec<u32>, SplatGstexData, Vec<SpxgV2ChunkLodError>) {
    let want_pbr = (meta.header.flags & SPXG_V2_FLAG_HAS_PBR_SIDEBAND) != 0;
    let want_gx = (meta.header.flags & SPXG_V2_FLAG_HAS_GSTEX) != 0;
    let want_lod_err = (meta.header.flags & SPXG_V2_FLAG_HAS_LOD_ERROR) != 0;
    if (!want_pbr && !want_gx && !want_lod_err) || meta.pages.is_empty() {
        return (Vec::new(), SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
    }
    let last_p = &meta.pages[meta.pages.len() - 1];
    let mut off = last_p.file_offset() + last_p.compressed_len as u64;
    let skip_blob = |f: &mut std::fs::File, cur: &mut u64| -> bool {
        if f.seek(SeekFrom::Start(*cur)).is_err() {
            return false;
        }
        let mut len_b = [0u8; 4];
        if f.read_exact(&mut len_b).is_err() {
            return false;
        }
        let comp_len = u32::from_le_bytes(len_b) as u64;
        *cur += 4 + comp_len;
        true
    };
    if (meta.header.flags & SPXG_V2_FLAG_HAS_SH) != 0 && meta.header.sh_degree > 0 {
        if !skip_blob(file, &mut off) {
            return (Vec::new(), SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
        }
    }
    if (meta.header.flags & SPXG_V2_FLAG_HAS_SKIN) != 0 {
        if !skip_blob(file, &mut off) {
            return (Vec::new(), SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
        }
    }
    let mut pbr_out = Vec::new();
    if want_pbr {
        if file.seek(SeekFrom::Start(off)).is_err() {
            return (pbr_out, SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
        }
        let mut len_b = [0u8; 4];
        if file.read_exact(&mut len_b).is_err() {
            return (pbr_out, SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
        }
        let comp_len = u32::from_le_bytes(len_b) as usize;
        off += 4 + comp_len as u64;
        if comp_len > 0 && comp_len <= 256 * 1024 * 1024 {
            let mut comp = vec![0u8; comp_len];
            if file.read_exact(&mut comp).is_ok() {
                if let Ok(raw) = lz4_flex::block::decompress_size_prepended(&comp) {
                    if raw.len() == (meta.header.total_splats as usize) * 4 {
                        pbr_out.reserve(meta.header.total_splats as usize);
                        for ch in raw.chunks_exact(4) {
                            pbr_out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                        }
                    }
                }
            }
        }
    }
    let mut gx_out = SplatGstexData::default();
    if want_gx {
        if file.seek(SeekFrom::Start(off)).is_ok() {
            let mut len_b = [0u8; 4];
            if file.read_exact(&mut len_b).is_ok() {
                let blob_len = u32::from_le_bytes(len_b) as usize;
                off += 4 + blob_len as u64;
                if blob_len > 0 && blob_len <= 512 * 1024 * 1024 {
                    let mut blob = vec![0u8; blob_len];
                    if file.read_exact(&mut blob).is_ok() {
                        if let Some(gx) = decode_spxg_v2_gstex_blob(&blob) {
                            if gx.uvs.len() == meta.header.total_splats as usize {
                                gx_out = gx;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut lod_errs = Vec::new();
    if want_lod_err {
        if file.seek(SeekFrom::Start(off)).is_ok() {
            let mut len_b = [0u8; 4];
            if file.read_exact(&mut len_b).is_ok() {
                let comp_len = u32::from_le_bytes(len_b) as usize;
                if comp_len > 0 && comp_len <= 64 * 1024 * 1024 {
                    let mut comp = vec![0u8; comp_len];
                    if file.read_exact(&mut comp).is_ok() {
                        if let Ok(raw) = lz4_flex::block::decompress_size_prepended(&comp) {
                            if raw.len() == meta.chunks.len() * std::mem::size_of::<SpxgV2ChunkLodError>() {
                                lod_errs = bytemuck::cast_slice::<u8, SpxgV2ChunkLodError>(&raw).to_vec();
                            }
                        }
                    }
                }
            }
        }
    }
    if lod_errs.len() != meta.chunks.len() {
        lod_errs = derive_fallback_chunk_lod_errors(meta);
    }
    (pbr_out, gx_out, lod_errs)
}

fn parse_spxg_v2_pbr_and_gstex_from_bytes(
    bytes: &[u8],
    meta: &SpxgV2Metadata,
) -> (Vec<u32>, SplatGstexData, Vec<SpxgV2ChunkLodError>) {
    let want_pbr = (meta.header.flags & SPXG_V2_FLAG_HAS_PBR_SIDEBAND) != 0;
    let want_gx = (meta.header.flags & SPXG_V2_FLAG_HAS_GSTEX) != 0;
    let want_lod_err = (meta.header.flags & SPXG_V2_FLAG_HAS_LOD_ERROR) != 0;
    if (!want_pbr && !want_gx && !want_lod_err) || meta.pages.is_empty() {
        return (Vec::new(), SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
    }
    let last_p = &meta.pages[meta.pages.len() - 1];
    let mut off = (last_p.file_offset() + last_p.compressed_len as u64) as usize;
    if (meta.header.flags & SPXG_V2_FLAG_HAS_SH) != 0 && meta.header.sh_degree > 0 {
        if off + 4 > bytes.len() {
            return (Vec::new(), SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
        }
        let comp_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        off = off.saturating_add(4 + comp_len);
    }
    if (meta.header.flags & SPXG_V2_FLAG_HAS_SKIN) != 0 {
        if off + 4 > bytes.len() {
            return (Vec::new(), SplatGstexData::default(), derive_fallback_chunk_lod_errors(meta));
        }
        let comp_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        off = off.saturating_add(4 + comp_len);
    }
    let mut pbr_out = Vec::new();
    if want_pbr && off + 4 <= bytes.len() {
        let comp_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + comp_len <= bytes.len() {
            if let Ok(raw) =
                lz4_flex::block::decompress_size_prepended(&bytes[off..off + comp_len])
            {
                if raw.len() == (meta.header.total_splats as usize) * 4 {
                    pbr_out.reserve(meta.header.total_splats as usize);
                    for ch in raw.chunks_exact(4) {
                        pbr_out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                }
            }
            off = off.saturating_add(comp_len);
        }
    }
    let mut gx_out = SplatGstexData::default();
    if want_gx && off + 4 <= bytes.len() {
        let blob_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + blob_len <= bytes.len() {
            if let Some(gx) = decode_spxg_v2_gstex_blob(&bytes[off..off + blob_len]) {
                if gx.uvs.len() == meta.header.total_splats as usize {
                    gx_out = gx;
                }
            }
            off = off.saturating_add(blob_len);
        }
    }
    let mut lod_errs = Vec::new();
    if want_lod_err && off + 4 <= bytes.len() {
        let comp_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + comp_len <= bytes.len() {
            if let Ok(raw) =
                lz4_flex::block::decompress_size_prepended(&bytes[off..off + comp_len])
            {
                if raw.len() == meta.chunks.len() * std::mem::size_of::<SpxgV2ChunkLodError>() {
                    lod_errs = bytemuck::cast_slice::<u8, SpxgV2ChunkLodError>(&raw).to_vec();
                }
            }
        }
    }
    if lod_errs.len() != meta.chunks.len() {
        lod_errs = derive_fallback_chunk_lod_errors(meta);
    }
    (pbr_out, gx_out, lod_errs)
}

fn decompress_page_indices_parallel(
    bytes: &[u8],
    pages: &[SpxgV2PageEntry],
    indices: &[usize],
) -> Result<Vec<Vec<SplatGpu>>, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let n = indices.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(8);
        if threads > 1 && n >= 16 {
            let per_thread = n.div_ceil(threads);
            let mut results: Vec<Result<Vec<SplatGpu>, String>> = (0..n).map(|_| Ok(Vec::new())).collect();
            std::thread::scope(|s| {
                let mut offset = 0usize;
                for slice in results.chunks_mut(per_thread) {
                    let start = offset;
                    offset += slice.len();
                    s.spawn(move || {
                        for (i, dst) in slice.iter_mut().enumerate() {
                            let p_idx = indices[start + i];
                            let p = &pages[p_idx];
                            let off = p.file_offset() as usize;
                            let end = off + p.compressed_len as usize;
                            if end > bytes.len() {
                                *dst = Err(format!("SPXG v2 page {p_idx} out of bounds"));
                            } else {
                                *dst = decompress_spxg_v2_page(&bytes[off..end], p);
                            }
                        }
                    });
                }
            });
            return results.into_iter().collect();
        }
    }

    let mut out = Vec::with_capacity(indices.len());
    for &p_idx in indices {
        let p = &pages[p_idx];
        let off = p.file_offset() as usize;
        let end = off + p.compressed_len as usize;
        if end > bytes.len() {
            return Err(format!("SPXG v2 page {p_idx} out of bounds"));
        }
        out.push(decompress_spxg_v2_page(&bytes[off..end], p)?);
    }
    Ok(out)
}

/// One decompressed fine-LOD page ready to upload into `GpuSplatPool`.
#[derive(Clone, Debug)]
pub struct StreamedPageBatch {
    pub page_index: usize,
    pub lod_level: u8,
    pub first_chunk: u32,
    pub chunk_count: u32,
    pub splats: Vec<SplatGpu>,
    /// Parent chunk indices in `SpxgV2Metadata::chunks` whose FULL set of children became
    /// resident with this batch (caller atomically sets `CLUSTER_FLAG_SUBDIVIDED` on them!).
    pub newly_subdivided_parents: Vec<u32>,
}

/// Snapshot of progressive streaming state.
#[derive(Clone, Copy, Debug)]
pub struct SpxgV2StreamProgress {
    pub resident_chunks: u32,
    pub total_chunks: u32,
    pub resident_splats: u32,
    pub total_splats: u32,
    pub resident_pages: u32,
    pub total_pages: u32,
    pub is_complete: bool,
    pub ttff_ms: f32,
}

#[cfg(not(target_arch = "wasm32"))]
struct WorkerDecodedPage {
    page_index: usize,
    splats: Vec<SplatGpu>,
    override_chunk_bounds: Option<Vec<([f32; 3], [f32; 3])>>,
    override_chunk_sizes: Option<Vec<u16>>,
    leaf_perm: Option<Vec<u32>>,
}

struct LegacyKdRepackOutput {
    splats: Vec<SplatGpu>,
    chunk_bounds: Vec<([f32; 3], [f32; 3])>,
    chunk_sizes: Vec<u16>,
    leaf_perm: Vec<u32>,
}

/// Repack a contiguous `LOD 0` splat array from a legacy `.spxg2` asset into 256-aligned
/// longest-world-axis KD-split leaf chunks, preserving `CLUSTER_FLAG_BOUNDARY_ORDERED`
/// and returning exact per-chunk tightened 3-sigma AABBs + bijective leaf permutation.
fn repack_legacy_leaf_splats_kd(
    leaf_splats: &[SplatGpu],
    axis_scale: Vec3,
    boundary_ordered: bool,
    oct12_normals: bool,
) -> LegacyKdRepackOutput {
    let (kd_order, kd_ranges) = kd_split_indices_by_axis(leaf_splats, axis_scale, CHUNK_LOD_SIZE);
    let n = leaf_splats.len();
    let mut out_splats = Vec::with_capacity(n);
    let mut out_perm = Vec::with_capacity(n);
    let mut out_bounds = Vec::with_capacity(kd_ranges.len());
    let mut out_sizes = Vec::with_capacity(kd_ranges.len());
    let mut chunk_buf: Vec<SplatGpu> = Vec::with_capacity(CHUNK_LOD_SIZE);
    let mut idx_buf: Vec<u32> = Vec::with_capacity(CHUNK_LOD_SIZE);

    for (lo, hi) in kd_ranges {
        chunk_buf.clear();
        idx_buf.clear();
        for &src in &kd_order[lo..hi] {
            chunk_buf.push(leaf_splats[src as usize]);
            idx_buf.push(src);
        }
        if boundary_ordered {
            let _ = sort_chunk_by_boundary_importance_indexed(
                &mut chunk_buf,
                &mut idx_buf,
                None,
                oct12_normals,
            );
        }
        let bounds = compute_chunk_aabb_3sigma(&chunk_buf);
        out_sizes.push(chunk_buf.len() as u16);
        out_bounds.push(bounds);
        out_splats.extend_from_slice(&chunk_buf);
        out_perm.extend_from_slice(&idx_buf);
    }

    LegacyKdRepackOutput {
        splats: out_splats,
        chunk_bounds: out_bounds,
        chunk_sizes: out_sizes,
        leaf_perm: out_perm,
    }
}

/// Apply an in-place permutation to `slice[offset..offset + perm.len()]`.
fn permute_subslice<T: Copy>(slice: &mut [T], offset: usize, perm: &[u32]) {
    let end = offset.saturating_add(perm.len());
    if end > slice.len() || perm.is_empty() {
        return;
    }
    let sub = &mut slice[offset..end];
    let mut tmp = Vec::with_capacity(perm.len());
    for &src in perm {
        tmp.push(sub[src as usize]);
    }
    sub.copy_from_slice(&tmp);
}

/// Coarse-First Progressive Background Streamer for `SPXG v2` files and VFS archives.
///
/// 1. `open_path` / `open_bytes` synchronously reads ONLY the header + tables + coarse root
///    pages (`0..coarse_page_count`), returning in milliseconds for instant Time-To-First-Frame!
/// 2. Background worker (native) or progressive slice decoder (WASM) decompresses fine pages
///    sorted by `(lod_level DESC, distance_to_camera ASC)`.
/// 3. `poll_ready_pages` tracks per-parent child residency and reports `newly_subdivided_parents`
///    for atomic zero-hole, zero-overdraw `CLUSTER_FLAG_SUBDIVIDED` handoff!
pub struct SpxgV2Streamer {
    pub meta: SpxgV2Metadata,
    pub coarse_splats: Vec<SplatGpu>,
    /// Optional P0 continuous per-splat PBR sideband for all LODs (`total_splats` u32s when present).
    pub pbr_sideband: Vec<u32>,
    /// Optional P1 GStex UV sideband (`total_splats` entries) & PBR material atlas layers.
    pub gstex: SplatGstexData,
    /// Prefix-sum splat offset of each chunk into `pbr_sideband` / `gstex.uvs` (`total_chunks` entries).
    pub chunk_splat_offsets: Vec<u32>,
    /// Monotonic per-chunk LOD error & parent sphere metadata (`total_chunks` entries) for GPU Cluster-Tree Cut.
    pub chunk_lod_errors: Vec<SpxgV2ChunkLodError>,
    pub ttff_ms: f32,
    /// True when opened in `DeferredSmallLeaf` mode (`0` coarse splats on Frame 0, LOD 0 leaves streamed directly).
    pub deferred_small_leaf: bool,
    /// True when opened in `DirectLeafSmall` mode (intermediate parent LODs bypassed on Frame 0).
    pub direct_leaf_immediate: bool,
    resident_pages: Vec<bool>,
    resident_chunks: Vec<bool>,
    resident_child_counts: Vec<u16>,
    resident_chunk_count: u32,
    resident_splat_count: u32,
    resident_page_count: u32,
    legacy_kd_split: bool,
    total_leaf_pages: u32,
    resident_leaf_pages: u32,
    pending_leaf_parents: Vec<u32>,
    #[cfg(not(target_arch = "wasm32"))]
    cam_pos: Arc<[AtomicU32; 3]>,
    #[cfg(not(target_arch = "wasm32"))]
    cancel: Arc<AtomicBool>,
    #[cfg(not(target_arch = "wasm32"))]
    rx: Option<mpsc::Receiver<WorkerDecodedPage>>,
    #[cfg(not(target_arch = "wasm32"))]
    in_flight_queued: Arc<AtomicU32>,
    #[cfg(not(target_arch = "wasm32"))]
    parked_job: Arc<Mutex<Option<Box<StreamJobState>>>>,
    #[cfg(target_arch = "wasm32")]
    wasm_bytes: Option<Arc<[u8]>>,
    #[cfg(target_arch = "wasm32")]
    wasm_cam_pos: Vec3,
}

/// Small SPXG v2 assets at or below this leaf splat count bypass intermediate LOD1..LODmax parent
/// chunks when opened in `DirectLeafSmall` or `DeferredSmallLeaf` mode, eliminating 25-51% parent
/// splat bloat and dead `SUBDIVIDED` clusters on modular city props (GPU-03).
pub const SMALL_SPXG_DIRECT_LEAF_SPLATS: u32 = 2_048;

/// Opening strategy for `SpxgV2Streamer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpxgV2OpenMode {
    /// Standard coarse-first progressive streaming (all LOD levels starting from coarse root).
    CoarseFirst,
    /// Small assets (`leaf_splat_count <= SMALL_SPXG_DIRECT_LEAF_SPLATS`) skip intermediate parent
    /// LODs and load LOD 0 leaves immediately on Frame 0 (zero parent bloat, zero worker round-trips).
    DirectLeafSmall,
    /// Multi-asset modular city mode (GPU-03): small assets (`leaf_splat_count <= SMALL_SPXG_DIRECT_LEAF_SPLATS`)
    /// read ONLY header + tables on Frame 0 (`0` coarse splats uploaded -> slashes TTFF and keeps
    /// scene coarse/leaf ratio ~6.5%), then stream ONLY LOD 0 leaf pages on the shared worker pool.
    DeferredSmallLeaf,
}

/// Rewrite an `SpxgV2Metadata` (+ optional PBR & GStex sidebands) in-memory to retain ONLY LOD 0
/// leaf chunks & pages, eliminating intermediate parent splats and dead `SUBDIVIDED` clusters.
/// Returns `true` if rewritten to leaf-only mode.
fn rewrite_meta_to_leaf_only(
    meta: &mut SpxgV2Metadata,
    pbr_sideband: &mut Vec<u32>,
    gstex: &mut SplatGstexData,
    deferred: bool,
) -> bool {
    let leaf_chunk_start = meta.header.leaf_chunk_start as usize;
    let leaf_chunk_count = meta.header.leaf_chunk_count as usize;
    if leaf_chunk_count == 0 || leaf_chunk_start + leaf_chunk_count > meta.chunks.len() {
        return false;
    }
    let leaf_pages_orig: Vec<SpxgV2PageEntry> = meta
        .pages
        .iter()
        .copied()
        .filter(|p| p.lod_level() == 0)
        .collect();
    if leaf_pages_orig.is_empty() {
        return false;
    }
    let leaf_splat_start: usize = meta.chunks[..leaf_chunk_start]
        .iter()
        .map(|c| c.splat_count() as usize)
        .sum();
    let leaf_splat_count = meta.header.leaf_splat_count as usize;
    let page_sum_splats: usize = leaf_pages_orig.iter().map(|p| p.splat_count as usize).sum();
    if page_sum_splats != leaf_splat_count {
        return false;
    }

    let mut new_pages = Vec::with_capacity(leaf_pages_orig.len());
    let mut new_chunks = Vec::with_capacity(leaf_chunk_count);
    for (new_p_idx, mut p) in leaf_pages_orig.into_iter().enumerate() {
        let orig_first = p.first_chunk as usize;
        let cnt = p.chunk_count as usize;
        if orig_first < leaf_chunk_start || orig_first + cnt > leaf_chunk_start + leaf_chunk_count {
            return false;
        }
        p.first_chunk = (orig_first - leaf_chunk_start) as u32;
        p.lod_and_flags = 0;
        new_pages.push(p);
        for c_orig in &meta.chunks[orig_first..orig_first + cnt] {
            let mut ce = *c_orig;
            ce.parent_chunk = u32::MAX;
            ce.first_child = u32::MAX;
            ce.page_index = new_p_idx as u32;
            // Clear child_count (upper 16 bits) and lod_level (lower 8 bits), keep splat_count & boundary_count.
            ce.packed_counts &= 0xFFFF;
            ce.packed_lod &= !0xFF;
            new_chunks.push(ce);
        }
    }
    if new_chunks.len() != leaf_chunk_count {
        return false;
    }

    if !pbr_sideband.is_empty() && leaf_splat_start + leaf_splat_count <= pbr_sideband.len() {
        *pbr_sideband = pbr_sideband[leaf_splat_start..leaf_splat_start + leaf_splat_count].to_vec();
    }
    if !gstex.uvs.is_empty() && leaf_splat_start + leaf_splat_count <= gstex.uvs.len() {
        gstex.uvs = gstex.uvs[leaf_splat_start..leaf_splat_start + leaf_splat_count].to_vec();
    }

    meta.chunks = new_chunks;
    meta.pages = new_pages;
    meta.header.total_chunks = leaf_chunk_count as u32;
    meta.header.leaf_chunk_start = 0;
    meta.header.leaf_chunk_count = leaf_chunk_count as u32;
    meta.header.total_splats = leaf_splat_count as u32;
    meta.header.page_count = meta.pages.len() as u32;
    meta.header.max_lod = 0;
    if deferred {
        meta.header.coarse_chunk_count = 0;
        meta.header.coarse_page_count = 0;
    } else {
        meta.header.coarse_chunk_count = leaf_chunk_count as u32;
        meta.header.coarse_page_count = meta.pages.len() as u32;
    }
    true
}

impl SpxgV2Streamer {
    /// Open an `SPXG v2` file on disk: reads ONLY the coarse root synchronously for instant TTFF,
    /// then streams fine LOD pages asynchronously on a background worker thread.
    pub fn open_path(path: &Path, initial_camera_pos: Vec3) -> Result<Self, String> {
        Self::open_path_with_mode(path, initial_camera_pos, Vec3::ONE, SpxgV2OpenMode::CoarseFirst)
    }

    /// Open an `SPXG v2` file on disk with instance world axis scaling so legacy non-KD-split
    /// `.spxg2` files split along their longest world axis during background streaming.
    pub fn open_path_with_axis_scale(
        path: &Path,
        initial_camera_pos: Vec3,
        axis_scale: Vec3,
    ) -> Result<Self, String> {
        Self::open_path_with_mode(path, initial_camera_pos, axis_scale, SpxgV2OpenMode::CoarseFirst)
    }

    /// Open an `SPXG v2` file on disk with explicit small-asset streaming policy (`SpxgV2OpenMode`).
    pub fn open_path_with_mode(
        path: &Path,
        initial_camera_pos: Vec3,
        axis_scale: Vec3,
        mode: SpxgV2OpenMode,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open SPXG v2 '{}': {e}", path.display()))?;
        let mut meta = read_spxg_v2_metadata_from_file(&mut file)?;
        let (mut pbr_sideband, mut gstex, mut chunk_lod_errors) =
            read_spxg_v2_pbr_and_gstex_from_file(&mut file, &meta);

        let is_small = meta.header.leaf_splat_count <= SMALL_SPXG_DIRECT_LEAF_SPLATS;
        let use_deferred = mode == SpxgV2OpenMode::DeferredSmallLeaf && is_small;
        let use_direct_leaf =
            (mode == SpxgV2OpenMode::DirectLeafSmall && is_small && meta.header.max_lod > 0)
                || use_deferred;
        let mut bypassed_parents = false;
        if use_direct_leaf {
            bypassed_parents =
                rewrite_meta_to_leaf_only(&mut meta, &mut pbr_sideband, &mut gstex, use_deferred);
            if bypassed_parents {
                chunk_lod_errors = derive_fallback_chunk_lod_errors(&meta);
            }
        }

        // Synchronously read ONLY coarse root pages [0..coarse_page_count] (0 reads if deferred!).
        let coarse_n = meta.header.coarse_page_count as usize;
        let coarse_splats = if coarse_n > 0 {
            let first_off = meta.pages[0].file_offset();
            let last_p = &meta.pages[coarse_n - 1];
            let coarse_span =
                (last_p.file_offset() + last_p.compressed_len as u64 - first_off) as usize;
            let mut coarse_buf = vec![0u8; coarse_span];
            file.seek(SeekFrom::Start(first_off))
                .map_err(|e| format!("Failed to seek SPXG v2 coarse root: {e}"))?;
            file.read_exact(&mut coarse_buf)
                .map_err(|e| format!("Failed to read SPXG v2 coarse root: {e}"))?;

            let mut out = Vec::with_capacity(
                meta.pages[..coarse_n].iter().map(|p| p.splat_count as usize).sum(),
            );
            for p in &meta.pages[..coarse_n] {
                let rel = (p.file_offset() - first_off) as usize;
                let decoded =
                    decompress_spxg_v2_page(&coarse_buf[rel..rel + p.compressed_len as usize], p)?;
                out.extend_from_slice(&decoded);
            }
            out
        } else {
            Vec::new()
        };
        let ttff_ms = t0.elapsed().as_secs_f32() * 1000.0;

        Self::finish_init(
            meta,
            coarse_splats,
            pbr_sideband,
            gstex,
            chunk_lod_errors,
            ttff_ms,
            StreamSource::File(path.to_path_buf()),
            initial_camera_pos,
            axis_scale,
            bypassed_parents && use_deferred,
            bypassed_parents && !use_deferred,
        )
    }

    /// Open an `SPXG v2` archive from an in-memory `Arc<[u8]>` (VFS / `.splaxpak` / WASM).
    pub fn open_bytes(bytes: Arc<[u8]>, initial_camera_pos: Vec3) -> Result<Self, String> {
        Self::open_bytes_with_mode(bytes, initial_camera_pos, Vec3::ONE, SpxgV2OpenMode::CoarseFirst)
    }

    /// Open an `SPXG v2` archive from an in-memory `Arc<[u8]>` with instance world axis scaling.
    pub fn open_bytes_with_axis_scale(
        bytes: Arc<[u8]>,
        initial_camera_pos: Vec3,
        axis_scale: Vec3,
    ) -> Result<Self, String> {
        Self::open_bytes_with_mode(bytes, initial_camera_pos, axis_scale, SpxgV2OpenMode::CoarseFirst)
    }

    /// Open an `SPXG v2` archive from in-memory bytes with explicit small-asset streaming policy.
    pub fn open_bytes_with_mode(
        bytes: Arc<[u8]>,
        initial_camera_pos: Vec3,
        axis_scale: Vec3,
        mode: SpxgV2OpenMode,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut meta = parse_spxg_v2_metadata_from_bytes(&bytes)?;
        let (mut pbr_sideband, mut gstex, mut chunk_lod_errors) =
            parse_spxg_v2_pbr_and_gstex_from_bytes(&bytes, &meta);

        let is_small = meta.header.leaf_splat_count <= SMALL_SPXG_DIRECT_LEAF_SPLATS;
        let use_deferred = mode == SpxgV2OpenMode::DeferredSmallLeaf && is_small;
        let use_direct_leaf =
            (mode == SpxgV2OpenMode::DirectLeafSmall && is_small && meta.header.max_lod > 0)
                || use_deferred;
        let mut bypassed_parents = false;
        if use_direct_leaf {
            bypassed_parents =
                rewrite_meta_to_leaf_only(&mut meta, &mut pbr_sideband, &mut gstex, use_deferred);
            if bypassed_parents {
                chunk_lod_errors = derive_fallback_chunk_lod_errors(&meta);
            }
        }

        let coarse_n = meta.header.coarse_page_count as usize;
        let mut coarse_splats = Vec::with_capacity(
            meta.pages[..coarse_n].iter().map(|p| p.splat_count as usize).sum(),
        );
        for p in &meta.pages[..coarse_n] {
            let off = p.file_offset() as usize;
            let end = off + p.compressed_len as usize;
            if end > bytes.len() {
                return Err("SPXG v2 coarse page out of bounds".to_string());
            }
            let decoded = decompress_spxg_v2_page(&bytes[off..end], p)?;
            coarse_splats.extend_from_slice(&decoded);
        }
        let ttff_ms = t0.elapsed().as_secs_f32() * 1000.0;

        Self::finish_init(
            meta,
            coarse_splats,
            pbr_sideband,
            gstex,
            chunk_lod_errors,
            ttff_ms,
            StreamSource::Bytes(bytes),
            initial_camera_pos,
            axis_scale,
            bypassed_parents && use_deferred,
            bypassed_parents && !use_deferred,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        mut meta: SpxgV2Metadata,
        mut coarse_splats: Vec<SplatGpu>,
        mut pbr_sideband: Vec<u32>,
        mut gstex: SplatGstexData,
        chunk_lod_errors: Vec<SpxgV2ChunkLodError>,
        ttff_ms: f32,
        source: StreamSource,
        initial_camera_pos: Vec3,
        axis_scale: Vec3,
        deferred_small_leaf: bool,
        direct_leaf_immediate: bool,
    ) -> Result<Self, String> {
        let total_pages = meta.pages.len();
        let total_chunks = meta.chunks.len();
        let coarse_pages = meta.header.coarse_page_count as usize;
        let coarse_chunks = meta.header.coarse_chunk_count as usize;
        let boundary_ordered = (meta.header.flags & SPXG_V2_FLAG_BOUNDARY_ORDERED) != 0;
        let oct12_normals = (meta.header.flags & SPXG_V2_FLAG_OCT12_NORMALS) != 0;
        let legacy_kd_split = (meta.header.flags & SPXG_V2_FLAG_KD_SPLIT) == 0
            && meta.header.leaf_chunk_count >= 2
            && meta.header.leaf_splat_count > CHUNK_LOD_SIZE as u32;

        // If this legacy `.spxg2` has `max_lod == 0` (all leaf chunks already in `coarse_splats`),
        // KD-split them synchronously right here (<0.1ms for small single-LOD assets).
        if legacy_kd_split
            && coarse_pages == total_pages
            && coarse_splats.len() == meta.header.leaf_splat_count as usize
            && meta.chunks.len() == meta.header.leaf_chunk_count as usize
        {
            let repacked = repack_legacy_leaf_splats_kd(
                &coarse_splats,
                axis_scale,
                boundary_ordered,
                oct12_normals,
            );
            if repacked.chunk_sizes.len() == meta.chunks.len() {
                coarse_splats = repacked.splats;
                for (ci, chunk) in meta.chunks.iter_mut().enumerate() {
                    chunk.aabb_min = repacked.chunk_bounds[ci].0;
                    chunk.aabb_max = repacked.chunk_bounds[ci].1;
                    let cc = chunk.child_count() as u32;
                    chunk.packed_counts = (repacked.chunk_sizes[ci] as u32) | (cc << 16);
                }
                permute_subslice(&mut pbr_sideband, 0, &repacked.leaf_perm);
                permute_subslice(&mut gstex.uvs, 0, &repacked.leaf_perm);
            }
        }

        let mut resident_pages = vec![false; total_pages];
        for slot in resident_pages.iter_mut().take(coarse_pages) {
            *slot = true;
        }
        let mut resident_chunks = vec![false; total_chunks];
        for slot in resident_chunks.iter_mut().take(coarse_chunks) {
            *slot = true;
        }
        let resident_child_counts = vec![0u16; total_chunks];
        let resident_splat_count = coarse_splats.len() as u32;
        let mut chunk_splat_offsets = Vec::with_capacity(total_chunks);
        let mut acc_off = 0u32;
        for c in &meta.chunks {
            chunk_splat_offsets.push(acc_off);
            acc_off = acc_off.saturating_add(c.splat_count() as u32);
        }
        let total_leaf_pages = meta
            .pages
            .iter()
            .skip(coarse_pages)
            .filter(|p| p.lod_level() == 0)
            .count() as u32;
        let worker_legacy_kd = legacy_kd_split && total_leaf_pages > 0;

        #[cfg(not(target_arch = "wasm32"))]
        {
            let cam_pos = Arc::new([
                AtomicU32::new(initial_camera_pos.x.to_bits()),
                AtomicU32::new(initial_camera_pos.y.to_bits()),
                AtomicU32::new(initial_camera_pos.z.to_bits()),
            ]);
            let cancel = Arc::new(AtomicBool::new(false));
            let in_flight_queued = Arc::new(AtomicU32::new(0));
            let parked_job: Arc<Mutex<Option<Box<StreamJobState>>>> = Arc::new(Mutex::new(None));
            let rx = if coarse_pages < total_pages {
                let (tx, rx) = mpsc::channel::<WorkerDecodedPage>();
                let worker_pages = meta.pages.clone();
                let worker_centers: Vec<Vec3> = meta
                    .pages
                    .iter()
                    .map(|p| {
                        let c0 = &meta.chunks[p.first_chunk as usize];
                        let c1 = &meta.chunks[(p.first_chunk + p.chunk_count - 1) as usize];
                        0.5 * (c0.center() + c1.center())
                    })
                    .collect();
                let job = StreamJobState::new(
                    source,
                    worker_pages,
                    worker_centers,
                    coarse_pages,
                    Arc::clone(&cam_pos),
                    Arc::clone(&cancel),
                    tx,
                    Arc::clone(&in_flight_queued),
                    Arc::clone(&parked_job),
                    worker_legacy_kd,
                    axis_scale,
                    boundary_ordered,
                    oct12_normals,
                    meta.header.leaf_chunk_count as usize,
                    meta.header.leaf_splat_count as usize,
                );
                global_stream_worker_pool().enqueue(Box::new(job));
                Some(rx)
            } else {
                None
            };

            Ok(Self {
                meta,
                coarse_splats,
                pbr_sideband,
                gstex,
                chunk_splat_offsets,
                chunk_lod_errors,
                ttff_ms,
                deferred_small_leaf,
                direct_leaf_immediate,
                resident_pages,
                resident_chunks,
                resident_child_counts,
                resident_chunk_count: coarse_chunks as u32,
                resident_splat_count,
                resident_page_count: coarse_pages as u32,
                legacy_kd_split: worker_legacy_kd,
                total_leaf_pages,
                resident_leaf_pages: 0,
                pending_leaf_parents: Vec::new(),
                cam_pos,
                cancel,
                rx,
                in_flight_queued,
                parked_job,
            })
        }

        #[cfg(target_arch = "wasm32")]
        {
            let _ = (axis_scale, worker_legacy_kd);
            let wasm_bytes = match source {
                StreamSource::Bytes(b) => Some(b),
                StreamSource::File(_) => None,
            };
            Ok(Self {
                meta,
                coarse_splats,
                pbr_sideband,
                gstex,
                chunk_splat_offsets,
                chunk_lod_errors,
                ttff_ms,
                deferred_small_leaf,
                direct_leaf_immediate,
                resident_pages,
                resident_chunks,
                resident_child_counts,
                resident_chunk_count: coarse_chunks as u32,
                resident_splat_count,
                resident_page_count: coarse_pages as u32,
                legacy_kd_split: false,
                total_leaf_pages,
                resident_leaf_pages: 0,
                pending_leaf_parents: Vec::new(),
                wasm_bytes,
                wasm_cam_pos: initial_camera_pos,
            })
        }
    }

    /// Update the active camera position used to prioritize remaining fine LOD pages.
    pub fn update_camera_focus(&mut self, pos: Vec3) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.cam_pos[0].store(pos.x.to_bits(), Ordering::Relaxed);
            self.cam_pos[1].store(pos.y.to_bits(), Ordering::Relaxed);
            self.cam_pos[2].store(pos.z.to_bits(), Ordering::Relaxed);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.wasm_cam_pos = pos;
        }
    }

    /// Drain up to `max_pages` newly decompressed fine LOD pages (non-blocking) and compute
    /// atomic parent-chunk subdivisions (`newly_subdivided_parents`).
    pub fn poll_ready_pages(&mut self, max_pages: usize) -> Vec<StreamedPageBatch> {
        let mut batches = Vec::new();
        if max_pages == 0 || self.is_complete() {
            return batches;
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut decoded_list = Vec::new();
            if let Some(ref rx) = self.rx {
                for _ in 0..max_pages {
                    match rx.try_recv() {
                        Ok(item) => {
                            self.in_flight_queued.fetch_sub(1, Ordering::AcqRel);
                            decoded_list.push(item);
                        }
                        Err(_) => break,
                    }
                }
            }
            if !decoded_list.is_empty()
                && self.in_flight_queued.load(Ordering::Acquire) < STREAM_JOB_RESUME_THRESHOLD
            {
                if let Ok(mut guard) = self.parked_job.lock() {
                    if let Some(job) = guard.take() {
                        drop(guard);
                        global_stream_worker_pool().enqueue(job);
                    }
                }
            }
            for item in decoded_list {
                if let Some(batch) = self.ingest_decoded_page(
                    item.page_index,
                    item.splats,
                    item.override_chunk_bounds,
                    item.override_chunk_sizes,
                    item.leaf_perm,
                ) {
                    batches.push(batch);
                }
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            if let Some(ref bytes) = self.wasm_bytes.clone() {
                for _ in 0..max_pages {
                    let Some(next_idx) = self.pick_next_wasm_page() else {
                        break;
                    };
                    let p = &self.meta.pages[next_idx];
                    let off = p.file_offset() as usize;
                    let end = off + p.compressed_len as usize;
                    if end <= bytes.len() {
                        if let Ok(splats) = decompress_spxg_v2_page(&bytes[off..end], p) {
                            if let Some(batch) =
                                self.ingest_decoded_page(next_idx, splats, None, None, None)
                            {
                                batches.push(batch);
                            }
                        }
                    }
                }
            }
        }

        batches
    }

    #[cfg(target_arch = "wasm32")]
    fn pick_next_wasm_page(&self) -> Option<usize> {
        let mut best: Option<(u8, f32, usize)> = None;
        for (i, p) in self.meta.pages.iter().enumerate() {
            if self.resident_pages[i] {
                continue;
            }
            let c0 = &self.meta.chunks[p.first_chunk as usize];
            let d2 = c0.center().distance_squared(self.wasm_cam_pos);
            let lod = p.lod_level();
            let take = match best {
                None => true,
                Some((b_lod, b_d2, _)) => lod > b_lod || (lod == b_lod && d2 < b_d2),
            };
            if take {
                best = Some((lod, d2, i));
            }
        }
        best.map(|(_, _, i)| i)
    }

    fn ingest_decoded_page(
        &mut self,
        page_index: usize,
        splats: Vec<SplatGpu>,
        override_chunk_bounds: Option<Vec<([f32; 3], [f32; 3])>>,
        override_chunk_sizes: Option<Vec<u16>>,
        leaf_perm: Option<Vec<u32>>,
    ) -> Option<StreamedPageBatch> {
        if page_index >= self.meta.pages.len() || self.resident_pages[page_index] {
            return None;
        }
        self.resident_pages[page_index] = true;
        self.resident_page_count += 1;

        let p = self.meta.pages[page_index];
        let first_c = p.first_chunk as usize;
        let c_cnt = p.chunk_count as usize;
        if let Some(perm) = leaf_perm {
            let leaf_start_c = self.meta.header.leaf_chunk_start as usize;
            let leaf_splat_off = self
                .chunk_splat_offsets
                .get(leaf_start_c)
                .copied()
                .unwrap_or(0) as usize;
            permute_subslice(&mut self.pbr_sideband, leaf_splat_off, &perm);
            permute_subslice(&mut self.gstex.uvs, leaf_splat_off, &perm);
        }
        if let Some(bounds) = override_chunk_bounds {
            for (k, (bmin, bmax)) in bounds.into_iter().enumerate().take(c_cnt) {
                if let Some(ce) = self.meta.chunks.get_mut(first_c + k) {
                    ce.aabb_min = bmin;
                    ce.aabb_max = bmax;
                }
            }
        }
        if let Some(sizes) = override_chunk_sizes {
            for (k, sz) in sizes.into_iter().enumerate().take(c_cnt) {
                if let Some(ce) = self.meta.chunks.get_mut(first_c + k) {
                    let cc = ce.child_count() as u32;
                    ce.packed_counts = (sz as u32) | (cc << 16);
                }
            }
            // Recompute offsets from `first_c` onward to guarantee exact sideband indexing.
            let mut acc = self.chunk_splat_offsets.get(first_c).copied().unwrap_or(0);
            for ci in first_c..self.meta.chunks.len() {
                self.chunk_splat_offsets[ci] = acc;
                acc = acc.saturating_add(self.meta.chunks[ci].splat_count() as u32);
            }
        }

        let mut newly_subdivided = Vec::new();
        let defer_leaf_parents = self.legacy_kd_split && p.lod_level() == 0;
        for c_idx in p.first_chunk..(p.first_chunk + p.chunk_count) {
            let ci = c_idx as usize;
            if !self.resident_chunks[ci] {
                self.resident_chunks[ci] = true;
                self.resident_chunk_count += 1;
                let parent = self.meta.chunks[ci].parent_chunk;
                if parent != u32::MAX {
                    let pi = parent as usize;
                    self.resident_child_counts[pi] = self.resident_child_counts[pi].saturating_add(1);
                    if self.resident_child_counts[pi] >= self.meta.chunks[pi].child_count() {
                        if defer_leaf_parents {
                            self.pending_leaf_parents.push(parent);
                        } else {
                            newly_subdivided.push(parent);
                        }
                    }
                }
            }
        }
        if defer_leaf_parents {
            self.resident_leaf_pages += 1;
            if self.resident_leaf_pages >= self.total_leaf_pages {
                newly_subdivided.append(&mut self.pending_leaf_parents);
            }
        }
        self.resident_splat_count += splats.len() as u32;

        Some(StreamedPageBatch {
            page_index,
            lod_level: p.lod_level(),
            first_chunk: p.first_chunk,
            chunk_count: p.chunk_count,
            splats,
            newly_subdivided_parents: newly_subdivided,
        })
    }

    pub fn is_complete(&self) -> bool {
        self.resident_page_count as usize >= self.meta.pages.len()
    }

    pub fn progress(&self) -> SpxgV2StreamProgress {
        SpxgV2StreamProgress {
            resident_chunks: self.resident_chunk_count,
            total_chunks: self.meta.header.total_chunks,
            resident_splats: self.resident_splat_count,
            total_splats: self.meta.header.total_splats,
            resident_pages: self.resident_page_count,
            total_pages: self.meta.header.page_count,
            is_complete: self.is_complete(),
            ttff_ms: self.ttff_ms,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for SpxgV2Streamer {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.rx.take();
        if let Ok(mut guard) = self.parked_job.lock() {
            guard.take();
        }
    }
}

enum StreamSource {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    File(PathBuf),
    Bytes(Arc<[u8]>),
}

#[cfg(not(target_arch = "wasm32"))]
const STREAM_JOB_BATCH_PAGES: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const STREAM_JOB_MAX_IN_FLIGHT: u32 = 16;
#[cfg(not(target_arch = "wasm32"))]
const STREAM_JOB_RESUME_THRESHOLD: u32 = 10;

#[cfg(not(target_arch = "wasm32"))]
struct StreamJobState {
    source: StreamSource,
    pages: Vec<SpxgV2PageEntry>,
    page_centers: Vec<Vec3>,
    lod_buckets: Vec<(usize, Vec<usize>)>,
    current_sorted_cam: Vec3,
    current_bucket_sorted: bool,
    since_recheck: usize,
    cam_pos: Arc<[AtomicU32; 3]>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<WorkerDecodedPage>,
    in_flight_queued: Arc<AtomicU32>,
    parked_job: Arc<Mutex<Option<Box<StreamJobState>>>>,
    legacy_kd_split: bool,
    axis_scale: Vec3,
    boundary_ordered: bool,
    oct12_normals: bool,
    leaf_chunk_count: usize,
    leaf_splat_count: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl StreamJobState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        source: StreamSource,
        pages: Vec<SpxgV2PageEntry>,
        page_centers: Vec<Vec3>,
        coarse_pages: usize,
        cam_pos: Arc<[AtomicU32; 3]>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<WorkerDecodedPage>,
        in_flight_queued: Arc<AtomicU32>,
        parked_job: Arc<Mutex<Option<Box<StreamJobState>>>>,
        legacy_kd_split: bool,
        axis_scale: Vec3,
        boundary_ordered: bool,
        oct12_normals: bool,
        leaf_chunk_count: usize,
        leaf_splat_count: usize,
    ) -> Self {
        let max_pending_lod = pages[coarse_pages..]
            .iter()
            .map(SpxgV2PageEntry::lod_level)
            .max()
            .unwrap_or(0) as usize;
        let mut raw_buckets: Vec<Vec<usize>> = vec![Vec::new(); max_pending_lod + 1];
        for (p_idx, p) in pages.iter().enumerate().skip(coarse_pages) {
            raw_buckets[p.lod_level() as usize].push(p_idx);
        }
        // Stored in ascending LOD order so `pop()` visits highest LOD down to LOD 0.
        let lod_buckets: Vec<(usize, Vec<usize>)> = raw_buckets
            .into_iter()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .collect();
        let initial_cam = load_atomic_cam_pos(&cam_pos);
        Self {
            source,
            pages,
            page_centers,
            lod_buckets,
            current_sorted_cam: initial_cam,
            current_bucket_sorted: false,
            since_recheck: 0,
            cam_pos,
            cancel,
            tx,
            in_flight_queued,
            parked_job,
            legacy_kd_split,
            axis_scale,
            boundary_ordered,
            oct12_normals,
            leaf_chunk_count,
            leaf_splat_count,
        }
    }

    fn decode_one_page(
        &self,
        p: &SpxgV2PageEntry,
        file_opt: &mut Option<std::fs::File>,
        io_buf: &mut Vec<u8>,
    ) -> Option<Vec<SplatGpu>> {
        let decoded = match &self.source {
            StreamSource::File(path) => {
                if file_opt.is_none() {
                    *file_opt = std::fs::File::open(path).ok();
                }
                let f = file_opt.as_mut()?;
                io_buf.resize(p.compressed_len as usize, 0);
                if f.seek(SeekFrom::Start(p.file_offset())).is_err()
                    || f.read_exact(io_buf).is_err()
                {
                    return None;
                }
                decompress_spxg_v2_page(io_buf, p)
            }
            StreamSource::Bytes(bytes) => {
                let off = p.file_offset() as usize;
                let end = off + p.compressed_len as usize;
                if end > bytes.len() {
                    return None;
                }
                decompress_spxg_v2_page(&bytes[off..end], p)
            }
        };
        decoded.ok()
    }

    /// Decode up to `STREAM_JOB_BATCH_PAGES` pages. Returns:
    /// - `StreamStepResult::Done` if finished or cancelled
    /// - `StreamStepResult::Requeue` if more pages remain and room is available
    /// - `StreamStepResult::Park` if receiver queue is full (`>= STREAM_JOB_MAX_IN_FLIGHT`)
    fn step(&mut self, io_buf: &mut Vec<u8>) -> StreamStepResult {
        const CAM_RECHECK_BATCH: usize = 16;
        const CAM_RESORT_DIST_SQ: f32 = 0.25;

        if self.cancel.load(Ordering::Acquire) {
            return StreamStepResult::Done;
        }
        if self.in_flight_queued.load(Ordering::Acquire) >= STREAM_JOB_MAX_IN_FLIGHT {
            return StreamStepResult::Park;
        }

        let mut file_opt: Option<std::fs::File> = None;
        let mut decoded_this_step = 0usize;

        while decoded_this_step < STREAM_JOB_BATCH_PAGES {
            if self.cancel.load(Ordering::Acquire) {
                return StreamStepResult::Done;
            }
            if self.in_flight_queued.load(Ordering::Acquire) >= STREAM_JOB_MAX_IN_FLIGHT {
                return StreamStepResult::Park;
            }
            let Some((lod_level, _)) = self.lod_buckets.last() else {
                return StreamStepResult::Done;
            };
            let lod_level = *lod_level;

            // Legacy `.spxg2` compatibility: on LOD 0, decode & KD-repack leaf pages as a unit.
            if lod_level == 0 && self.legacy_kd_split {
                let (_, mut bucket) = self.lod_buckets.pop().unwrap();
                bucket.sort_unstable_by_key(|&p_idx| self.pages[p_idx].first_chunk);
                let mut all_leaf_splats = Vec::with_capacity(self.leaf_splat_count);
                let mut total_chunks_in_bucket = 0usize;
                let mut decoded_ok = true;
                for &page_index in &bucket {
                    if self.cancel.load(Ordering::Acquire) {
                        return StreamStepResult::Done;
                    }
                    let p = self.pages[page_index];
                    let Some(sp) = self.decode_one_page(&p, &mut file_opt, io_buf) else {
                        decoded_ok = false;
                        break;
                    };
                    total_chunks_in_bucket += p.chunk_count as usize;
                    all_leaf_splats.extend_from_slice(&sp);
                }
                if decoded_ok
                    && total_chunks_in_bucket == self.leaf_chunk_count
                    && all_leaf_splats.len() == self.leaf_splat_count
                {
                    let repacked = repack_legacy_leaf_splats_kd(
                        &all_leaf_splats,
                        self.axis_scale,
                        self.boundary_ordered,
                        self.oct12_normals,
                    );
                    if repacked.chunk_sizes.len() == self.leaf_chunk_count {
                        let mut chunk_cursor = 0usize;
                        let mut splat_cursor = 0usize;
                        let mut perm_opt = Some(repacked.leaf_perm);
                        for page_index in bucket {
                            if self.cancel.load(Ordering::Acquire) {
                                return StreamStepResult::Done;
                            }
                            let c_cnt = self.pages[page_index].chunk_count as usize;
                            let c_end = chunk_cursor + c_cnt;
                            let page_sizes = repacked.chunk_sizes[chunk_cursor..c_end].to_vec();
                            let page_bounds = repacked.chunk_bounds[chunk_cursor..c_end].to_vec();
                            let page_splat_cnt: usize = page_sizes.iter().map(|&s| s as usize).sum();
                            let page_splats =
                                repacked.splats[splat_cursor..splat_cursor + page_splat_cnt].to_vec();
                            chunk_cursor = c_end;
                            splat_cursor += page_splat_cnt;
                            self.in_flight_queued.fetch_add(1, Ordering::AcqRel);
                            if self
                                .tx
                                .send(WorkerDecodedPage {
                                    page_index,
                                    splats: page_splats,
                                    override_chunk_bounds: Some(page_bounds),
                                    override_chunk_sizes: Some(page_sizes),
                                    leaf_perm: perm_opt.take(),
                                })
                                .is_err()
                            {
                                self.in_flight_queued.fetch_sub(1, Ordering::AcqRel);
                                return StreamStepResult::Done;
                            }
                        }
                        self.current_bucket_sorted = false;
                        break;
                    }
                }
                // Fallback: restore bucket without legacy_kd_split
                self.legacy_kd_split = false;
                self.lod_buckets.push((0, bucket));
                self.current_bucket_sorted = false;
            }

            if !self.current_bucket_sorted {
                let cur_cam = load_atomic_cam_pos(&self.cam_pos);
                self.current_sorted_cam = cur_cam;
                let centers = &self.page_centers;
                if let Some((_, bucket)) = self.lod_buckets.last_mut() {
                    bucket.sort_unstable_by(|&a, &b| {
                        let da = centers[a].distance_squared(cur_cam);
                        let db = centers[b].distance_squared(cur_cam);
                        db.total_cmp(&da)
                    });
                }
                self.current_bucket_sorted = true;
                self.since_recheck = 0;
            }

            let next_page = self
                .lod_buckets
                .last_mut()
                .and_then(|(_, bucket)| bucket.pop());
            let Some(page_index) = next_page else {
                self.lod_buckets.pop();
                self.current_bucket_sorted = false;
                continue;
            };

            let p = self.pages[page_index];
            if let Some(splats) = self.decode_one_page(&p, &mut file_opt, io_buf) {
                self.in_flight_queued.fetch_add(1, Ordering::AcqRel);
                if self
                    .tx
                    .send(WorkerDecodedPage {
                        page_index,
                        splats,
                        override_chunk_bounds: None,
                        override_chunk_sizes: None,
                        leaf_perm: None,
                    })
                    .is_err()
                {
                    self.in_flight_queued.fetch_sub(1, Ordering::AcqRel);
                    return StreamStepResult::Done;
                }
            }
            decoded_this_step += 1;
            self.since_recheck += 1;
            if self.since_recheck >= CAM_RECHECK_BATCH {
                self.since_recheck = 0;
                let cur_cam = load_atomic_cam_pos(&self.cam_pos);
                if cur_cam.distance_squared(self.current_sorted_cam) > CAM_RESORT_DIST_SQ {
                    self.current_bucket_sorted = false;
                }
            }
            if self.lod_buckets.last().is_some_and(|(_, b)| b.is_empty()) {
                self.lod_buckets.pop();
                self.current_bucket_sorted = false;
            }
        }

        if self.lod_buckets.is_empty() {
            StreamStepResult::Done
        } else {
            StreamStepResult::Requeue
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum StreamStepResult {
    Done,
    Requeue,
    Park,
}

#[cfg(not(target_arch = "wasm32"))]
struct SpxgV2WorkerPool {
    queue: Arc<(Mutex<VecDeque<Box<StreamJobState>>>, Condvar)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SpxgV2WorkerPool {
    fn new() -> Self {
        let queue = Arc::new((Mutex::new(VecDeque::<Box<StreamJobState>>::new()), Condvar::new()));
        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(2, 4);
        for idx in 0..worker_count {
            let q = Arc::clone(&queue);
            let _ = std::thread::Builder::new()
                .name(format!("spxg-v2-pool-{idx}"))
                .spawn(move || {
                    let mut io_buf: Vec<u8> = Vec::with_capacity(256 * 1024);
                    loop {
                        let mut job = {
                            let (lock, cv) = &*q;
                            let mut guard = match lock.lock() {
                                Ok(g) => g,
                                Err(p) => p.into_inner(),
                            };
                            while guard.is_empty() {
                                guard = match cv.wait(guard) {
                                    Ok(g) => g,
                                    Err(p) => p.into_inner(),
                                };
                            }
                            guard.pop_front().unwrap()
                        };
                        match job.step(&mut io_buf) {
                            StreamStepResult::Done => {
                                drop(job);
                            }
                            StreamStepResult::Requeue => {
                                let (lock, cv) = &*q;
                                let mut guard = match lock.lock() {
                                    Ok(g) => g,
                                    Err(p) => p.into_inner(),
                                };
                                guard.push_back(job);
                                cv.notify_one();
                            }
                            StreamStepResult::Park => {
                                let parked = Arc::clone(&job.parked_job);
                                let in_flight = Arc::clone(&job.in_flight_queued);
                                let cancel = Arc::clone(&job.cancel);
                                if cancel.load(Ordering::Acquire) {
                                    drop(job);
                                    continue;
                                }
                                let mut maybe_requeue: Option<Box<StreamJobState>> = None;
                                if let Ok(mut pguard) = parked.lock() {
                                    *pguard = Some(job);
                                    // Race-free re-check: if main thread drained while we were parking, wake immediately.
                                    if in_flight.load(Ordering::Acquire) < STREAM_JOB_RESUME_THRESHOLD
                                        || cancel.load(Ordering::Acquire)
                                    {
                                        maybe_requeue = pguard.take();
                                    }
                                }
                                if let Some(job_back) = maybe_requeue {
                                    if !job_back.cancel.load(Ordering::Acquire) {
                                        let (lock, cv) = &*q;
                                        let mut guard = match lock.lock() {
                                            Ok(g) => g,
                                            Err(p) => p.into_inner(),
                                        };
                                        guard.push_back(job_back);
                                        cv.notify_one();
                                    }
                                }
                            }
                        }
                    }
                });
        }
        Self { queue }
    }

    fn enqueue(&self, job: Box<StreamJobState>) {
        let (lock, cv) = &*self.queue;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.push_back(job);
        cv.notify_one();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn global_stream_worker_pool() -> &'static SpxgV2WorkerPool {
    static POOL: OnceLock<SpxgV2WorkerPool> = OnceLock::new();
    POOL.get_or_init(SpxgV2WorkerPool::new)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn load_atomic_cam_pos(cam_pos: &[AtomicU32; 3]) -> Vec3 {
    let x = f32::from_bits(cam_pos[0].load(Ordering::Relaxed));
    let y = f32::from_bits(cam_pos[1].load(Ordering::Relaxed));
    let z = f32::from_bits(cam_pos[2].load(Ordering::Relaxed));
    let v = Vec3::new(x, y, z);
    if v.is_finite() { v } else { Vec3::ZERO }
}

// Implement helper trait for page plan slicing inside `encode_spxg_v2_from_tree`.
#[derive(Copy, Clone)]
struct PageRange {
    splat_start: usize,
    splat_count: usize,
}

impl PagePlanSlice for PageRange {
    #[inline]
    fn splat_range(&self) -> (usize, usize) {
        (self.splat_start, self.splat_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_splat::types::{AnimMode, FootprintShape};

    fn make_world(n: usize) -> WorldBuffer {
        let mut splats = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i % 32) as f32 * 0.4;
            let y = ((i / 32) % 16) as f32 * 0.4;
            let z = (i / 512) as f32 * 0.4;
            splats.push(SplatGpu::new(
                Vec3::new(x, y, z),
                0.94,
                [0.02, 0.0, 0.0, 0.02, 0.0, 0.02],
                [((i * 3) % 255) as u8, ((i * 7) % 255) as u8, 200],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
        }
        let mut wb = WorldBuffer::from_splats("test_spxg_v2", splats);
        wb.materials = vec![MaterialGpu::default(); 4];
        wb
    }

    #[test]
    fn spxg_v2_roundtrip_and_progressive_coarse_first_streaming() {
        let wb = make_world(12_288); // 48 leaf chunks -> 3-level hierarchy
        let (bytes, stats) = encode_spxg_v2_from_world(&wb, ChunkLodConfig::default()).unwrap();
        assert!(is_spxg_v2_bytes(&bytes));
        assert_eq!(stats.leaf_splat_count, 12_288);
        assert!(stats.max_lod >= 1);
        assert!(
            stats.coarse_splat_count <= 1024,
            "coarse root should be <=1024 splats, got {}",
            stats.coarse_splat_count
        );

        // 1. Full leaf decode (backward-compatible loader path)
        let decoded = decode_spxg_v2_full_leaf_world("rt", &bytes).unwrap();
        assert_eq!(decoded.splats.len(), 12_288);
        assert_eq!(decoded.materials.len(), 4);

        // 2. Coarse-first progressive streaming path
        let mut streamer = SpxgV2Streamer::open_bytes(Arc::from(bytes.into_boxed_slice()), Vec3::ZERO).unwrap();
        assert_eq!(streamer.coarse_splats.len() as u32, stats.coarse_splat_count);
        assert!(!streamer.is_complete(), "fine pages must stream asynchronously after coarse root");

        let mut total_subdivided = 0usize;
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while !streamer.is_complete() && Instant::now() < deadline {
            let batches = streamer.poll_ready_pages(8);
            for b in batches {
                total_subdivided += b.newly_subdivided_parents.len();
            }
            if !streamer.is_complete() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let prog = streamer.progress();
        assert!(prog.is_complete, "streaming must complete cleanly: {prog:?}");
        assert_eq!(prog.resident_chunks, stats.total_chunks);
        assert_eq!(prog.resident_splats, stats.total_splats_all_lods);
        // Every non-leaf parent chunk must have been atomically subdivided exactly once!
        let non_leaf_chunks = (stats.total_chunks - streamer.meta.header.leaf_chunk_count) as usize;
        assert_eq!(
            total_subdivided, non_leaf_chunks,
            "every parent chunk must subdivide exactly once when all its children arrive"
        );
    }

    #[test]
    fn spxg_v1_and_v2_pbr_sideband_and_oct12_roundtrip() {
        use engine_splat::types::{
            AnimMode, FootprintShape, MaterialGpu, SplatPbrData, SPLAT_PBR_FLAG_VALID,
            pack_normal_oct12_anim, unpack_normal_oct12_anim,
        };

        let n = 64usize;
        let mut splats = Vec::with_capacity(n);
        let mut pbr_packed = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / (n as f32);
            let dir = Vec3::new(
                (t * 6.28318).cos(),
                0.4 + 0.5 * (t * 3.14159).sin(),
                (t * 6.28318).sin(),
            )
            .normalize();
            let mut sp = SplatGpu::new(
                Vec3::new(t * 4.0 - 2.0, (t * 3.0).sin() * 0.5, (i % 8) as f32 * 0.25),
                1.0,
                [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
                [180, 140, 100],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                dir,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            );
            sp.anim_extra[0] = pack_normal_oct12_anim(dir, AnimMode::Static);
            splats.push(sp);
            let rough = ((i * 3) % 255) as f32 / 255.0;
            let metal = ((i * 7) % 255) as f32 / 255.0;
            let ao = (128 + (i % 127)) as f32 / 255.0;
            pbr_packed.push(SplatPbrData::pack(rough, metal, ao, 1.0));
        }
        let mut wb = WorldBuffer::from_splats("pbr_oct12_rt", splats);
        wb.materials.push(MaterialGpu::default());
        wb.oct12_normals = true;
        wb.pbr = SplatPbrData {
            packed_u32: pbr_packed,
        };

        // 1. SPXG v1 roundtrip
        let v1_bytes = crate::loader::encode_spxg_bundle(&wb, false).expect("encode v1");
        let v1_dec = crate::loader::parse_ink_raw_bytes("v1_rt", &v1_bytes).expect("decode v1");
        assert!(v1_dec.oct12_normals, "v1 must preserve oct12_normals flag");
        assert_eq!(v1_dec.pbr.packed_u32.len(), n, "v1 must preserve PBR sideband length");
        assert_eq!(v1_dec.pbr.packed_u32[17], wb.pbr.packed_u32[17]);
        let (dec_n, _) = unpack_normal_oct12_anim(v1_dec.splats[17].anim_extra[0]);
        let (orig_n, _) = unpack_normal_oct12_anim(wb.splats[17].anim_extra[0]);
        assert!(dec_n.dot(orig_n) > 0.9999);

        // 2. SPXG v2 roundtrip
        let (v2_bytes, _stats) = encode_spxg_v2_from_world(
            &wb,
            ChunkLodConfig {
                oct12_normals: true,
                ..Default::default()
            },
        )
        .expect("encode v2");
        let v2_dec = decode_spxg_v2_full_leaf_world("pbr_oct12_rt", &v2_bytes).expect("decode v2");
        assert!(v2_dec.oct12_normals, "v2 must preserve oct12_normals flag");
        assert_eq!(v2_dec.splats.len(), n);
        assert_eq!(v2_dec.pbr.packed_u32.len(), n, "v2 must preserve leaf PBR sideband");
        assert!(
            v2_dec
                .pbr
                .packed_u32
                .iter()
                .all(|&p| ((p >> 24) & SPLAT_PBR_FLAG_VALID as u32) != 0),
            "all decoded v2 PBR entries must retain VALID flag"
        );
    }

    #[test]
    fn spxg_v2_gstex_bake_and_streaming_roundtrip() {
        use crate::codecs::AssetImportOptions;
        use crate::codecs::mesh_to_splats::{
            MeshPrimitive, TextureBinding, TextureImage, bake_mesh_primitives_to_splats,
        };
        use glam::Vec2;
        use std::sync::Arc;

        // Build a 16x16 high-contrast checkerboard Albedo + Normal + ORM texture
        let dim = 16u32;
        let mut alb = Vec::with_capacity((dim * dim * 4) as usize);
        let mut nrm = Vec::with_capacity((dim * dim * 4) as usize);
        let mut mr = Vec::with_capacity((dim * dim * 4) as usize);
        for y in 0..dim {
            for x in 0..dim {
                let odd = ((x / 4) ^ (y / 4)) & 1 == 1;
                if odd {
                    alb.extend_from_slice(&[235, 60, 45, 255]);
                    nrm.extend_from_slice(&[180, 128, 220, 255]);
                    mr.extend_from_slice(&[255, 60, 20, 255]); // rough=0.235, metal=0.08
                } else {
                    alb.extend_from_slice(&[40, 140, 230, 255]);
                    nrm.extend_from_slice(&[80, 128, 220, 255]);
                    mr.extend_from_slice(&[255, 220, 200, 255]); // rough=0.86, metal=0.78
                }
            }
        }
        let mut prim = MeshPrimitive::default();
        prim.positions = vec![
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 1.0),
        ];
        prim.normals = vec![Vec3::Y; 4];
        prim.uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        prim.indices = vec![0, 1, 2, 0, 2, 3];
        prim.base_color = [1.0, 1.0, 1.0, 1.0];
        prim.roughness_factor = 1.0;
        prim.metallic_factor = 1.0;
        prim.normal_scale = 1.0;
        prim.texture = Some(TextureBinding::from_arc(Arc::new(TextureImage {
            width: dim,
            height: dim,
            rgba: alb,
        })));
        prim.normal_texture = Some(TextureBinding::from_arc(Arc::new(TextureImage {
            width: dim,
            height: dim,
            rgba: nrm,
        })));
        prim.metallic_roughness_texture = Some(TextureBinding::from_arc(Arc::new(TextureImage {
            width: dim,
            height: dim,
            rgba: mr,
        })));

        let mut opts = AssetImportOptions::default();
        opts.max_splats = 512;
        opts.stylize_pixel = false;
        opts.oct12_normals = true;
        opts.bake_gstex = true;
        opts.gstex_atlas_dim = 64;

        let wb = bake_mesh_primitives_to_splats("gstex_rt", &[prim], &opts).expect("bake gstex");
        assert!(!wb.splats.is_empty());
        assert_eq!(wb.gstex.atlas_dim, 64);
        assert_eq!(wb.gstex.layers.len(), 1);
        assert_eq!(wb.gstex.uvs.len(), wb.splats.len());
        assert!(
            wb.gstex.uvs.iter().any(|u| {
                let d1 = u.uv_du[2].abs() + u.uv_du[3].abs();
                let d2 = u.dv_meta[0].abs() + u.dv_meta[1].abs();
                d1 > 0.1 && d2 > 0.1
            }),
            "baked GStex UVs must contain non-zero tangent-plane UV derivatives"
        );

        let (v2_bytes, _stats) = encode_spxg_v2_from_world(
            &wb,
            ChunkLodConfig {
                oct12_normals: true,
                ..Default::default()
            },
        )
        .expect("encode v2 with gstex");
        let meta = parse_spxg_v2_metadata_from_bytes(&v2_bytes).expect("metadata");
        assert!(
            (meta.header.flags & SPXG_V2_FLAG_HAS_GSTEX) != 0,
            "SPXG v2 header must set SPXG_V2_FLAG_HAS_GSTEX"
        );

        let dec = decode_spxg_v2_full_leaf_world("gstex_rt", &v2_bytes).expect("decode leaf");
        assert_eq!(dec.gstex.atlas_dim, 64);
        assert_eq!(dec.gstex.layers.len(), 1);
        assert_eq!(dec.gstex.uvs.len(), dec.splats.len());

        let streamer = SpxgV2Streamer::open_bytes(Arc::from(v2_bytes), Vec3::ZERO).expect("streamer");
        assert_eq!(streamer.gstex.atlas_dim, 64);
        assert_eq!(streamer.gstex.layers.len(), 1);
        assert_eq!(
            streamer.gstex.uvs.len(),
            streamer.meta.header.total_splats as usize,
            "streaming GStex UVs must cover full coarse+leaf tree"
        );
    }

    #[test]
    fn legacy_spxg_v2_without_kd_flag_repacks_leaves_and_keeps_pbr_aligned() {
        use engine_splat::types::{AnimMode, FootprintShape};
        // 4,096 splats on an elongated 240m x 30m sheet with unique per-splat PBR roughness encoding X/Z.
        let mut splats = Vec::with_capacity(4096);
        let mut pbr_words = Vec::with_capacity(4096);
        for iz in 0..128u32 {
            for ix in 0..32u32 {
                let x = (ix as f32 / 31.0) * 30.0;
                let z = (iz as f32 / 127.0) * 240.0;
                let rough = (z / 240.0).clamp(0.05, 0.95);
                let metal = (x / 30.0).clamp(0.0, 1.0);
                let s2 = 0.2f32 * 0.2f32;
                splats.push(SplatGpu::new(
                    Vec3::new(x, 0.0, z),
                    0.95,
                    [s2, 0.0, 0.0, s2, 0.0, s2],
                    [120, 180, 220],
                    0,
                    1,
                    FootprintShape::HardDisc,
                    0,
                    Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                pbr_words.push(SplatPbrData::pack(rough, metal, 1.0, 1.0));
            }
        }
        let mut wb = WorldBuffer::from_splats("legacy_sheet", splats);
        wb.pbr = SplatPbrData { packed_u32: pbr_words };
        let (mut v2_bytes, _stats) =
            encode_spxg_v2_from_world(&wb, ChunkLodConfig::default()).expect("encode");

        // Strip `SPXG_V2_FLAG_KD_SPLIT` from header bytes [8..12] to simulate a pre-Phase-1 legacy `.spxg2`!
        let old_flags = u32::from_le_bytes(v2_bytes[8..12].try_into().unwrap());
        assert_ne!(old_flags & SPXG_V2_FLAG_KD_SPLIT, 0);
        let legacy_flags = old_flags & !SPXG_V2_FLAG_KD_SPLIT;
        v2_bytes[8..12].copy_from_slice(&legacy_flags.to_le_bytes());

        // 1. Full leaf decode repacks legacy leaves and keeps PBR 1-to-1 aligned with splat positions!
        let dec = decode_spxg_v2_full_leaf_world("legacy_dec", &v2_bytes).expect("decode legacy");
        assert_eq!(dec.splats.len(), 4096);
        assert_eq!(dec.pbr.packed_u32.len(), 4096);
        for (sp, &pw) in dec.splats.iter().zip(dec.pbr.packed_u32.iter()) {
            let (r, m, _, valid, _) = SplatPbrData::unpack(pw);
            assert!(valid);
            let exp_r = (sp.pos_density[2] / 240.0).clamp(0.05, 0.95);
            let exp_m = (sp.pos_density[0] / 30.0).clamp(0.0, 1.0);
            assert!((r - exp_r).abs() < 0.02, "PBR rough misaligned: {r} vs {exp_r}");
            assert!((m - exp_m).abs() < 0.02, "PBR metal misaligned: {m} vs {exp_m}");
        }

        // 2. Progressive streaming repacks legacy LOD 0 on worker thread, retires all coarse parents,
        //    and keeps `pbr_sideband` 1-to-1 aligned with streamed LOD 0 splats!
        let mut streamer =
            SpxgV2Streamer::open_bytes_with_axis_scale(Arc::from(v2_bytes), Vec3::ZERO, Vec3::ONE)
                .expect("legacy streamer");
        let mut leaf_splats_streamed = 0usize;
        let mut retired_parents = 0usize;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !streamer.is_complete() {
            assert!(std::time::Instant::now() < deadline, "legacy streamer timed out");
            for batch in streamer.poll_ready_pages(8) {
                retired_parents += batch.newly_subdivided_parents.len();
                if batch.lod_level == 0 {
                    let first_c = batch.first_chunk as usize;
                    let c_cnt = batch.chunk_count as usize;
                    let mut sp_off = 0usize;
                    for ci in first_c..(first_c + c_cnt) {
                        let ce = &streamer.meta.chunks[ci];
                        let cnt = ce.splat_count() as usize;
                        let pbr_off = streamer.chunk_splat_offsets[ci] as usize;
                        for k in 0..cnt {
                            let sp = &batch.splats[sp_off + k];
                            let (r, m, _, valid, _) =
                                SplatPbrData::unpack(streamer.pbr_sideband[pbr_off + k]);
                            assert!(valid);
                            let exp_r = (sp.pos_density[2] / 240.0).clamp(0.05, 0.95);
                            let exp_m = (sp.pos_density[0] / 30.0).clamp(0.0, 1.0);
                            assert!((r - exp_r).abs() < 0.02);
                            assert!((m - exp_m).abs() < 0.02);
                        }
                        sp_off += cnt;
                    }
                    leaf_splats_streamed += batch.splats.len();
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(leaf_splats_streamed, 4096);
        // All non-leaf coarse chunks (leaf_chunk_start) must have been retired cleanly!
        assert_eq!(
            retired_parents,
            streamer.meta.header.leaf_chunk_start as usize,
            "every coarse parent must retire atomically on legacy KD-split streaming completion"
        );
    }

    #[test]
    fn legacy_spxg_v2_with_gstex_and_pbr_keeps_uvs_aligned_across_single_and_multi_lod() {
        use engine_splat::types::{AnimMode, FootprintShape, GstexMaterialLayer, SplatGstexUvGpu};

        let run_case = |count_x: u32, count_z: u32, expect_multi_lod: bool| {
            let n = (count_x * count_z) as usize;
            let mut splats = Vec::with_capacity(n);
            let mut pbr_words = Vec::with_capacity(n);
            let mut uvs = Vec::with_capacity(n);
            for iz in 0..count_z {
                for ix in 0..count_x {
                    let u = ix as f32 / (count_x - 1).max(1) as f32;
                    let v = iz as f32 / (count_z - 1).max(1) as f32;
                    let x = u * 20.0;
                    let z = v * 160.0;
                    let s2 = 0.2f32 * 0.2f32;
                    splats.push(SplatGpu::new(
                        Vec3::new(x, 0.0, z),
                        0.95,
                        [s2, 0.0, 0.0, s2, 0.0, s2],
                        [140, 160, 200],
                        0,
                        1,
                        FootprintShape::HardDisc,
                        0,
                        Vec3::Y,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                    let rough = (0.08 + 0.84 * v).clamp(0.05, 0.95);
                    let metal = u.clamp(0.0, 1.0);
                    pbr_words.push(SplatPbrData::pack(rough, metal, 1.0, 1.0));
                    uvs.push(SplatGstexUvGpu {
                        uv_du: [u, v, 0.25 + u * 0.5, 0.1 + v * 0.3],
                        dv_meta: [0.15 + v * 0.4, 0.35 + u * 0.2, 0.0, f32::from_bits(0u32)],
                    });
                }
            }
            let dim = 8u32;
            let layer = GstexMaterialLayer {
                albedo_srgba: vec![200u8; (dim * dim * 4) as usize],
                normal_rgba: vec![128u8; (dim * dim * 4) as usize],
                orm_rgba: vec![255u8; (dim * dim * 4) as usize],
                normal_scale: 1.0,
                flags: 1,
            };
            let mut wb = WorldBuffer::from_splats("legacy_gstex_pbr", splats);
            wb.pbr = SplatPbrData { packed_u32: pbr_words };
            wb.gstex = SplatGstexData {
                atlas_dim: dim,
                layers: vec![layer],
                uvs,
            };
            let (mut v2_bytes, stats) =
                encode_spxg_v2_from_world(&wb, ChunkLodConfig::default()).expect("encode");
            if expect_multi_lod {
                assert!(stats.max_lod >= 1, "expected multi-LOD asset");
            } else {
                assert_eq!(stats.max_lod, 0, "expected single-LOD (max_lod==0) asset");
            }
            // Strip SPXG_V2_FLAG_KD_SPLIT to force legacy KD-split path
            let old_flags = u32::from_le_bytes(v2_bytes[8..12].try_into().unwrap());
            let legacy_flags = old_flags & !SPXG_V2_FLAG_KD_SPLIT;
            v2_bytes[8..12].copy_from_slice(&legacy_flags.to_le_bytes());

            let check_pair = |sp: &SplatGpu, pw: u32, uv: &SplatGstexUvGpu| {
                let u = sp.pos_density[0] / 20.0;
                let v = sp.pos_density[2] / 160.0;
                let (r, m, _, valid, _) = SplatPbrData::unpack(pw);
                assert!(valid);
                assert!((r - (0.08 + 0.84 * v)).abs() < 0.02);
                assert!((m - u).abs() < 0.02);
                assert!((uv.uv_du[0] - u).abs() < 1e-4, "GStex u misaligned");
                assert!((uv.uv_du[1] - v).abs() < 1e-4, "GStex v misaligned");
                assert!((uv.uv_du[2] - (0.25 + u * 0.5)).abs() < 1e-4, "GStex du_x misaligned");
                assert!((uv.dv_meta[0] - (0.15 + v * 0.4)).abs() < 1e-4, "GStex dv_x misaligned");
            };

            // Full leaf decode check
            let dec = decode_spxg_v2_full_leaf_world("legacy_gx_dec", &v2_bytes).expect("decode");
            assert_eq!(dec.splats.len(), n);
            assert_eq!(dec.pbr.packed_u32.len(), n);
            assert_eq!(dec.gstex.uvs.len(), n);
            for i in 0..n {
                check_pair(&dec.splats[i], dec.pbr.packed_u32[i], &dec.gstex.uvs[i]);
            }

            // Streaming check (covers finish_init max_lod==0 AND worker max_lod>=1!)
            let mut streamer = SpxgV2Streamer::open_bytes_with_axis_scale(
                Arc::from(v2_bytes),
                Vec3::ZERO,
                Vec3::ONE,
            )
            .expect("streamer");
            if !expect_multi_lod {
                assert!(streamer.is_complete());
                assert_eq!(streamer.coarse_splats.len(), n);
                for i in 0..n {
                    check_pair(
                        &streamer.coarse_splats[i],
                        streamer.pbr_sideband[i],
                        &streamer.gstex.uvs[i],
                    );
                }
            } else {
                let mut seen = 0usize;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while !streamer.is_complete() {
                    assert!(std::time::Instant::now() < deadline, "streamer timeout");
                    for batch in streamer.poll_ready_pages(8) {
                        if batch.lod_level == 0 {
                            let first_c = batch.first_chunk as usize;
                            let c_cnt = batch.chunk_count as usize;
                            let mut sp_off = 0usize;
                            for ci in first_c..(first_c + c_cnt) {
                                let cnt = streamer.meta.chunks[ci].splat_count() as usize;
                                let off = streamer.chunk_splat_offsets[ci] as usize;
                                for k in 0..cnt {
                                    check_pair(
                                        &batch.splats[sp_off + k],
                                        streamer.pbr_sideband[off + k],
                                        &streamer.gstex.uvs[off + k],
                                    );
                                }
                                sp_off += cnt;
                            }
                            seen += batch.splats.len();
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                assert_eq!(seen, n);
            }
        };

        // 1. max_lod == 0 (512 splats = 2 leaf chunks -> synchronous finish_init KD-split)
        run_case(16, 32, false);
        // 2. max_lod >= 1 (4,096 splats = 16 leaf chunks -> worker background KD-split)
        run_case(32, 128, true);
    }

    #[test]
    fn small_asset_direct_and_deferred_leaf_modes_eliminate_parent_bloat() {
        use engine_splat::types::{AnimMode, FootprintShape};
        // 1,536 splats (6 leaf chunks -> multi-LOD file with LOD1+LOD2 parents on disk)
        let n = 1536usize;
        let mut splats = Vec::with_capacity(n);
        let mut pbr_words = Vec::with_capacity(n);
        for i in 0..n {
            let x = ((i % 24) as f32) * 0.25;
            let z = ((i / 24) as f32) * 0.25;
            let rough = (0.1 + 0.8 * (z / 16.0)).clamp(0.05, 0.95);
            splats.push(SplatGpu::new(
                Vec3::new(x, 0.0, z),
                0.95,
                [0.03, 0.0, 0.0, 0.03, 0.0, 0.03],
                [180, 120, 90],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            pbr_words.push(SplatPbrData::pack(rough, 0.5, 1.0, 1.0));
        }
        let mut wb = WorldBuffer::from_splats("small_prop", splats);
        wb.pbr = SplatPbrData { packed_u32: pbr_words };
        let (v2_bytes, write_stats) =
            encode_spxg_v2_from_world(&wb, ChunkLodConfig::default()).expect("encode small");
        assert!(write_stats.max_lod >= 1, "encoded 1536-splat asset should have multi-LOD hierarchy");
        assert!(write_stats.total_splats_all_lods > n as u32);
        let shared: Arc<[u8]> = Arc::from(v2_bytes);

        // 1. DirectLeafSmall: Frame-0 immediate LOD 0 leaves, ZERO parent splat bloat!
        let direct = SpxgV2Streamer::open_bytes_with_mode(
            Arc::clone(&shared),
            Vec3::ZERO,
            Vec3::ONE,
            SpxgV2OpenMode::DirectLeafSmall,
        )
        .expect("direct leaf");
        assert!(direct.direct_leaf_immediate);
        assert!(!direct.deferred_small_leaf);
        assert!(direct.is_complete(), "DirectLeafSmall must complete immediately on Frame 0");
        assert_eq!(direct.meta.header.max_lod, 0);
        assert_eq!(direct.meta.header.total_splats, n as u32);
        assert_eq!(direct.coarse_splats.len(), n);
        assert_eq!(direct.pbr_sideband.len(), n);
        for (sp, &pw) in direct.coarse_splats.iter().zip(direct.pbr_sideband.iter()) {
            let (r, _, _, valid, _) = SplatPbrData::unpack(pw);
            assert!(valid);
            let exp_r = (0.1 + 0.8 * (sp.pos_density[2] / 16.0)).clamp(0.05, 0.95);
            assert!((r - exp_r).abs() < 0.02);
        }

        // 2. DeferredSmallLeaf: 0 coarse splats on Frame 0, streams ONLY LOD 0 leaves with 0 parents!
        let mut deferred = SpxgV2Streamer::open_bytes_with_mode(
            shared,
            Vec3::ZERO,
            Vec3::ONE,
            SpxgV2OpenMode::DeferredSmallLeaf,
        )
        .expect("deferred leaf");
        assert!(deferred.deferred_small_leaf);
        assert!(!deferred.is_complete());
        assert_eq!(deferred.coarse_splats.len(), 0, "DeferredSmallLeaf must upload 0 coarse splats on Frame 0");
        assert_eq!(deferred.meta.header.total_splats, n as u32);
        let mut streamed_splats = 0usize;
        let mut subdivided = 0usize;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !deferred.is_complete() {
            assert!(std::time::Instant::now() < deadline, "deferred small streamer timed out");
            for batch in deferred.poll_ready_pages(4) {
                assert_eq!(batch.lod_level, 0);
                subdivided += batch.newly_subdivided_parents.len();
                streamed_splats += batch.splats.len();
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(streamed_splats, n);
        assert_eq!(subdivided, 0, "DeferredSmallLeaf must produce zero dead SUBDIVIDED parents");
    }
}
