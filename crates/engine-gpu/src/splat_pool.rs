use bytemuck::{Pod, Zeroable};
pub use engine_splat::types::{
    GpuInstance, GstexInstanceMetaGpu, GstexMaterialLayer, INSTANCE_FLAG_ACTIVE,
    INSTANCE_FLAG_HAS_GSTEX, INSTANCE_FLAG_HAS_PBR_SIDEBAND, INSTANCE_FLAG_MAT_OVERRIDE,
    INSTANCE_FLAG_NO_GI, INSTANCE_FLAG_NO_SHADOW, INSTANCE_FLAG_OCT12_NORMALS,
    INSTANCE_FLAG_PER_SPLAT_MAT, INSTANCE_FLAG_TINT_OVERRIDE, INSTANCE_FLAG_VOLUMETRIC_MEDIA,
    INSTANCE_FLAG_WORLD_SPACE_LIVE, MaterialGpu, PbrInstanceMetaGpu, SPLAT_KIND_VOLUMETRIC_MEDIA,
    SplatCompact32B, SplatGstexUvGpu,
};
use engine_splat::types::{ProjectedSplat, ShInstanceMetaGpu, SplatGpu, SplatSliceHandle};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

pub const POOL_BLOCK_ALIGN: u32 = 256;
pub const CLUSTER_SIZE: u32 = 256;
pub const CLUSTER_FLAG_DYNAMIC: u32 = 1 << 0;
pub const CLUSTER_FLAG_HAS_VOL: u32 = 1 << 1;
pub const CLUSTER_FLAG_OPAQUE_ONLY: u32 = 1 << 2;
/// M5: Parent LOD chunk whose children are now resident — skipped by `cluster_cull` & `shadow_cluster_cull`.
pub const CLUSTER_FLAG_SUBDIVIDED: u32 = 1 << 3;
/// M5: Splats inside this 256-splat cluster are sorted by descending boundary/silhouette importance
/// (`rank = lid` instead of `reverseBits(lid) >> 24` during continuous prefix LOD).
pub const CLUSTER_FLAG_BOUNDARY_ORDERED: u32 = 1 << 4;
/// GPU Instancing: `lod_budget` in `clusters_buf` packs canonical `blas_cluster_id` (`f32::from_bits(blas_cid)`)
/// so ShadowBvh / RT / GI shaders share a single sub-cluster micro-tree across identical instances.
pub const CLUSTER_FLAG_SHARED_BLAS: u32 = 1 << 5;
/// Phase 1 GPU Cluster-Tree Cut: cluster participates in a monotonic multi-LOD `ChunkLodTree` hierarchy.
/// Parent clusters keep `CLUSTER_FLAG_SUBDIVIDED` set once children are resident (so ShadowBvh/GI still
/// use finest leaves), while `cluster_cull` evaluates `(parent_error, self_error)` lock-free per viewport.
pub const CLUSTER_FLAG_TREE_LOD: u32 = 1 << 6;
/// Two-level GPU culling: instance is dynamic / live-deforming (bypass instance frustum/sub-pixel cull).
pub const INST_CULL_FLAG_DYNAMIC: u32 = 1 << 0;
/// Two-level GPU culling: cluster IDs come from `source_chunk_base_cids[chunk_list_offset + j] + inst_local_rank`.
pub const INST_CULL_FLAG_CID_LIST: u32 = 1 << 1;
/// Two-level GPU culling: instance contains Track B `VolumetricMedia` (bypass sub-pixel cull).
pub const INST_CULL_FLAG_HAS_VOL: u32 = 1 << 2;
/// Phase 2 Entity LOD: test projected screen-height ratio against `[lod_min_thresh, lod_max_thresh]`.
pub const INST_CULL_FLAG_LOD_RANGE: u32 = 1 << 3;
/// Phase 2/3 Distance LOD / HLOD: test world distance against `[lod_min_thresh, lod_max_thresh]`.
pub const INST_CULL_FLAG_DISTANCE_RANGE: u32 = 1 << 4;
/// Phase 3 HLOD: this instance is an HLOD proxy (disabled when `hlod_enabled == false`).
pub const INST_CULL_FLAG_HLOD_PROXY: u32 = 1 << 5;
/// Phase 3 HLOD: this instance is a source entity covered by an HLOD proxy (ignores upper distance cap when `hlod_enabled == false`).
pub const INST_CULL_FLAG_HLOD_SOURCE: u32 = 1 << 6;
/// Maximum visible projection workspace slots (`4,194,304` = 16,384 visible clusters) for instanced scenes
/// so 1,000–10,000 logical instances stay safely within WebGPU buffer limits without exceeding VRAM budgets.
pub const MAX_INSTANCED_PROJECTED_SLOTS: u32 = 4_194_304;
/// Scenes with `>= 65,536` splats (>= 4 MiB) defer allocating `live_splats_buf` until Play/MPM/Skinning
/// actually mutates live splats, saving 271 MB VRAM on Bistro (4.23M) and 251 MB on Sponza (3.92M)!
pub const LAZY_LIVE_SPLAT_THRESHOLD: u32 = 65_536;
pub const INITIAL_INSTANCE_CAPACITY: u32 = 256;
pub const INITIAL_MATERIAL_CAPACITY: u32 = 256;
pub const MAX_CPU_SPLAT_PATCH_PER_FRAME: usize = 16_384;

/// Default `lod_error_packed` for leaf or non-hierarchical clusters: `self_error = 0.0`, `parent_error = 65504.0` (f16 max sentinel).
pub const LOD_ERROR_PACKED_LEAF_ROOT: u32 = 0x7BFF_0000;
/// Finite IEEE-754 f16 maximum (`65504.0`) used as WebGPU-safe "infinite root error" sentinel (never emits f16 Inf/NaN).
const F16_MAX_FINITE_BITS: u16 = 0x7BFF;

/// Convert a non-negative finite `f32` into IEEE-754 binary16 bits (`0x0000..=0x7BFF`), never producing Inf/NaN.
#[inline]
pub fn f32_to_f16_nonneg(v: f32) -> u16 {
    if !v.is_finite() || v >= 65000.0 {
        return F16_MAX_FINITE_BITS;
    }
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp < -24 {
        return 0;
    }
    if exp < -14 {
        // Subnormal f16
        let shift = (-14 - exp) as u32;
        let m = (0x0080_0000u32 | mant) >> (shift + 13);
        return (m as u16).max(1);
    }
    if exp > 15 {
        return F16_MAX_FINITE_BITS;
    }
    let h_exp = ((exp + 15) as u32) << 10;
    let h_mant = (mant + 0x0000_1000) >> 13;
    let packed = h_exp + h_mant;
    (packed.min(F16_MAX_FINITE_BITS as u32)) as u16
}

/// 64-byte (4 × `vec4`) GPU-Driven spatial cluster descriptor covering up to 256 contiguous splats of a single instance.
/// 16-byte cacheline aligned; 4.23M splats = 16,543 clusters = 1.01 MiB (resident in GPU L2 cache).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SplatClusterGpu {
    /// Local-space conservative AABB minimum (inflated by 3-sigma splat ellipsoid radius).
    pub aabb_min: [f32; 3],
    /// Maximum local-space 1-sigma ellipsoid radius across splats in this cluster.
    pub max_scale: f32,
    /// Local-space conservative AABB maximum (inflated by 3-sigma splat ellipsoid radius).
    pub aabb_max: [f32; 3],
    /// Single owning `GpuInstance` index (eliminates per-splat `splat_instance_ids` reads in clustered shaders).
    pub instance_idx: u32,
    /// First splat index in `active_splats` (`[first_splat .. first_splat + count)`).
    pub first_splat: u32,
    /// Bit-packed metadata:
    /// - `[0..9]`:   `count` (`1..=256`)
    /// - `[9..17]`:  `max_opacity_u8` (`0..=255`)
    /// - `[17..26]`: `flags` (9 bits: `DYNAMIC | HAS_VOL | OPAQUE_ONLY | SUBDIVIDED | BOUNDARY_ORDERED | SHARED_BLAS | TREE_LOD`)
    /// - `[26..29]`: `lod_level` (`0..=7`)
    /// - `[29..32]`: `hlod_tier` (`0 = source, 1 = HLOD0, 2 = HLOD1, 3 = HLOD2+`)
    pub count_opacity_flags: u32,
    /// Packed `f16x2`: low16 = `self_error`, high16 = `parent_error` (`0x7BFF` = infinite root sentinel).
    pub lod_error_packed: u32,
    /// In `clusters_buf`: canonical `blas_id` bits when `CLUSTER_FLAG_SHARED_BLAS` is set (else `count as f32`).
    /// In `vis_clusters_buf`: stamped per-frame continuous deterministic LOD budget `K_float` (default `256.0`).
    pub lod_budget: f32,
    /// Parent chunk conservative local-space bounding sphere `[cx, cy, cz, radius]` for crack-free GPU Tree Cut
    /// (equals own bounding sphere for coarsest roots and non-tree clusters).
    pub parent_sphere: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SplatClusterGpu>() == 64);

impl SplatClusterGpu {
    #[inline]
    pub fn pack_meta(count: u32, max_opacity_u8: u32, flags: u32) -> u32 {
        Self::pack_meta_ex(count, max_opacity_u8, flags, 0, 0)
    }

    #[inline]
    pub fn pack_meta_ex(
        count: u32,
        max_opacity_u8: u32,
        flags: u32,
        lod_level: u8,
        hlod_tier: u8,
    ) -> u32 {
        (count & 0x1FF)
            | ((max_opacity_u8 & 0xFF) << 9)
            | ((flags & 0x1FF) << 17)
            | (((lod_level as u32) & 0x7) << 26)
            | (((hlod_tier as u32) & 0x7) << 29)
    }

    #[inline]
    pub fn pack_lod_error(self_error: f32, parent_error: f32) -> u32 {
        let s_h = f32_to_f16_nonneg(self_error);
        let mut p_h = f32_to_f16_nonneg(parent_error);
        // Preserve strict monotonicity after f16 quantization so Tree Cut never drops or doubles a node.
        if parent_error.is_finite() && self_error > 0.0 && p_h <= s_h {
            p_h = s_h.saturating_add(1).min(F16_MAX_FINITE_BITS);
        }
        (s_h as u32) | ((p_h as u32) << 16)
    }

    #[inline]
    pub fn own_sphere(aabb_min: [f32; 3], aabb_max: [f32; 3]) -> [f32; 4] {
        let cx = 0.5 * (aabb_min[0] + aabb_max[0]);
        let cy = 0.5 * (aabb_min[1] + aabb_max[1]);
        let cz = 0.5 * (aabb_min[2] + aabb_max[2]);
        let ex = (0.5 * (aabb_max[0] - aabb_min[0])).max(0.0);
        let ey = (0.5 * (aabb_max[1] - aabb_min[1])).max(0.0);
        let ez = (0.5 * (aabb_max[2] - aabb_min[2])).max(0.0);
        [cx, cy, cz, (ex * ex + ey * ey + ez * ez).sqrt()]
    }

    #[inline]
    pub fn count(&self) -> u32 {
        self.count_opacity_flags & 0x1FF
    }

    #[inline]
    pub fn max_opacity_u8(&self) -> u32 {
        (self.count_opacity_flags >> 9) & 0xFF
    }

    #[inline]
    pub fn flags(&self) -> u32 {
        (self.count_opacity_flags >> 17) & 0x1FF
    }

    #[inline]
    pub fn lod_level(&self) -> u8 {
        ((self.count_opacity_flags >> 26) & 0x7) as u8
    }

    #[inline]
    pub fn hlod_tier(&self) -> u8 {
        ((self.count_opacity_flags >> 29) & 0x7) as u8
    }

    #[inline]
    pub fn set_flag(&mut self, flag: u32) {
        self.count_opacity_flags |= (flag & 0x1FF) << 17;
    }

    #[inline]
    pub fn set_lod_meta(
        &mut self,
        lod_level: u8,
        hlod_tier: u8,
        is_tree_lod: bool,
        self_error: f32,
        parent_error: f32,
        parent_sphere: [f32; 4],
    ) {
        let mut flags = self.flags();
        if is_tree_lod {
            flags |= CLUSTER_FLAG_TREE_LOD;
        }
        self.count_opacity_flags = Self::pack_meta_ex(
            self.count(),
            self.max_opacity_u8(),
            flags,
            lod_level,
            hlod_tier,
        );
        self.lod_error_packed = Self::pack_lod_error(self_error, parent_error);
        self.parent_sphere = parent_sphere;
    }
}

static NEXT_POOL_GEN: AtomicU64 = AtomicU64::new(1);

fn next_generation() -> u64 {
    NEXT_POOL_GEN.fetch_add(1, Ordering::Relaxed)
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// 96-byte multi-draw indirect + two-phase cluster state + indirect shade dispatch sharing a single storage buffer
/// (keeps `project_splats` at exact 8/8 WebGPU Core storage buffers!):
/// - Offset 0:  `opaque`           (`first_instance = 0`, legacy sorted opaque when Early-Z is off / CpuCounting)
/// - Offset 16: `vol`              (`first_instance = opaque.instance_count`, unified sorted Surface Translucent + VolumetricMedia)
/// - Offset 32: `opaque_earlyz`    (`first_instance = 0`, total unsorted Track A opaque/mask/bayer splats: P1 + P2)
/// - Offset 48: `opaque_earlyz_p2` (`first_instance = p1_opaque_count`, `instance_count = p2_opaque_count` for Phase 2 depth fill)
/// - Offset 64: `cluster_state`    (`[p1_clusters, p2_clusters, p1_opaque_count, phase]`)
/// - Offset 80: `shade_dispatch`   (`[ceil(vol.instance_count / 256), 1, 1, 0]` for indirect unified translucent compute shading)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DualDrawIndirectArgs {
    pub opaque: DrawIndirectArgs,
    pub vol: DrawIndirectArgs,
    pub opaque_earlyz: DrawIndirectArgs,
    pub opaque_earlyz_p2: DrawIndirectArgs,
    pub cluster_state: [u32; 4],
    pub shade_dispatch: [u32; 4],
}

/// Detailed VRAM breakdown (reserved GPU buffer sizes + active used estimates) for `GpuSplatPool`.
#[derive(Copy, Clone, Debug, Default)]
pub struct PoolVramBreakdown {
    pub geometry_reserved_bytes: u64,
    pub geometry_used_bytes: u64,
    pub live_reserved_bytes: u64,
    pub instance_reserved_bytes: u64,
    pub instance_used_bytes: u64,
    pub cluster_reserved_bytes: u64,
    pub cluster_used_bytes: u64,
    pub projected_reserved_bytes: u64,
    pub sorting_reserved_bytes: u64,
    pub sideband_reserved_bytes: u64,
    pub compact_reserved_bytes: u64,
    pub total_reserved_bytes: u64,
}

/// Per-instance binding describing how a logical `GpuInstance` references a unique instanced SPXG source.
#[derive(Copy, Clone, Debug)]
pub struct InstancedSourceRef {
    pub instance_idx: u32,
    /// When `true`, this instance shares the source's canonical BLAS sub-cluster micro-tree
    /// (same material base, per-splat material flag, tint/opacity overrides, and normal encoding).
    pub share_blas: bool,
}

/// 64-byte (4 × `vec4`) per-instance coarse culling & LOD/HLOD descriptor for GPU Two-Level Culling.
/// Layout matches `InstanceCullDesc` in `instance_cull.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct InstanceCullDescGpu {
    pub aabb_min: [f32; 3],
    pub max_scale: f32,
    pub aabb_max: [f32; 3],
    pub flags: u32,
    pub chunk_list_offset: u32,
    pub chunk_count: u32,
    pub inst_local_rank: u32,
    pub instance_idx: u32,
    /// Lower activation threshold: screen-height ratio (`INST_CULL_FLAG_LOD_RANGE`) or meters (`INST_CULL_FLAG_DISTANCE_RANGE`).
    pub lod_min_thresh: f32,
    /// Upper activation threshold (`1e30` for open upper bound).
    pub lod_max_thresh: f32,
    /// Cross-fade / scale-fade transition width (0.0 = hard cut).
    pub lod_fade_width: f32,
    /// Packed LOD metadata: `lod_level:4 | (fade_mode:2 << 4) | (hlod_tier:3 << 6) | (bias_q8:8 << 9)` (`bias_q8 = round(clamp(bias, 0.1, 4.0) * 64.0)`).
    pub lod_meta: u32,
}

const _: () = assert!(std::mem::size_of::<InstanceCullDescGpu>() == 64);

impl InstanceCullDescGpu {
    #[inline]
    pub fn pack_lod_meta(lod_level: u8, fade_mode: u8, hlod_tier: u8, lod_bias: f32) -> u32 {
        let bias_q8 = (lod_bias.clamp(0.1, 4.0) * 64.0).round().clamp(1.0, 255.0) as u32;
        ((lod_level as u32) & 0xF)
            | (((fade_mode as u32) & 0x3) << 4)
            | (((hlod_tier as u32) & 0x7) << 6)
            | (bias_q8 << 9)
    }
}

/// Batch update record for applying per-instance LOD / HLOD culling ranges to `GpuSplatPool`.
#[derive(Copy, Clone, Debug)]
pub struct InstanceLodRangeUpdate {
    pub instance_idx: u32,
    pub min_thresh: f32,
    pub max_thresh: f32,
    pub fade_width: f32,
    pub lod_level: u8,
    pub fade_mode: u8,
    pub hlod_tier: u8,
    pub lod_bias: f32,
    pub is_distance_mode: bool,
    pub hlod_role_flag: u32,
}

#[derive(Clone, Debug)]
struct InstancedSourceCullSlot {
    cid_offset: u32,
    capacity: u32,
    active_count: u32,
    desc_start: u32,
    desc_end: u32,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    max_scale: f32,
}

/// Coarse chunk descriptor for one unique source stream during instanced SPXG v2 initialization.
#[derive(Copy, Clone, Debug)]
pub struct InstancedCoarseSourceSpec<'a> {
    pub splat_offset: u32,
    pub total_chunks: u32,
    pub source_bounds: ([f32; 3], [f32; 3]),
    pub chunk_sizes: &'a [u16],
    pub chunk_bounds: &'a [([f32; 3], [f32; 3])],
    pub instance_refs: &'a [InstancedSourceRef],
    pub boundary_ordered: bool,
}

/// Centralized GPU storage pool shared zero-copy between `engine-physics-mpm` and `engine-render`.
///
/// Maintains a Two-Tier Rest/Live snapshot architecture plus GPU Instance table:
/// - `rest_splats_buf`: Authoritative Edit-mode splat buffer (local space for instanced entities, untouched during Play).
/// - `live_splats_buf`: Play-mode working buffer mutated in-place by MPM compute shaders.
/// - `instances_buf`: Per-entity 96B `GpuInstance` transforms/visibility/exact `EntityId`s (updated in O(1) without re-baking).
/// - `splat_instance_ids_buf`: Per-splat `u32` index mapping each splat to its `GpuInstance`.
pub struct GpuSplatPool {
    pub rest_splats_buf: wgpu::Buffer,
    pub live_splats_buf: wgpu::Buffer,
    /// Per-splat world-space motion delta `[prev_wp - cur_wp, bitcast(trail_color_packed)]` (16B/splat).
    /// Lazily allocated alongside `live_splats_buf` (16B zero stub when static) for exact `gbuf_velocity`
    /// across SemanticMotion, WindFoliage, and Niagara 3D VFX dust motes.
    pub motion_delta_buf: wgpu::Buffer,
    pub splat_instance_ids_buf: wgpu::Buffer,
    pub instances_buf: wgpu::Buffer,
    /// Previous-frame `GpuInstance[]` snapshot used for per-splat motion vector calculation.
    pub prev_instances_buf: wgpu::Buffer,
    pub materials_buf: wgpu::Buffer,
    pub projected_buf: wgpu::Buffer,
    pub sort_keys_buf: wgpu::Buffer,
    pub sort_vals_buf: wgpu::Buffer,
    pub draw_indirect_buf: wgpu::Buffer,
    /// GPU-Driven 256-splat cluster metadata (`array<SplatClusterGpu>`, 48 B/cluster).
    pub clusters_buf: wgpu::Buffer,
    pub cluster_count: u32,
    pub base_cluster_count: u32,
    pub cluster_capacity: u32,
    pub clusters_cpu: Vec<SplatClusterGpu>,
    /// Two-level GPU culling: per-instance coarse AABB + cluster range/directory descriptors (48 B/instance).
    pub instance_cull_descs_buf: wgpu::Buffer,
    /// Two-level GPU culling: packed active (non-subdivided) chunk base CIDs per unique instanced source (`4 B/chunk`).
    pub source_chunk_base_cids_buf: wgpu::Buffer,
    instance_cull_desc_cap: u32,
    source_chunk_cid_cap: u32,
    instance_cull_descs_cpu: Vec<InstanceCullDescGpu>,
    source_chunk_base_cids_cpu: Vec<u32>,
    instanced_source_cull_slots: Vec<InstancedSourceCullSlot>,
    instance_cull_ready: bool,
    instance_cull_has_lod_or_hlod: bool,
    instance_cull_dirty: AtomicBool,
    /// Per-instance bounding cluster index range `[start..end)` (or `(u32::MAX, 0)` if none)
    /// for O(k) dynamic flag updates in `mark_instance_dynamic_shadow`.
    instance_cluster_ranges: Vec<(u32, u32)>,
    clusters_dirty: AtomicBool,
    dirty_cluster_min: AtomicU32,
    dirty_cluster_max: AtomicU32,
    sort_slot_capacity: u32,
    /// Sideband packed quantized `u8` SH1-3 coefficients (`array<u32>`). Dummy 4B buffer when empty.
    pub sh_coeffs_buf: wgpu::Buffer,
    /// Per-instance 16B `ShInstanceMetaGpu` descriptors (`byte_offset`, `degree`, `scale`, `base_splat`).
    pub sh_instance_meta_buf: wgpu::Buffer,
    pub sh_splat_count: u32,
    pub sh_coeffs_word_cap: u32,
    pub sh_meta_cap: u32,
    /// P0: Sideband continuous per-splat PBR `(rough_u8 | metal_u8<<8 | ao_u8<<16 | flags<<24)`.
    /// Dummy 4B buffer when empty (zero overhead for non-PBR/legacy assets).
    pub pbr_sideband_buf: wgpu::Buffer,
    /// Per-instance 16B `PbrInstanceMetaGpu` descriptors (`word_offset`, `splat_count`, `base_splat`, `flags`).
    pub pbr_instance_meta_buf: wgpu::Buffer,
    pub pbr_sideband_count: u32,
    pub pbr_word_cap: u32,
    pub pbr_meta_cap: u32,
    /// P1: Optional GStex per-splat local UV derivatives (`array<SplatGstexUvGpu>`, 32B/splat).
    pub gstex_uv_buf: wgpu::Buffer,
    /// P1: Per-instance 16B `GstexInstanceMetaGpu` descriptors (`uv_offset`, `splat_count`, `base_splat`, `layer_flags`).
    pub gstex_instance_meta_buf: wgpu::Buffer,
    pub gstex_splat_count: u32,
    pub gstex_uv_cap: u32,
    pub gstex_meta_cap: u32,
    /// P1: Mipmapped 2D Texture Arrays for GStex PBR materials (1x1x1 dummy when empty).
    _gstex_albedo_tex: wgpu::Texture,
    pub gstex_albedo_view: wgpu::TextureView,
    _gstex_normal_tex: wgpu::Texture,
    pub gstex_normal_view: wgpu::TextureView,
    _gstex_orm_tex: wgpu::Texture,
    pub gstex_orm_view: wgpu::TextureView,
    pub gstex_atlas_dim: u32,
    pub gstex_layer_count: u32,
    pub gstex_atlas_gen: u64,

    /// P2: Optional 32-byte compact static splat storage (`SplatCompact32B`, 50% VRAM & bandwidth vs 64B `SplatGpu`).
    pub compact_splats_buf: wgpu::Buffer,
    pub compact_splat_cap: u32,
    pub compact_splat_count: u32,

    pub splat_count: u32,
    /// Total logical splats across all instances (equals `splat_count` when non-instanced).
    pub logical_splat_count: u32,
    pub padded_count: u32,
    pub capacity_padded: u32,
    /// Capacity (in splat slots) of `projected_buf`, `sort_keys_buf`, and `sort_vals_buf`.
    /// Decoupled from `capacity_padded` so instanced scenes keep `rest_splats_buf` tiny while sizing
    /// projection workspace strictly to visible clusters!
    pub projected_slot_capacity: u32,
    pub base_splat_count: u32,
    /// True when multiple `SplatClusterGpu` entries share physical source splat slices in `rest_splats_buf`.
    instanced_geometry: bool,
    /// Number of unique deduplicated geometry sources uploaded (0 for legacy flat uploads).
    unique_source_count: u32,
    /// Number of unique physical BLAS sub-cluster micro-tree slots currently allocated (`0..unique_blas_clusters`).
    unique_blas_clusters: u32,
    pub instance_count: u32,
    pub instance_capacity: u32,
    pub base_instance_count: u32,
    pub material_count: u32,
    pub material_capacity: u32,
    pub base_material_count: u32,
    pub use_live: bool,
    /// True when `live_splats_buf` is allocated at full `capacity_padded` size; false when holding
    /// a tiny 64-byte dummy buffer for static/Edit-mode scenes (saves 271 MB VRAM on Bistro!).
    live_allocated: bool,
    /// Incremented whenever buffers reallocate OR active buffer toggles (`rest` <-> `live`),
    /// signaling downstream passes to refresh their cached BindGroups.
    pub generation: u64,
    /// Lightweight CPU mirrors for `SortMode::CpuCounting` and fast single-instance/material updates.
    pub instances_cpu: Vec<GpuInstance>,
    pub materials_cpu: Vec<MaterialGpu>,
    pub splat_instance_ids_cpu: Vec<u32>,
    /// True if any uploaded rest splat carries `SPLAT_KIND_VOLUMETRIC_MEDIA` (bit 15).
    has_vol_tagged_splats: bool,
    /// Conservative world-space AABB covering static volumetric-media splats.
    vol_tagged_bounds: Option<([f32; 3], [f32; 3])>,
    /// True if any dynamic Play-mode overlay splat (VFX / Ribbon) carries `SPLAT_KIND_VOLUMETRIC_MEDIA`.
    has_vol_overlay_splats: bool,
    /// Cached result of scanning active instances/materials for Track B `VolumetricMedia` (O(1) `has_vol_media()`).
    has_vol_instances: bool,
    /// True if any uploaded base splat has baked opacity in `(0.001, 0.90)` (candidate for unified surface translucency).
    has_low_opacity_base_splats: bool,
    /// True if any dynamic Play-mode overlay splat has opacity in `(0.001, 0.90)`.
    has_low_opacity_overlay_splats: bool,
    /// Cached result of scanning active instances/materials for surface translucency (`AlphaMode::Translucent`,
    /// `Auto` with `opacity < 0.90`, `ForceTranslucent`, or `tint_material.w < 0.90`).
    has_translucent_instances_or_mats: bool,
    /// Contiguous base splat ranges carrying per-splat `SPLAT_KIND_VOLUMETRIC_MEDIA` tags.
    vol_tagged_base_ranges: Vec<std::ops::Range<u32>>,
    /// Contiguous overlay splat ranges belonging to Track B `VolumetricMedia`.
    vol_overlay_ranges: Vec<std::ops::Range<u32>>,
    /// Coalesced contiguous splat index ranges covering ALL Track B `VolumetricMedia` splats.
    pub vol_splat_ranges: Vec<std::ops::Range<u32>>,
    /// Coalesced contiguous splat index ranges covering dynamic/MPM/overlay shadow casters.
    pub mpm_splat_ranges: Vec<std::ops::Range<u32>>,
    /// Conservative world-space AABB covering dynamic volumetric overlay splats.
    vol_overlay_bounds: Option<([f32; 3], [f32; 3])>,
    /// Conservative world-space AABB covering ALL uploaded splats (fallback when an instance switches to VolumetricMedia at runtime).
    scene_splat_bounds: Option<([f32; 3], [f32; 3])>,
    /// Monotonic counters (used to assert zero-reupload on Transform/Active/Material edits).
    splat_upload_count: u64,
    instance_write_count: u64,
    /// Monotonic counter bumped ONLY on base instance/rest mutations (NOT on dynamic VFX overlays),
    /// preventing transient VFX overlays from falsely busting `GpuClusterCuller` static convergence.
    base_instance_write_count: u64,
    material_write_count: u64,
    /// Static vs Dynamic Shadow Separation state:
    /// Contiguous `(instance_idx, start_splat, end_splat)` runs for base splats `[0..base_splat_count]`.
    base_instance_runs: Vec<(u32, u32, u32)>,
    /// Per-instance flag marking instances whose shadows are rendered in the dynamic overlay pass
    /// (MPM particles, GPU-skinned characters, moving props in Play mode).
    dynamic_shadow_instances: Vec<bool>,
    /// Monotonic version bumped ONLY when static shadow casters/materials/geometry change.
    static_shadow_ver: u64,
    /// Monotonic version bumped when dynamic shadow casters move or deform in `live_splats_buf`.
    dynamic_shadow_ver: u64,
    /// Per-instance last-dirty `dynamic_shadow_ver` stamp (lock-free, readable through `&GpuSplatPool`).
    instance_dynamic_ver: Vec<u64>,
    /// Last `dynamic_shadow_ver` where a coarse unspecified dynamic pass (MPM/foliage/semantic/paint) ran.
    dirty_dynamic_all_ver: u64,
    /// True if any uploaded base splat carries a non-zero shader `anim_mode` (`(anim_extra.w >> 24) != 0`).
    has_shader_anim_splats: bool,
}

impl GpuSplatPool {
    pub fn padded_for(n: usize) -> u32 {
        let n = n.max(1) as u32;
        n.div_ceil(POOL_BLOCK_ALIGN) * POOL_BLOCK_ALIGN
    }

    /// Maximum number of splats supported by the current device's storage binding, buffer size,
    /// and 1D compute workgroup dispatch limits, aligned down to `POOL_BLOCK_ALIGN`.
    pub fn max_splat_capacity(device: &wgpu::Device) -> u32 {
        let limits = device.limits();
        let max_binding = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let by_binding = max_binding / (std::mem::size_of::<ProjectedSplat>() as u64);
        let by_dispatch =
            (limits.max_compute_workgroups_per_dimension as u64) * (POOL_BLOCK_ALIGN as u64);
        let raw = by_binding.min(by_dispatch).min(u32::MAX as u64) as u32;
        (raw / POOL_BLOCK_ALIGN) * POOL_BLOCK_ALIGN
    }

    pub fn new(device: &wgpu::Device, initial_count: usize) -> Self {
        let padded = Self::padded_for(initial_count);
        let alloc_live = padded < LAZY_LIVE_SPLAT_THRESHOLD;
        let (rest, live, motion_delta, inst_ids, proj, keys, vals) =
            allocate_buffers(device, padded, alloc_live);
        let instances_buf = allocate_instances_buffer(device, INITIAL_INSTANCE_CAPACITY);
        let prev_instances_buf = allocate_instances_buffer(device, INITIAL_INSTANCE_CAPACITY);
        let materials_buf = allocate_materials_buffer(device, INITIAL_MATERIAL_CAPACITY);
        let draw_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_draw_indirect"),
            size: std::mem::size_of::<DualDrawIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | crate::context::INDIRECT_USAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_capacity = (padded / CLUSTER_SIZE).max(64);
        let clusters_buf = allocate_clusters_buffer(device, cluster_capacity);
        let instance_cull_desc_cap = 64u32;
        let instance_cull_descs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_instance_cull_descs"),
            size: (instance_cull_desc_cap as u64) * std::mem::size_of::<InstanceCullDescGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let source_chunk_cid_cap = 64u32;
        let source_chunk_base_cids_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_source_chunk_base_cids"),
            size: (source_chunk_cid_cap as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sh_coeffs_word_cap = 1u32;
        let sh_coeffs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_sh_coeffs"),
            size: (sh_coeffs_word_cap as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sh_meta_cap = 4u32;
        let sh_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_sh_instance_meta"),
            size: (sh_meta_cap as u64) * std::mem::size_of::<ShInstanceMetaGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pbr_word_cap = 1u32;
        let pbr_sideband_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_pbr_sideband"),
            size: (pbr_word_cap as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pbr_meta_cap = 4u32;
        let pbr_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_pbr_instance_meta"),
            size: (pbr_meta_cap as u64) * std::mem::size_of::<PbrInstanceMetaGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let gstex_uv_cap = 1u32;
        let gstex_uv_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_gstex_uv"),
            size: (gstex_uv_cap as u64) * std::mem::size_of::<SplatGstexUvGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let gstex_meta_cap = 4u32;
        let gstex_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_gstex_instance_meta"),
            size: (gstex_meta_cap as u64) * std::mem::size_of::<GstexInstanceMetaGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let (gstex_albedo_tex, gstex_albedo_view) = create_dummy_gstex_array(
            device,
            "gstex_albedo_dummy",
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (gstex_normal_tex, gstex_normal_view) = create_dummy_gstex_array(
            device,
            "gstex_normal_dummy",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (gstex_orm_tex, gstex_orm_view) = create_dummy_gstex_array(
            device,
            "gstex_orm_dummy",
            wgpu::TextureFormat::Rgba8Unorm,
        );

        Self {
            rest_splats_buf: rest,
            live_splats_buf: live,
            motion_delta_buf: motion_delta,
            splat_instance_ids_buf: inst_ids,
            instances_buf,
            prev_instances_buf,
            materials_buf,
            projected_buf: proj,
            sort_keys_buf: keys,
            sort_vals_buf: vals,
            draw_indirect_buf,
            clusters_buf,
            cluster_count: 0,
            base_cluster_count: 0,
            cluster_capacity,
            clusters_cpu: Vec::new(),
            instance_cull_descs_buf,
            source_chunk_base_cids_buf,
            instance_cull_desc_cap,
            source_chunk_cid_cap,
            instance_cull_descs_cpu: Vec::new(),
            source_chunk_base_cids_cpu: Vec::new(),
            instanced_source_cull_slots: Vec::new(),
            instance_cull_ready: false,
            instance_cull_has_lod_or_hlod: false,
            instance_cull_dirty: AtomicBool::new(false),
            instance_cluster_ranges: vec![(u32::MAX, 0)],
            clusters_dirty: AtomicBool::new(false),
            dirty_cluster_min: AtomicU32::new(u32::MAX),
            dirty_cluster_max: AtomicU32::new(0),
            sort_slot_capacity: padded,
            sh_coeffs_buf,
            sh_instance_meta_buf,
            sh_splat_count: 0,
            sh_coeffs_word_cap,
            sh_meta_cap,
            pbr_sideband_buf,
            pbr_instance_meta_buf,
            pbr_sideband_count: 0,
            pbr_word_cap,
            pbr_meta_cap,
            gstex_uv_buf,
            gstex_instance_meta_buf,
            gstex_splat_count: 0,
            gstex_uv_cap,
            gstex_meta_cap,
            _gstex_albedo_tex: gstex_albedo_tex,
            gstex_albedo_view,
            _gstex_normal_tex: gstex_normal_tex,
            gstex_normal_view,
            _gstex_orm_tex: gstex_orm_tex,
            gstex_orm_view,
            gstex_atlas_dim: 0,
            gstex_layer_count: 0,
            gstex_atlas_gen: 1,
            compact_splats_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_compact_splats_32b"),
                size: std::mem::size_of::<SplatCompact32B>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            compact_splat_cap: 1,
            compact_splat_count: 0,
            splat_count: initial_count as u32,
            logical_splat_count: initial_count as u32,
            padded_count: padded,
            capacity_padded: padded,
            projected_slot_capacity: padded,
            base_splat_count: initial_count as u32,
            instanced_geometry: false,
            unique_source_count: 0,
            unique_blas_clusters: 0,
            instance_count: 1,
            instance_capacity: INITIAL_INSTANCE_CAPACITY,
            base_instance_count: 1,
            material_count: 1,
            material_capacity: INITIAL_MATERIAL_CAPACITY,
            base_material_count: 1,
            use_live: false,
            live_allocated: alloc_live,
            generation: next_generation(),
            instances_cpu: vec![GpuInstance::identity_live(0)],
            materials_cpu: vec![MaterialGpu::default()],
            splat_instance_ids_cpu: vec![0; initial_count],
            has_vol_tagged_splats: false,
            vol_tagged_bounds: None,
            has_vol_overlay_splats: false,
            has_vol_instances: false,
            has_low_opacity_base_splats: false,
            has_low_opacity_overlay_splats: false,
            has_translucent_instances_or_mats: false,
            vol_tagged_base_ranges: Vec::new(),
            vol_overlay_ranges: Vec::new(),
            vol_splat_ranges: Vec::new(),
            mpm_splat_ranges: Vec::new(),
            vol_overlay_bounds: None,
            scene_splat_bounds: None,
            splat_upload_count: 0,
            instance_write_count: 0,
            base_instance_write_count: 0,
            material_write_count: 0,
            base_instance_runs: if initial_count > 0 {
                vec![(0, 0, initial_count as u32)]
            } else {
                Vec::new()
            },
            dynamic_shadow_instances: vec![false],
            static_shadow_ver: 0,
            dynamic_shadow_ver: 0,
            instance_dynamic_ver: Vec::new(),
            dirty_dynamic_all_ver: 0,
            has_shader_anim_splats: false,
        }
    }

    /// True if any splat, active instance, overlay, or material in the pool routes to Track B `VolumetricMedia` (O(1)).
    #[inline]
    pub fn has_vol_media(&self) -> bool {
        if self.splat_count == 0 {
            return false;
        }
        self.has_vol_tagged_splats || self.has_vol_overlay_splats || self.has_vol_instances
    }

    /// True if any non-volumetric surface splat, active instance, overlay, or material may route
    /// to the unified translucent forward pipeline.
    #[inline]
    pub fn has_surface_translucent_splats(&self) -> bool {
        if self.splat_count == 0 {
            return false;
        }
        self.has_low_opacity_base_splats
            || self.has_low_opacity_overlay_splats
            || self.has_translucent_instances_or_mats
    }

    /// True if any splat, active instance, overlay, or material may route to the unified translucent
    /// forward pipeline (Surface Translucent OR VolumetricMedia). O(1) conservative check so 100% opaque
    /// scenes skip all translucent passes and keep `splat_hw_depth` as `StoreOp::Discard`.
    #[inline]
    pub fn has_translucent_splats(&self) -> bool {
        self.has_vol_media() || self.has_surface_translucent_splats()
    }

    /// Coalesced contiguous splat index ranges covering ALL Track B `VolumetricMedia` splats.
    #[inline]
    pub fn vol_splat_ranges(&self) -> &[std::ops::Range<u32>] {
        &self.vol_splat_ranges
    }

    /// Conservative upper bound on total Track B `VolumetricMedia` splats across `vol_splat_ranges`.
    #[inline]
    pub fn vol_splat_count_upper_bound(&self) -> u32 {
        self.vol_splat_ranges
            .iter()
            .map(|r| r.end.saturating_sub(r.start))
            .sum()
    }

    /// Coalesced contiguous splat index ranges covering dynamic/MPM/overlay shadow casters.
    #[inline]
    pub fn dynamic_shadow_splat_ranges(&self) -> &[std::ops::Range<u32>] {
        &self.mpm_splat_ranges
    }

    fn record_instance_cluster_range(&mut self, inst_idx: u32, start: u32, end: u32) {
        if start >= end {
            return;
        }
        let idx = inst_idx as usize;
        if idx >= self.instance_cluster_ranges.len() {
            self.instance_cluster_ranges.resize(idx + 1, (u32::MAX, 0));
        }
        let r = &mut self.instance_cluster_ranges[idx];
        r.0 = r.0.min(start);
        r.1 = r.1.max(end);
    }

    fn mark_dirty_cluster_range(&self, min_c: u32, max_c_excl: u32) {
        if min_c < max_c_excl {
            self.dirty_cluster_min.fetch_min(min_c, Ordering::AcqRel);
            self.dirty_cluster_max.fetch_max(max_c_excl, Ordering::AcqRel);
            self.clusters_dirty.store(true, Ordering::Release);
        }
    }

    fn clear_dirty_cluster_range(&self) {
        self.dirty_cluster_min.store(u32::MAX, Ordering::Release);
        self.dirty_cluster_max.store(0, Ordering::Release);
        self.clusters_dirty.store(false, Ordering::Release);
    }

    fn recompute_vol_caches(&mut self) {
        let any_vol_mat = self.materials_cpu.iter().any(|m| m.is_volumetric_media());
        let any_trans_mat = self
            .materials_cpu
            .iter()
            .any(|m| !m.is_volumetric_media() && m.may_route_translucent());
        let mut has_vol_inst = false;
        let mut has_trans_inst = false;
        for inst in &self.instances_cpu {
            if !inst.is_active() {
                continue;
            }
            if inst.is_volumetric_media() {
                has_vol_inst = true;
            }
            let aov = inst.alpha_override();
            if aov == engine_splat::types::INSTANCE_ALPHA_OVERRIDE_TRANSLUCENT {
                has_trans_inst = true;
            } else if aov == engine_splat::types::INSTANCE_ALPHA_OVERRIDE_DEFAULT {
                if (inst.entity_id_flags[2] & INSTANCE_FLAG_MAT_OVERRIDE) != 0
                    && inst.tint_material[3] < 0.90
                {
                    has_trans_inst = true;
                }
                if (inst.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT) != 0 && any_trans_mat {
                    has_trans_inst = true;
                }
                if let Some(m) = self.materials_cpu.get(inst.material_id() as usize) {
                    if m.is_volumetric_media() {
                        has_vol_inst = true;
                    } else if m.may_route_translucent() {
                        has_trans_inst = true;
                    }
                }
            } else if any_vol_mat {
                if let Some(m) = self.materials_cpu.get(inst.material_id() as usize) {
                    if m.is_volumetric_media() {
                        has_vol_inst = true;
                    }
                }
            }
        }
        self.has_vol_instances = has_vol_inst;
        self.has_translucent_instances_or_mats = has_trans_inst;

        self.vol_splat_ranges.clear();
        if self.splat_count == 0
            || (!self.has_vol_tagged_splats
                && !self.has_vol_overlay_splats
                && !has_vol_inst
                && !any_vol_mat)
        {
            return;
        }

        let mut raw: Vec<std::ops::Range<u32>> = Vec::new();
        for r in &self.vol_tagged_base_ranges {
            let s = r.start.min(self.base_splat_count);
            let e = r.end.min(self.base_splat_count);
            if s < e {
                raw.push(s..e);
            }
        }
        if self.base_instance_runs.is_empty() && self.base_splat_count > 0 {
            if has_vol_inst {
                raw.push(0..self.base_splat_count);
            }
        } else {
            for &(inst_idx, start, end) in &self.base_instance_runs {
                if start >= end {
                    continue;
                }
                if let Some(inst) = self.instances_cpu.get(inst_idx as usize) {
                    if !inst.is_active() {
                        continue;
                    }
                    let mat_vol = any_vol_mat
                        && (self
                            .materials_cpu
                            .get(inst.material_id() as usize)
                            .is_some_and(|m| m.is_volumetric_media())
                            || (inst.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT) != 0);
                    if inst.is_volumetric_media() || mat_vol {
                        raw.push(start..end);
                    }
                }
            }
        }
        for r in &self.vol_overlay_ranges {
            let s = r.start.min(self.splat_count);
            let e = r.end.min(self.splat_count);
            if s < e {
                raw.push(s..e);
            }
        }

        if raw.is_empty() {
            return;
        }
        raw.sort_unstable_by_key(|r| r.start);
        for r in raw {
            if let Some(last) = self.vol_splat_ranges.last_mut() {
                if r.start <= last.end {
                    last.end = last.end.max(r.end);
                    continue;
                }
            }
            self.vol_splat_ranges.push(r);
        }
    }

    fn recompute_mpm_splat_ranges(&mut self) {
        self.mpm_splat_ranges.clear();
        if self.splat_count == 0 {
            return;
        }
        let push_merged = |list: &mut Vec<std::ops::Range<u32>>, start: u32, end: u32| {
            if start >= end {
                return;
            }
            if let Some(last) = list.last_mut() {
                if last.end == start {
                    last.end = end;
                    return;
                }
            }
            list.push(start..end);
        };
        for &(inst_idx, start, end) in &self.base_instance_runs {
            if self
                .dynamic_shadow_instances
                .get(inst_idx as usize)
                .copied()
                .unwrap_or(false)
            {
                push_merged(&mut self.mpm_splat_ranges, start, end);
            }
        }
        if self.splat_count > self.base_splat_count {
            push_merged(&mut self.mpm_splat_ranges, self.base_splat_count, self.splat_count);
        }
    }

    /// Conservative world-space AABB for Track B `VolumetricMedia` splats (used to size MBOIT shadow slots).
    pub fn vol_media_world_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        if !self.has_vol_media() {
            return None;
        }
        match (self.vol_tagged_bounds, self.vol_overlay_bounds) {
            (Some((a0, a1)), Some((b0, b1))) => Some((
                [a0[0].min(b0[0]), a0[1].min(b0[1]), a0[2].min(b0[2])],
                [a1[0].max(b1[0]), a1[1].max(b1[1]), a1[2].max(b1[2])],
            )),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => self.scene_splat_bounds,
        }
    }

    pub fn splat_upload_count(&self) -> u64 {
        self.splat_upload_count
    }

    pub fn instance_write_count(&self) -> u64 {
        self.instance_write_count
    }

    /// Monotonic counter bumped ONLY on base instance/rest mutations (unaffected by transient live VFX overlays).
    pub fn base_instance_write_count(&self) -> u64 {
        self.base_instance_write_count
    }

    pub fn material_write_count(&self) -> u64 {
        self.material_write_count
    }

    pub fn static_shadow_ver(&self) -> u64 {
        self.static_shadow_ver
    }

    pub fn dynamic_shadow_ver(&self) -> u64 {
        self.dynamic_shadow_ver
    }

    pub fn has_shader_anim_splats(&self) -> bool {
        self.has_shader_anim_splats
    }

    #[inline]
    pub fn is_instanced_geometry(&self) -> bool {
        self.instanced_geometry
    }

    #[inline]
    pub fn unique_source_count(&self) -> u32 {
        self.unique_source_count
    }

    #[inline]
    pub fn unique_blas_clusters(&self) -> u32 {
        self.unique_blas_clusters
    }

    #[inline]
    pub fn max_visible_clusters(&self) -> u32 {
        (self.projected_slot_capacity / CLUSTER_SIZE).max(1)
    }

    /// Number of key/val slots required for radix sort & cluster-driven projection
    /// (`>= padded_count` and `>= cluster_count * CLUSTER_SIZE`, capped cleanly by `projected_slot_capacity`
    /// when `instanced_geometry` is active).
    pub fn sort_slot_count(&self) -> u32 {
        let raw = self
            .padded_count
            .max(self.cluster_count.saturating_mul(CLUSTER_SIZE))
            .max(POOL_BLOCK_ALIGN);
        if self.instanced_geometry {
            raw.min(self.projected_slot_capacity.max(POOL_BLOCK_ALIGN))
        } else {
            raw
        }
    }

    /// Upload any lazily mutated cluster flags (e.g. from `mark_instance_dynamic_shadow`) to GPU.
    /// Uploads ONLY the dirty byte sub-range `[dirty_min..dirty_max)` instead of the entire cluster buffer!
    pub fn flush_dirty_clusters(&self, queue: &wgpu::Queue) {
        if self.clusters_dirty.swap(false, Ordering::AcqRel) && !self.clusters_cpu.is_empty() {
            let raw_min = self.dirty_cluster_min.swap(u32::MAX, Ordering::AcqRel);
            let raw_max = self.dirty_cluster_max.swap(0, Ordering::AcqRel);
            let len = self.clusters_cpu.len();
            let (start, end) = if raw_min < raw_max {
                ((raw_min as usize).min(len), (raw_max as usize).min(len))
            } else {
                (0, len)
            };
            if start < end {
                let byte_off = (start as u64) * std::mem::size_of::<SplatClusterGpu>() as u64;
                write_buffer_chunked(
                    queue,
                    &self.clusters_buf,
                    byte_off,
                    bytemuck::cast_slice(&self.clusters_cpu[start..end]),
                );
            }
        }
        if self.instance_cull_dirty.swap(false, Ordering::AcqRel)
            && !self.instance_cull_descs_cpu.is_empty()
        {
            write_buffer_chunked(
                queue,
                &self.instance_cull_descs_buf,
                0,
                bytemuck::cast_slice(&self.instance_cull_descs_cpu),
            );
        }
    }

    /// True when two-level GPU Instance -> Cluster culling metadata is populated and synchronized
    /// with all active clusters (falls back to 1-level culling when dynamic Play overlays are active).
    #[inline]
    pub fn is_instance_cull_ready(&self) -> bool {
        self.instance_cull_ready
            && self.cluster_count == self.base_cluster_count
            && !self.instance_cull_descs_cpu.is_empty()
    }

    #[inline]
    pub fn has_instance_lod_or_hlod(&self) -> bool {
        self.instance_cull_has_lod_or_hlod
    }

    /// Apply per-instance LOD/HLOD culling thresholds onto `instance_cull_descs_cpu` and stamp
    /// `lod_level` / `hlod_tier` onto that instance's clusters for `DebugView::LodLevel` / `HlodClusters`.
    pub fn apply_instance_lod_ranges(
        &mut self,
        queue: &wgpu::Queue,
        updates: &[InstanceLodRangeUpdate],
    ) {
        if updates.is_empty() || !self.instance_cull_ready {
            return;
        }
        let mut any_desc = false;
        let mut dirty_cluster_ranges: Vec<(usize, usize)> = Vec::new();
        for u in updates {
            let role_flags = (u.hlod_role_flag & (INST_CULL_FLAG_HLOD_PROXY | INST_CULL_FLAG_HLOD_SOURCE))
                | if u.is_distance_mode {
                    INST_CULL_FLAG_DISTANCE_RANGE
                } else {
                    INST_CULL_FLAG_LOD_RANGE
                };
            let lod_meta = InstanceCullDescGpu::pack_lod_meta(
                u.lod_level,
                u.fade_mode,
                u.hlod_tier,
                u.lod_bias,
            );
            for d in &mut self.instance_cull_descs_cpu {
                if d.instance_idx == u.instance_idx {
                    d.flags = (d.flags
                        & !(INST_CULL_FLAG_LOD_RANGE
                            | INST_CULL_FLAG_DISTANCE_RANGE
                            | INST_CULL_FLAG_HLOD_PROXY
                            | INST_CULL_FLAG_HLOD_SOURCE))
                        | role_flags;
                    d.lod_min_thresh = u.min_thresh;
                    d.lod_max_thresh = u.max_thresh;
                    d.lod_fade_width = u.fade_width.max(0.0);
                    d.lod_meta = lod_meta;
                    any_desc = true;
                }
            }
            if let Some(&(c0, c1)) = self.instance_cluster_ranges.get(u.instance_idx as usize) {
                if c0 < c1 && (c1 as usize) <= self.clusters_cpu.len() {
                    for c in &mut self.clusters_cpu[c0 as usize..c1 as usize] {
                        let flags = c.flags();
                        c.count_opacity_flags = SplatClusterGpu::pack_meta_ex(
                            c.count(),
                            c.max_opacity_u8(),
                            flags,
                            u.lod_level,
                            u.hlod_tier,
                        );
                    }
                    dirty_cluster_ranges.push((c0 as usize, c1 as usize));
                }
            }
        }
        if any_desc {
            self.instance_cull_has_lod_or_hlod = true;
            write_buffer_chunked(
                queue,
                &self.instance_cull_descs_buf,
                0,
                bytemuck::cast_slice(&self.instance_cull_descs_cpu),
            );
        }
        if !dirty_cluster_ranges.is_empty() {
            let stride = std::mem::size_of::<SplatClusterGpu>() as u64;
            for (c0, c1) in dirty_cluster_ranges {
                write_buffer_chunked(
                    queue,
                    &self.clusters_buf,
                    (c0 as u64) * stride,
                    bytemuck::cast_slice(&self.clusters_cpu[c0..c1]),
                );
            }
        }
    }

    /// Clear LOD/HLOD range flags on a specific instance (used by Phase 3 HLOD runtime Break-out!).
    pub fn clear_instance_lod_range(&mut self, queue: &wgpu::Queue, instance_idx: u32) {
        if !self.instance_cull_ready {
            return;
        }
        let mut changed = false;
        for d in &mut self.instance_cull_descs_cpu {
            if d.instance_idx == instance_idx {
                d.flags &= !(INST_CULL_FLAG_LOD_RANGE
                    | INST_CULL_FLAG_DISTANCE_RANGE
                    | INST_CULL_FLAG_HLOD_PROXY
                    | INST_CULL_FLAG_HLOD_SOURCE);
                d.lod_min_thresh = 0.0;
                d.lod_max_thresh = 1e30;
                d.lod_fade_width = 0.0;
                changed = true;
            }
        }
        if changed {
            write_buffer_chunked(
                queue,
                &self.instance_cull_descs_buf,
                0,
                bytemuck::cast_slice(&self.instance_cull_descs_cpu),
            );
        }
    }

    /// Number of entries in `instance_cull_descs_buf`.
    #[inline]
    pub fn instance_cull_count(&self) -> u32 {
        self.instance_cull_descs_cpu.len() as u32
    }

    fn ensure_instance_cull_buffers(&mut self, device: &wgpu::Device) {
        let want_descs = (self.instance_cull_descs_cpu.len() as u32).max(64);
        let mut realloc = false;
        if want_descs > self.instance_cull_desc_cap {
            let cap = want_descs.next_power_of_two();
            self.instance_cull_descs_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_instance_cull_descs"),
                size: (cap as u64) * std::mem::size_of::<InstanceCullDescGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_cull_desc_cap = cap;
            realloc = true;
        }
        let want_cids = (self.source_chunk_base_cids_cpu.len() as u32).max(64);
        if want_cids > self.source_chunk_cid_cap {
            let cap = want_cids.next_power_of_two();
            self.source_chunk_base_cids_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_source_chunk_base_cids"),
                size: (cap as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.source_chunk_cid_cap = cap;
            realloc = true;
        }
        if realloc {
            self.generation = next_generation();
        }
    }

    /// Promote an instance to the dynamic shadow caster set (excluded from cached static shadow map
    /// and rendered via fast `LoadOp::Load` overlay each frame it moves/deforms).
    pub fn mark_instance_dynamic_shadow(&mut self, instance_idx: u32) {
        let idx = instance_idx as usize;
        if idx >= self.dynamic_shadow_instances.len() {
            self.dynamic_shadow_instances.resize(idx + 1, false);
        }
        if !self.dynamic_shadow_instances[idx] {
            self.dynamic_shadow_instances[idx] = true;
            // Static map must be rebaked once without this instance so it doesn't leave a ghost shadow.
            self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
            let mut dmin = u32::MAX;
            let mut dmax = 0u32;
            if let Some(&(c_start, c_end)) = self.instance_cluster_ranges.get(idx) {
                if c_start < c_end {
                    let lo = (c_start as usize).min(self.clusters_cpu.len());
                    let hi = (c_end as usize).min(self.clusters_cpu.len());
                    for cid in lo..hi {
                        let c = &mut self.clusters_cpu[cid];
                        if c.instance_idx == instance_idx && (c.flags() & CLUSTER_FLAG_DYNAMIC) == 0 {
                            c.set_flag(CLUSTER_FLAG_DYNAMIC);
                            dmin = dmin.min(cid as u32);
                            dmax = dmax.max(cid as u32 + 1);
                        }
                    }
                }
            }
            if dmin < dmax {
                self.mark_dirty_cluster_range(dmin, dmax);
            }
            if self.instance_cull_ready {
                let mut touched_desc = false;
                for desc in &mut self.instance_cull_descs_cpu {
                    if desc.instance_idx == instance_idx
                        && (desc.flags & INST_CULL_FLAG_DYNAMIC) == 0
                    {
                        desc.flags |= INST_CULL_FLAG_DYNAMIC;
                        touched_desc = true;
                    }
                }
                if touched_desc {
                    self.instance_cull_dirty.store(true, Ordering::Release);
                }
            }
            self.recompute_mpm_splat_ranges();
        }
        self.dynamic_shadow_ver = self.dynamic_shadow_ver.saturating_add(1);
        let idx = instance_idx as usize;
        if idx >= self.instance_dynamic_ver.len() {
            self.instance_dynamic_ver.resize(idx + 1, 0);
        }
        self.instance_dynamic_ver[idx] = self.dynamic_shadow_ver;
    }

    /// Signal that a specific dynamic instance mutated in `live_splats_buf` this frame (e.g. GPU skinning).
    /// Allows downstream BVH/GI/Shadow systems to inspect only the actually-mutated instance's flags
    /// (`NO_GI` / `NO_SHADOW`) instead of treating every dynamic cluster in the scene as dirty.
    pub fn mark_instance_dynamic_dirty(&mut self, instance_idx: u32) {
        self.dynamic_shadow_ver = self.dynamic_shadow_ver.saturating_add(1);
        let idx = instance_idx as usize;
        if idx >= self.instance_dynamic_ver.len() {
            self.instance_dynamic_ver.resize(idx + 1, 0);
        }
        self.instance_dynamic_ver[idx] = self.dynamic_shadow_ver;
    }

    /// Signal that dynamic splats in `live_splats_buf` were mutated across an unspecified dynamic set
    /// (MPM / Wind foliage / Semantic motion / Play paint).
    pub fn mark_dynamic_shadow_dirty(&mut self) {
        self.dynamic_shadow_ver = self.dynamic_shadow_ver.saturating_add(1);
        self.dirty_dynamic_all_ver = self.dynamic_shadow_ver;
    }

    /// Per-instance last-dirty `dynamic_shadow_ver` slice (indexed by `instance_idx`).
    #[inline]
    pub fn instance_dynamic_vers(&self) -> &[u64] {
        &self.instance_dynamic_ver
    }

    /// Last `dynamic_shadow_ver` stamped by a coarse unspecified dynamic pass (`mark_dynamic_shadow_dirty`).
    #[inline]
    pub fn dirty_dynamic_all_ver(&self) -> u64 {
        self.dirty_dynamic_all_ver
    }

    /// True if `instance_idx` was marked dynamically dirty after `since_ver` (or a coarse dynamic pass ran).
    #[inline]
    pub fn is_instance_dynamic_dirty_since(&self, instance_idx: u32, since_ver: u64) -> bool {
        if self.dirty_dynamic_all_ver > since_ver {
            return true;
        }
        self.instance_dynamic_ver
            .get(instance_idx as usize)
            .copied()
            .unwrap_or(0)
            > since_ver
    }

    /// Partition `[0..splat_count]` into merged contiguous `(static_ranges, dynamic_ranges)`
    /// for static-cached + dynamic-overlay shadow rendering.
    pub fn shadow_partition(&self) -> (Vec<std::ops::Range<u32>>, Vec<std::ops::Range<u32>>) {
        let mut static_ranges: Vec<std::ops::Range<u32>> = Vec::new();
        let mut dynamic_ranges: Vec<std::ops::Range<u32>> = Vec::new();
        if self.splat_count == 0 {
            return (static_ranges, dynamic_ranges);
        }

        let push_merged = |list: &mut Vec<std::ops::Range<u32>>, start: u32, end: u32| {
            if start >= end {
                return;
            }
            if let Some(last) = list.last_mut() {
                if last.end == start {
                    last.end = end;
                    return;
                }
            }
            list.push(start..end);
        };

        if self.base_instance_runs.is_empty() && self.base_splat_count > 0 {
            push_merged(&mut static_ranges, 0, self.base_splat_count);
        } else {
            for &(inst_idx, start, end) in &self.base_instance_runs {
                let is_dyn = self
                    .dynamic_shadow_instances
                    .get(inst_idx as usize)
                    .copied()
                    .unwrap_or(false);
                if is_dyn {
                    push_merged(&mut dynamic_ranges, start, end);
                } else {
                    push_merged(&mut static_ranges, start, end);
                }
            }
        }

        if self.splat_count > self.base_splat_count {
            push_merged(&mut dynamic_ranges, self.base_splat_count, self.splat_count);
        }

        (static_ranges, dynamic_ranges)
    }

    /// Active splat buffer read by `engine-render::project_splats`.
    pub fn active_splats_buf(&self) -> &wgpu::Buffer {
        if self.use_live && self.live_allocated {
            &self.live_splats_buf
        } else {
            &self.rest_splats_buf
        }
    }

    /// True if `live_splats_buf` is allocated at full pool capacity (false for static large scenes).
    pub fn is_live_allocated(&self) -> bool {
        self.live_allocated
    }

    /// Ensure `live_splats_buf` is allocated at full `capacity_padded` size and initialized from
    /// `rest_splats_buf[0..base_splat_count]` before Play / MPM / Skinning / Wind / Trails / Chemistry.
    pub fn ensure_live_allocated(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let needed_bytes =
            (self.capacity_padded.max(POOL_BLOCK_ALIGN) as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let needed_motion_bytes =
            (self.capacity_padded.max(POOL_BLOCK_ALIGN) as u64) * 16;
        if self.live_allocated
            && self.live_splats_buf.size() >= needed_bytes
            && self.motion_delta_buf.size() >= needed_motion_bytes
        {
            return;
        }
        let live = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_live_splats"),
            size: needed_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let motion_delta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_motion_delta"),
            size: needed_motion_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let copy_bytes = (self.base_splat_count as u64) * std::mem::size_of::<SplatGpu>() as u64;
        if copy_bytes > 0 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pool_lazy_live_init"),
            });
            enc.copy_buffer_to_buffer(&self.rest_splats_buf, 0, &live, 0, copy_bytes);
            queue.submit(Some(enc.finish()));
        }
        self.live_splats_buf = live;
        self.motion_delta_buf = motion_delta;
        self.live_allocated = true;
        self.generation = next_generation();
    }

    /// Resolve the single contiguous base splat slice `(start_splat, count)` owned by `inst_idx`.
    /// Returns `None` if `inst_idx` has no base splats or spans non-contiguous interleaved runs.
    pub fn instance_splat_range(&self, inst_idx: u32) -> Option<(u32, u32)> {
        let mut range: Option<(u32, u32)> = None;
        for &(i, start, end) in &self.base_instance_runs {
            if i == inst_idx && end > start {
                match range {
                    None => range = Some((start, end)),
                    Some((rs, re)) if re == start => range = Some((rs, end)),
                    Some(_) => return None,
                }
            }
        }
        range.map(|(s, e)| (s, e - s))
    }

    /// Resolve the contiguous base splat slice `(start_splat, count)` owned by `inst_idx`, if any.
    pub fn base_instance_range(&self, inst_idx: u32) -> Option<(u32, u32)> {
        let mut first = u32::MAX;
        let mut last = 0u32;
        for &(i, start, end) in &self.base_instance_runs {
            if i == inst_idx && end > start {
                first = first.min(start);
                last = last.max(end);
            }
        }
        if first < last {
            Some((first, last - first))
        } else {
            None
        }
    }

    /// Clear all per-splat motion deltas in `motion_delta_buf` to zero (call on Stop or full reset).
    pub fn encode_clear_motion_deltas(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.live_allocated && self.motion_delta_buf.size() >= 16 {
            encoder.clear_buffer(&self.motion_delta_buf, 0, None);
        }
    }

    /// Clear motion deltas ONLY for base scene splats `[0..base_splat_count)`, preserving
    /// live overlay particle velocities and `w` trail colors written into `[base_splat_count..]`!
    pub fn encode_clear_base_motion_deltas(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.live_allocated && self.base_splat_count > 0 {
            let base_bytes = ((self.base_splat_count as u64) * 16).min(self.motion_delta_buf.size());
            if base_bytes >= 16 {
                encoder.clear_buffer(&self.motion_delta_buf, 0, Some(base_bytes));
            }
        }
    }

    /// Write per-splat motion deltas (`[prev_wp - cur_wp, bitcast(trail_rgb)]`) for the live overlay tail `[base_splat_count ..]`.
    pub fn write_overlay_motion_deltas(&self, queue: &wgpu::Queue, deltas: &[[f32; 4]]) {
        if !self.live_allocated || deltas.is_empty() {
            return;
        }
        let max_slots = (self.motion_delta_buf.size() / 16) as usize;
        let base_s = self.base_splat_count as usize;
        if base_s >= max_slots {
            return;
        }
        let n = deltas.len().min(max_slots - base_s);
        let off = (base_s as u64) * 16;
        write_buffer_chunked(queue, &self.motion_delta_buf, off, bytemuck::cast_slice(&deltas[..n]));
    }

    /// Approximate total GPU VRAM bytes currently owned by `GpuSplatPool` storage buffers.
    pub fn vram_bytes_estimate(&self) -> u64 {
        self.vram_breakdown().total_reserved_bytes
    }

    /// Detailed GPU VRAM breakdown across geometry, live, instances, clusters, projection, sorting, and sidebands.
    pub fn vram_breakdown(&self) -> PoolVramBreakdown {
        let geometry_reserved_bytes =
            self.rest_splats_buf.size() + self.splat_instance_ids_buf.size();
        let geometry_used_bytes = (self.splat_count as u64)
            * ((std::mem::size_of::<SplatGpu>() + std::mem::size_of::<u32>()) as u64);
        let live_reserved_bytes = self.live_splats_buf.size() + self.motion_delta_buf.size();
        let instance_reserved_bytes =
            self.instances_buf.size() + self.prev_instances_buf.size() + self.materials_buf.size();
        let instance_used_bytes = (self.instance_count as u64)
            * (2 * std::mem::size_of::<GpuInstance>() as u64)
            + (self.material_count as u64) * (std::mem::size_of::<MaterialGpu>() as u64);
        let cluster_reserved_bytes = self.clusters_buf.size()
            + self.instance_cull_descs_buf.size()
            + self.source_chunk_base_cids_buf.size();
        let cluster_used_bytes =
            (self.cluster_count as u64) * (std::mem::size_of::<SplatClusterGpu>() as u64);
        let projected_reserved_bytes = self.projected_buf.size();
        let sorting_reserved_bytes = self.sort_keys_buf.size() + self.sort_vals_buf.size();
        let sideband_reserved_bytes = self.sh_coeffs_buf.size()
            + self.sh_instance_meta_buf.size()
            + self.pbr_sideband_buf.size()
            + self.pbr_instance_meta_buf.size()
            + self.gstex_uv_buf.size()
            + self.gstex_instance_meta_buf.size();
        let compact_reserved_bytes = self.compact_splats_buf.size();
        let total_reserved_bytes = geometry_reserved_bytes
            + live_reserved_bytes
            + instance_reserved_bytes
            + cluster_reserved_bytes
            + projected_reserved_bytes
            + sorting_reserved_bytes
            + sideband_reserved_bytes
            + compact_reserved_bytes;
        PoolVramBreakdown {
            geometry_reserved_bytes,
            geometry_used_bytes,
            live_reserved_bytes,
            instance_reserved_bytes,
            instance_used_bytes,
            cluster_reserved_bytes,
            cluster_used_bytes,
            projected_reserved_bytes,
            sorting_reserved_bytes,
            sideband_reserved_bytes,
            compact_reserved_bytes,
            total_reserved_bytes,
        }
    }

    /// P2: True when `compact_splats_buf` is populated for all active splats and the pool is in
    /// static rest mode with no shader-animated or dynamic live splats.
    #[inline]
    pub fn compact_32b_ready(&self) -> bool {
        !self.use_live
            && !self.has_shader_anim_splats
            && self.splat_count > 0
            && self.compact_splat_count == self.splat_count
    }

    /// P2: Compress & upload a static `SplatGpu` slice into `compact_splats_buf` (32B/splat, 50% bandwidth).
    pub fn upload_compact_32b_from_rest(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
        splat_instance_ids: &[u32],
        instances: &[GpuInstance],
    ) {
        if splats.is_empty() {
            self.compact_splat_count = 0;
            return;
        }
        let needed = splats.len() as u32;
        if needed > self.compact_splat_cap {
            let cap = needed.next_power_of_two().max(64);
            self.compact_splats_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_compact_splats_32b"),
                size: (cap as u64) * (std::mem::size_of::<SplatCompact32B>() as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.compact_splat_cap = cap;
            self.generation = next_generation();
        }
        let mut packed: Vec<SplatCompact32B> = Vec::with_capacity(splats.len());
        for (i, s) in splats.iter().enumerate() {
            let inst_idx = splat_instance_ids.get(i).copied().unwrap_or(0) as usize;
            let oct12 = instances
                .get(inst_idx)
                .is_some_and(|inst| (inst.entity_id_flags[2] & INSTANCE_FLAG_OCT12_NORMALS) != 0);
            packed.push(SplatCompact32B::from_splat_gpu(s, oct12));
        }
        queue.write_buffer(&self.compact_splats_buf, 0, bytemuck::cast_slice(&packed));
        self.compact_splat_count = needed;
    }

    /// Switch whether the renderer reads `live_splats_buf` (Play mode) or `rest_splats_buf` (Edit mode).
    pub fn set_use_live(&mut self, use_live: bool) {
        if self.use_live != use_live {
            self.use_live = use_live;
            self.generation = next_generation();
        }
    }

    /// Upload full rest-state world-space splat slice with a single identity live instance
    /// (backwards-compatible entry point for tests and world-space callers).
    pub fn upload_rest(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
    ) -> SplatSliceHandle {
        let inst_ids = vec![0u32; splats.len()];
        let instances = [GpuInstance::identity_live(0)];
        self.upload_rest_instanced(device, queue, splats, &inst_ids, &instances)
    }

    /// Upload local-space or world-space splats along with per-splat instance indices and the GPU instance table.
    pub fn upload_rest_instanced(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
        splat_instance_ids: &[u32],
        instances: &[GpuInstance],
    ) -> SplatSliceHandle {
        debug_assert_eq!(splats.len(), splat_instance_ids.len());
        self.sh_splat_count = 0;

        let max_cap = Self::max_splat_capacity(device) as usize;
        let subsampled: Option<(Vec<SplatGpu>, Vec<u32>)> = if max_cap > 0 && splats.len() > max_cap {
            log::warn!(
                "Splat upload count {} exceeds device GpuSplatPool capacity {} — uniformly subsampling to fit GPU limits",
                splats.len(),
                max_cap
            );
            let total = splats.len();
            let mut sub_s = Vec::with_capacity(max_cap);
            let mut sub_ids = Vec::with_capacity(max_cap);
            for i in 0..max_cap {
                let src_idx = ((i as u64 * total as u64) / max_cap as u64) as usize;
                sub_s.push(splats[src_idx]);
                sub_ids.push(splat_instance_ids[src_idx]);
            }
            Some((sub_s, sub_ids))
        } else {
            None
        };
        let (splats, splat_instance_ids): (&[SplatGpu], &[u32]) = match &subsampled {
            Some((s, ids)) => (s.as_slice(), ids.as_slice()),
            None => (splats, splat_instance_ids),
        };

        let padded = Self::padded_for(splats.len());
        self.splat_count = splats.len() as u32;
        self.logical_splat_count = self.splat_count;
        self.base_splat_count = self.splat_count;
        self.padded_count = padded;
        self.instanced_geometry = false;
        self.unique_source_count = 0;
        self.unique_blas_clusters = 0;

        let reallocated = padded > self.capacity_padded || padded > self.projected_slot_capacity;
        if reallocated {
            let alloc_live = self.use_live || padded < LAZY_LIVE_SPLAT_THRESHOLD;
            let (rest, live, motion_delta, inst_ids, proj, keys, vals) =
                allocate_buffers(device, padded, alloc_live);
            self.rest_splats_buf = rest;
            self.live_splats_buf = live;
            self.motion_delta_buf = motion_delta;
            self.live_allocated = alloc_live;
            self.splat_instance_ids_buf = inst_ids;
            self.projected_buf = proj;
            self.sort_keys_buf = keys;
            self.sort_vals_buf = vals;
            self.capacity_padded = padded;
            self.projected_slot_capacity = padded;
            self.sort_slot_capacity = padded;
            self.generation = next_generation();
        }

        if !splats.is_empty() {
            let bytes = bytemuck::cast_slice(splats);
            write_buffer_chunked(queue, &self.rest_splats_buf, 0, bytes);
            write_buffer_chunked(
                queue,
                &self.splat_instance_ids_buf,
                0,
                bytemuck::cast_slice(splat_instance_ids),
            );
            if self.live_allocated && (!self.use_live || reallocated) {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pool_rest_to_live_init"),
                });
                enc.copy_buffer_to_buffer(
                    &self.rest_splats_buf,
                    0,
                    &self.live_splats_buf,
                    0,
                    bytes.len() as u64,
                );
                queue.submit(Some(enc.finish()));
            }
        }

        self.splat_instance_ids_cpu.clear();
        self.splat_instance_ids_cpu.extend_from_slice(splat_instance_ids);
        // Rebuild contiguous `(instance_idx, start, end)` runs for Static/Dynamic shadow separation.
        self.base_instance_runs.clear();
        if !splat_instance_ids.is_empty() {
            let mut cur_inst = splat_instance_ids[0];
            let mut run_start = 0u32;
            for (i, &iid) in splat_instance_ids.iter().enumerate().skip(1) {
                if iid != cur_inst {
                    self.base_instance_runs.push((cur_inst, run_start, i as u32));
                    cur_inst = iid;
                    run_start = i as u32;
                }
            }
            self.base_instance_runs
                .push((cur_inst, run_start, splat_instance_ids.len() as u32));
        }
        self.dynamic_shadow_instances.clear();
        self.dynamic_shadow_instances
            .resize(instances.len().max(1), false);
        self.upload_instances(device, queue, instances);
        let effective_insts = if instances.is_empty() {
            &[GpuInstance::identity_live(0)][..]
        } else {
            instances
        };
        queue.write_buffer(&self.prev_instances_buf, 0, bytemuck::cast_slice(effective_insts));
        self.base_instance_count = self.instance_count;
        self.splat_upload_count = self.splat_upload_count.saturating_add(1);
        self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);

        // Scan once on upload for bit-15 volumetric media splats, shader-animated splats & conservative world AABB
        let mut any_vol = false;
        let mut any_low_op = false;
        let mut any_shader_anim = false;
        let mut vmin = [f32::INFINITY; 3];
        let mut vmax = [f32::NEG_INFINITY; 3];
        let mut smin = [f32::INFINITY; 3];
        let mut smax = [f32::NEG_INFINITY; 3];
        self.vol_tagged_base_ranges.clear();
        self.vol_overlay_ranges.clear();
        let mut cur_vol_run: Option<(u32, u32)> = None;
        for (i, s) in splats.iter().enumerate() {
            let anim_mode = (s.anim_extra[3].to_bits() >> 24) & 0xFF;
            if anim_mode != 0 {
                any_shader_anim = true;
                if let Some(&iid) = splat_instance_ids.get(i) {
                    if let Some(slot) = self.dynamic_shadow_instances.get_mut(iid as usize) {
                        *slot = true;
                    }
                }
            }
            let mut wp = [s.pos_density[0], s.pos_density[1], s.pos_density[2]];
            let mut inst_vol = false;
            if let Some(&iid) = splat_instance_ids.get(i) {
                if let Some(inst) = self.instances_cpu.get(iid as usize) {
                    inst_vol = inst.is_volumetric_media();
                    if !inst.is_world_space_live() {
                        let m = inst.model;
                        let x = wp[0];
                        let y = wp[1];
                        let z = wp[2];
                        wp = [
                            m[0][0] * x + m[1][0] * y + m[2][0] * z + m[3][0],
                            m[0][1] * x + m[1][1] * y + m[2][1] * z + m[3][1],
                            m[0][2] * x + m[1][2] * y + m[2][2] * z + m[3][2],
                        ];
                    }
                }
            }
            for k in 0..3 {
                smin[k] = smin[k].min(wp[k]);
                smax[k] = smax[k].max(wp[k]);
            }
            let s_vol = s.is_volumetric_media();
            if !s_vol && s.pos_density[3] > 0.001 && s.pos_density[3] < 0.90 {
                any_low_op = true;
            }
            if s_vol {
                let idx_u32 = i as u32;
                match cur_vol_run {
                    Some((rs, re)) if re == idx_u32 => cur_vol_run = Some((rs, idx_u32 + 1)),
                    Some((rs, re)) => {
                        self.vol_tagged_base_ranges.push(rs..re);
                        cur_vol_run = Some((idx_u32, idx_u32 + 1));
                    }
                    None => cur_vol_run = Some((idx_u32, idx_u32 + 1)),
                }
            }
            if s_vol || inst_vol {
                any_vol = true;
                for k in 0..3 {
                    vmin[k] = vmin[k].min(wp[k]);
                    vmax[k] = vmax[k].max(wp[k]);
                }
            }
        }
        if let Some((rs, re)) = cur_vol_run {
            self.vol_tagged_base_ranges.push(rs..re);
        }
        self.has_vol_tagged_splats = any_vol;
        self.has_vol_overlay_splats = false;
        self.has_low_opacity_base_splats = any_low_op;
        self.has_low_opacity_overlay_splats = false;
        self.vol_overlay_bounds = None;
        self.has_shader_anim_splats = any_shader_anim;
        self.vol_tagged_bounds = if any_vol && vmin[0].is_finite() {
            Some((
                [vmin[0] - 0.5, vmin[1] - 0.5, vmin[2] - 0.5],
                [vmax[0] + 0.5, vmax[1] + 0.5, vmax[2] + 0.5],
            ))
        } else {
            None
        };
        self.scene_splat_bounds = if smin[0].is_finite() {
            Some((
                [smin[0] - 0.5, smin[1] - 0.5, smin[2] - 0.5],
                [smax[0] + 0.5, smax[1] + 0.5, smax[2] + 0.5],
            ))
        } else {
            None
        };

        // Build tight 256-splat GPU-Driven clusters along contiguous per-instance runs
        // plus per-run coarse AABB descriptors for two-level Instance -> Cluster culling.
        self.clusters_cpu.clear();
        self.instance_cluster_ranges.clear();
        self.instance_cluster_ranges
            .resize(self.instances_cpu.len(), (u32::MAX, 0));
        self.instance_cull_descs_cpu.clear();
        self.source_chunk_base_cids_cpu.clear();
        self.instanced_source_cull_slots.clear();
        let runs_len = self.base_instance_runs.len();
        self.instance_cull_descs_cpu.reserve(runs_len);
        for ri in 0..runs_len {
            let (inst_idx, run_start, run_end) = self.base_instance_runs[ri];
            let inst_dyn = self
                .dynamic_shadow_instances
                .get(inst_idx as usize)
                .copied()
                .unwrap_or(false);
            let inst_vol = self
                .instances_cpu
                .get(inst_idx as usize)
                .is_some_and(|ins| ins.is_volumetric_media());
            let c_start = self.clusters_cpu.len() as u32;
            build_clusters_for_run(
                splats,
                inst_idx,
                run_start,
                run_end,
                inst_dyn,
                inst_vol,
                &mut self.clusters_cpu,
            );
            let c_end = self.clusters_cpu.len() as u32;
            self.record_instance_cluster_range(inst_idx, c_start, c_end);
            if c_end > c_start {
                let mut bmin = [f32::INFINITY; 3];
                let mut bmax = [f32::NEG_INFINITY; 3];
                let mut max_scale = 1e-3f32;
                let mut any_vol = inst_vol;
                let mut any_dyn = inst_dyn;
                for c in &self.clusters_cpu[c_start as usize..c_end as usize] {
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(c.aabb_min[k]);
                        bmax[k] = bmax[k].max(c.aabb_max[k]);
                    }
                    max_scale = max_scale.max(c.max_scale);
                    if (c.flags() & CLUSTER_FLAG_HAS_VOL) != 0 {
                        any_vol = true;
                    }
                    if (c.flags() & CLUSTER_FLAG_DYNAMIC) != 0 {
                        any_dyn = true;
                    }
                }
                if !bmin[0].is_finite() {
                    bmin = [0.0; 3];
                    bmax = [0.0; 3];
                }
                let mut dflags = 0u32;
                if any_dyn {
                    dflags |= INST_CULL_FLAG_DYNAMIC;
                }
                if any_vol {
                    dflags |= INST_CULL_FLAG_HAS_VOL;
                }
                self.instance_cull_descs_cpu.push(InstanceCullDescGpu {
                    aabb_min: bmin,
                    max_scale,
                    aabb_max: bmax,
                    flags: dflags,
                    chunk_list_offset: c_start,
                    chunk_count: c_end - c_start,
                    inst_local_rank: 0,
                    instance_idx: inst_idx,
                    lod_min_thresh: 0.0,
                    lod_max_thresh: 1e30,
                    lod_fade_width: 0.0,
                    lod_meta: InstanceCullDescGpu::pack_lod_meta(0, 0, 0, 1.0),
                });
            }
        }
        self.cluster_count = self.clusters_cpu.len() as u32;
        self.base_cluster_count = self.cluster_count;
        self.ensure_cluster_and_sort_capacity(device);
        if !self.clusters_cpu.is_empty() {
            write_buffer_chunked(
                queue,
                &self.clusters_buf,
                0,
                bytemuck::cast_slice(&self.clusters_cpu),
            );
        }
        self.instance_cull_ready = !self.instance_cull_descs_cpu.is_empty();
        self.instance_cull_has_lod_or_hlod = false;
        if self.instance_cull_ready {
            self.ensure_instance_cull_buffers(device);
            write_buffer_chunked(
                queue,
                &self.instance_cull_descs_buf,
                0,
                bytemuck::cast_slice(&self.instance_cull_descs_cpu),
            );
        }
        self.instance_cull_dirty.store(false, Ordering::Release);
        self.clear_dirty_cluster_range();
        self.recompute_vol_caches();
        self.recompute_mpm_splat_ranges();

        SplatSliceHandle {
            offset: 0,
            count: self.splat_count,
            generation: self.generation,
        }
    }

    /// Upload sideband quantized SH1-3 buffers (`sh_splat_count == 0` skips any GPU write/realloc).
    pub fn upload_sh_sideband(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        coeffs_u32: &[u32],
        instance_meta: &[ShInstanceMetaGpu],
        sh_splat_count: u32,
    ) {
        self.sh_splat_count = sh_splat_count;
        if sh_splat_count == 0 || coeffs_u32.is_empty() || instance_meta.is_empty() {
            return;
        }
        let needed_words = (coeffs_u32.len() as u32).max(1);
        let mut realloc = false;
        if needed_words > self.sh_coeffs_word_cap {
            let cap = needed_words.next_power_of_two().max(64);
            self.sh_coeffs_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_sh_coeffs"),
                size: (cap as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.sh_coeffs_word_cap = cap;
            realloc = true;
        }
        let needed_meta = (instance_meta.len() as u32).max(1);
        if needed_meta > self.sh_meta_cap {
            let cap = needed_meta.next_power_of_two().max(16);
            self.sh_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_sh_instance_meta"),
                size: (cap as u64) * std::mem::size_of::<ShInstanceMetaGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.sh_meta_cap = cap;
            realloc = true;
        }
        if realloc {
            self.generation = next_generation();
        }
        queue.write_buffer(&self.sh_coeffs_buf, 0, bytemuck::cast_slice(coeffs_u32));
        queue.write_buffer(
            &self.sh_instance_meta_buf,
            0,
            bytemuck::cast_slice(instance_meta),
        );
    }

    /// P0: Upload sideband continuous per-splat PBR buffers (`pbr_splat_count == 0` skips any GPU write/realloc).
    /// Expands multi-instance sparse PBR streams to 1:1 physical `raw_splats` indexing (`0u` = `!VALID` for non-PBR splats)
    /// so `project_splats*.wgsl` fuses per-splat `(roughness, metallic, ao)` directly in-register with zero extra pass!
    pub fn upload_pbr_sideband(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pbr_u32: &[u32],
        instance_meta: &[PbrInstanceMetaGpu],
        pbr_splat_count: u32,
    ) {
        self.pbr_sideband_count = pbr_splat_count;
        if pbr_splat_count == 0 || pbr_u32.is_empty() || instance_meta.is_empty() {
            return;
        }
        let is_direct_1to1 = instance_meta.iter().all(|m| {
            if (m.flags & 1) == 0 || m.splat_count == 0 {
                false
            } else {
                m.base_splat == m.word_offset
            }
        }) && instance_meta
            .iter()
            .filter(|m| (m.flags & 1) != 0 && m.splat_count > 0)
            .map(|m| m.base_splat.saturating_add(m.splat_count) as usize)
            .max()
            .unwrap_or(0)
            <= pbr_u32.len();

        let expanded_storage: Option<Vec<u32>> = if is_direct_1to1 {
            None
        } else {
            let max_end = instance_meta
                .iter()
                .filter(|m| (m.flags & 1) != 0 && m.splat_count > 0)
                .map(|m| m.base_splat.saturating_add(m.splat_count) as usize)
                .max()
                .unwrap_or(0)
                .max(self.splat_count as usize);
            let mut aligned = vec![0u32; max_end.max(1)];
            for m in instance_meta {
                if (m.flags & 1) == 0 || m.splat_count == 0 {
                    continue;
                }
                let src_start = m.word_offset as usize;
                let count = m.splat_count as usize;
                let dst_start = m.base_splat as usize;
                if src_start < pbr_u32.len() && dst_start < aligned.len() {
                    let avail = count
                        .min(pbr_u32.len() - src_start)
                        .min(aligned.len() - dst_start);
                    aligned[dst_start..dst_start + avail]
                        .copy_from_slice(&pbr_u32[src_start..src_start + avail]);
                }
            }
            Some(aligned)
        };
        let upload_words: &[u32] = expanded_storage.as_deref().unwrap_or(pbr_u32);

        let needed_words = (upload_words.len() as u32).max(1);
        let mut realloc = false;
        if needed_words > self.pbr_word_cap {
            let cap = needed_words.next_power_of_two().max(64);
            self.pbr_sideband_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_pbr_sideband"),
                size: (cap as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.pbr_word_cap = cap;
            realloc = true;
        }
        let needed_meta = (instance_meta.len() as u32).max(1);
        if needed_meta > self.pbr_meta_cap {
            let cap = needed_meta.next_power_of_two().max(16);
            self.pbr_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_pbr_instance_meta"),
                size: (cap as u64) * std::mem::size_of::<PbrInstanceMetaGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.pbr_meta_cap = cap;
            realloc = true;
        }
        if realloc {
            self.generation = next_generation();
        }
        queue.write_buffer(&self.pbr_sideband_buf, 0, bytemuck::cast_slice(upload_words));
        queue.write_buffer(
            &self.pbr_instance_meta_buf,
            0,
            bytemuck::cast_slice(instance_meta),
        );
    }

    /// P0: Initialize streaming PBR sideband buffer with capacity `total_splat_cap` (1-to-1 with pool splat index).
    /// Zero-initializes all slots (`VALID=0`) so non-PBR streamed instances remain untouched.
    pub fn init_streaming_pbr_sideband(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        total_splat_cap: u32,
        initial_pbr_words: &[u32],
        instance_meta: &[PbrInstanceMetaGpu],
    ) {
        if total_splat_cap == 0 || instance_meta.is_empty() {
            self.pbr_sideband_count = 0;
            return;
        }
        let cap = total_splat_cap.next_power_of_two().max(64);
        self.pbr_sideband_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_pbr_sideband"),
            size: (cap as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.pbr_word_cap = cap;

        let needed_meta = (instance_meta.len() as u32).max(1);
        if needed_meta > self.pbr_meta_cap {
            let mcap = needed_meta.next_power_of_two().max(16);
            self.pbr_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_pbr_instance_meta"),
                size: (mcap as u64) * std::mem::size_of::<PbrInstanceMetaGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.pbr_meta_cap = mcap;
        }
        self.generation = next_generation();
        if !initial_pbr_words.is_empty() {
            queue.write_buffer(
                &self.pbr_sideband_buf,
                0,
                bytemuck::cast_slice(initial_pbr_words),
            );
        }
        queue.write_buffer(
            &self.pbr_instance_meta_buf,
            0,
            bytemuck::cast_slice(instance_meta),
        );
        self.pbr_sideband_count = (initial_pbr_words.len() as u32).max(1);
    }

    /// P0: Write a streamed fine-LOD page's PBR sideband words at `dst_splat_offset`.
    pub fn write_streamed_pbr_slice(
        &mut self,
        queue: &wgpu::Queue,
        dst_splat_offset: u32,
        pbr_words: &[u32],
    ) {
        if pbr_words.is_empty() || self.pbr_sideband_count == 0 {
            return;
        }
        let end_word = dst_splat_offset.saturating_add(pbr_words.len() as u32);
        if end_word > self.pbr_word_cap {
            return;
        }
        queue.write_buffer(
            &self.pbr_sideband_buf,
            (dst_splat_offset as u64) * 4,
            bytemuck::cast_slice(pbr_words),
        );
        self.pbr_sideband_count = self.pbr_sideband_count.max(end_word);
    }

    /// P1: Upload GStex per-splat UV sideband + mipmapped Albedo/Normal/ORM 2D texture arrays.
    /// Zero GPU allocation when `gstex_splat_count == 0` or `layers.is_empty()`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_gstex_sideband(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uvs: &[SplatGstexUvGpu],
        instance_meta: &[GstexInstanceMetaGpu],
        atlas_dim: u32,
        layers: &[GstexMaterialLayer],
        gstex_splat_count: u32,
    ) {
        self.gstex_splat_count = gstex_splat_count;
        if gstex_splat_count == 0
            || uvs.is_empty()
            || instance_meta.is_empty()
            || atlas_dim == 0
            || layers.is_empty()
        {
            self.gstex_splat_count = 0;
            return;
        }
        let needed_uvs = (uvs.len() as u32).max(1);
        let mut realloc = false;
        if needed_uvs > self.gstex_uv_cap {
            let cap = needed_uvs.next_power_of_two().max(64);
            self.gstex_uv_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_gstex_uv"),
                size: (cap as u64) * std::mem::size_of::<SplatGstexUvGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.gstex_uv_cap = cap;
            realloc = true;
        }
        let needed_meta = (instance_meta.len() as u32).max(1);
        if needed_meta > self.gstex_meta_cap {
            let cap = needed_meta.next_power_of_two().max(16);
            self.gstex_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_gstex_instance_meta"),
                size: (cap as u64) * std::mem::size_of::<GstexInstanceMetaGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.gstex_meta_cap = cap;
            realloc = true;
        }
        queue.write_buffer(&self.gstex_uv_buf, 0, bytemuck::cast_slice(uvs));
        queue.write_buffer(
            &self.gstex_instance_meta_buf,
            0,
            bytemuck::cast_slice(instance_meta),
        );
        self.upload_gstex_texture_arrays(device, queue, atlas_dim, layers);
        let _ = realloc;
        self.generation = next_generation();
    }

    /// P1: Initialize streaming GStex UV sideband buffer (1-to-1 with pool splat index) + texture arrays.
    #[allow(clippy::too_many_arguments)]
    pub fn init_streaming_gstex_sideband(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        total_splat_cap: u32,
        initial_uvs: &[SplatGstexUvGpu],
        instance_meta: &[GstexInstanceMetaGpu],
        atlas_dim: u32,
        layers: &[GstexMaterialLayer],
    ) {
        if total_splat_cap == 0 || instance_meta.is_empty() || atlas_dim == 0 || layers.is_empty() {
            self.gstex_splat_count = 0;
            return;
        }
        let cap = total_splat_cap.next_power_of_two().max(64);
        self.gstex_uv_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_gstex_uv"),
            size: (cap as u64) * std::mem::size_of::<SplatGstexUvGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.gstex_uv_cap = cap;

        let needed_meta = (instance_meta.len() as u32).max(1);
        if needed_meta > self.gstex_meta_cap {
            let mcap = needed_meta.next_power_of_two().max(16);
            self.gstex_instance_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_gstex_instance_meta"),
                size: (mcap as u64) * std::mem::size_of::<GstexInstanceMetaGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.gstex_meta_cap = mcap;
        }
        if !initial_uvs.is_empty() {
            queue.write_buffer(&self.gstex_uv_buf, 0, bytemuck::cast_slice(initial_uvs));
        }
        queue.write_buffer(
            &self.gstex_instance_meta_buf,
            0,
            bytemuck::cast_slice(instance_meta),
        );
        self.upload_gstex_texture_arrays(device, queue, atlas_dim, layers);
        self.gstex_splat_count = (initial_uvs.len() as u32).max(1);
        self.generation = next_generation();
    }

    /// P1: Write a streamed fine-LOD page's GStex UV records at `dst_splat_offset`.
    pub fn write_streamed_gstex_slice(
        &mut self,
        queue: &wgpu::Queue,
        dst_splat_offset: u32,
        uvs: &[SplatGstexUvGpu],
    ) {
        if uvs.is_empty() || self.gstex_splat_count == 0 {
            return;
        }
        let end = dst_splat_offset.saturating_add(uvs.len() as u32);
        if end > self.gstex_uv_cap {
            return;
        }
        let stride = std::mem::size_of::<SplatGstexUvGpu>() as u64;
        queue.write_buffer(
            &self.gstex_uv_buf,
            (dst_splat_offset as u64) * stride,
            bytemuck::cast_slice(uvs),
        );
        self.gstex_splat_count = self.gstex_splat_count.max(end);
    }

    fn upload_gstex_texture_arrays(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas_dim: u32,
        layers: &[GstexMaterialLayer],
    ) {
        let dim = atlas_dim.clamp(64, 1024).next_power_of_two().min(1024);
        let layer_count = (layers.len() as u32).min(128).max(1);
        let mips = (32 - dim.leading_zeros()).max(1);

        let make_arr = |label: &str, format: wgpu::TextureFormat| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: dim,
                    height: dim,
                    depth_or_array_layers: layer_count,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            (tex, view)
        };

        let (alb_tex, alb_view) = make_arr("gstex_albedo_arr", wgpu::TextureFormat::Rgba8UnormSrgb);
        let (nrm_tex, nrm_view) = make_arr("gstex_normal_arr", wgpu::TextureFormat::Rgba8Unorm);
        let (orm_tex, orm_view) = make_arr("gstex_orm_arr", wgpu::TextureFormat::Rgba8Unorm);

        let expected_len = (dim as usize) * (dim as usize) * 4;
        let neutral_alb = vec![255u8; expected_len];
        let mut neutral_nrm = vec![0u8; expected_len];
        for px in neutral_nrm.chunks_exact_mut(4) {
            px[0] = 128;
            px[1] = 128;
            px[2] = 255;
            px[3] = 128;
        }
        let mut neutral_orm = vec![255u8; expected_len];
        for px in neutral_orm.chunks_exact_mut(4) {
            px[0] = 128; // rough 0.5
            px[1] = 0;   // metal 0.0
            px[2] = 255; // ao 1.0
            px[3] = 255;
        }

        for (li, layer) in layers.iter().take(layer_count as usize).enumerate() {
            let alb_src = if layer.albedo_srgba.len() == expected_len {
                layer.albedo_srgba.as_slice()
            } else {
                neutral_alb.as_slice()
            };
            let nrm_src = if layer.normal_rgba.len() == expected_len {
                layer.normal_rgba.as_slice()
            } else {
                neutral_nrm.as_slice()
            };
            let orm_src = if layer.orm_rgba.len() == expected_len {
                layer.orm_rgba.as_slice()
            } else {
                neutral_orm.as_slice()
            };
            upload_gstex_layer_mips(queue, &alb_tex, li as u32, dim, mips, alb_src, GstexMipKind::SrgbAlbedo);
            upload_gstex_layer_mips(queue, &nrm_tex, li as u32, dim, mips, nrm_src, GstexMipKind::Normal);
            upload_gstex_layer_mips(queue, &orm_tex, li as u32, dim, mips, orm_src, GstexMipKind::LinearOrm);
        }

        self._gstex_albedo_tex = alb_tex;
        self.gstex_albedo_view = alb_view;
        self._gstex_normal_tex = nrm_tex;
        self.gstex_normal_view = nrm_view;
        self._gstex_orm_tex = orm_tex;
        self.gstex_orm_view = orm_view;
        self.gstex_atlas_dim = dim;
        self.gstex_layer_count = layer_count;
        self.gstex_atlas_gen = self.gstex_atlas_gen.wrapping_add(1);
    }

    /// Upload the full GPU instance table (reallocating only if instance count exceeds capacity).
    pub fn upload_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[GpuInstance],
    ) {
        let fallback = [GpuInstance::identity_live(0)];
        let effective: &[GpuInstance] = if instances.is_empty() {
            &fallback
        } else {
            instances
        };
        let needed = effective.len() as u32;
        if needed > self.instance_capacity {
            let new_cap = needed.next_power_of_two().max(INITIAL_INSTANCE_CAPACITY);
            self.instances_buf = allocate_instances_buffer(device, new_cap);
            self.prev_instances_buf = allocate_instances_buffer(device, new_cap);
            // Seed newly allocated prev_instances_buf from existing CPU transforms (falling back to effective for new slots).
            let mut prev_seed = effective.to_vec();
            let copy_len = self.instances_cpu.len().min(prev_seed.len());
            prev_seed[..copy_len].copy_from_slice(&self.instances_cpu[..copy_len]);
            queue.write_buffer(&self.prev_instances_buf, 0, bytemuck::cast_slice(&prev_seed));
            self.instance_capacity = new_cap;
            self.generation = next_generation();
        }
        self.instance_count = needed;
        queue.write_buffer(&self.instances_buf, 0, bytemuck::cast_slice(effective));
        self.instances_cpu.clear();
        self.instances_cpu.extend_from_slice(effective);
        if self.dynamic_shadow_instances.len() < effective.len() {
            self.dynamic_shadow_instances.resize(effective.len(), false);
        }
        if self.instance_cluster_ranges.len() < effective.len() {
            self.instance_cluster_ranges
                .resize(effective.len(), (u32::MAX, 0));
        }
        self.instance_write_count = self.instance_write_count.saturating_add(1);
        self.base_instance_write_count = self.base_instance_write_count.saturating_add(1);
        self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
        self.recompute_vol_caches();
    }

    /// O(1) single-instance GPU update (96 bytes): zero CPU re-bake, zero splat buffer re-upload!
    pub fn update_single_instance(
        &mut self,
        queue: &wgpu::Queue,
        instance_idx: u32,
        instance: GpuInstance,
    ) -> bool {
        let idx = instance_idx as usize;
        if idx >= self.instances_cpu.len() {
            return false;
        }
        let old = self.instances_cpu[idx];
        let changed = bytemuck::bytes_of(&old) != bytemuck::bytes_of(&instance);
        let vol_relevant_changed = changed
            && (old.is_active() != instance.is_active()
                || old.is_volumetric_media() != instance.is_volumetric_media()
                || old.material_id() != instance.material_id()
                || ((old.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT)
                    != (instance.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT)));
        self.instances_cpu[idx] = instance;
        let offset = (idx as u64) * std::mem::size_of::<GpuInstance>() as u64;
        queue.write_buffer(&self.instances_buf, offset, bytemuck::bytes_of(&instance));
        self.instance_write_count = self.instance_write_count.saturating_add(1);
        if changed {
            if idx < self.base_instance_count as usize {
                self.base_instance_write_count = self.base_instance_write_count.saturating_add(1);
            }
            if vol_relevant_changed {
                self.recompute_vol_caches();
            }
            // Instances excluded from BOTH shadows and GI (e.g. rotating celestial/sky backdrops)
            // never affect ShadowBvh, Surfel GI, or World RC when moved — skip shadow/GI invalidation!
            let mask_exempt = INSTANCE_FLAG_NO_SHADOW | INSTANCE_FLAG_NO_GI;
            let shadow_gi_exempt = (old.entity_id_flags[2] & mask_exempt) == mask_exempt
                && (instance.entity_id_flags[2] & mask_exempt) == mask_exempt;
            if !shadow_gi_exempt {
                if self.use_live {
                    // In Play mode, promote moving props to dynamic shadow overlay once so subsequent
                    // frames never rebake the static architecture shadow map!
                    self.mark_instance_dynamic_shadow(instance_idx);
                } else {
                    self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
                }
            }
        }
        true
    }

    /// Upload the full GPU material table (`MaterialGpu[]`, 64B/entry).
    pub fn upload_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &[MaterialGpu],
    ) {
        let fallback = [MaterialGpu::default()];
        let effective: &[MaterialGpu] = if materials.is_empty() {
            &fallback
        } else {
            materials
        };
        let needed = effective.len() as u32;
        if needed > self.material_capacity {
            let new_cap = needed.next_power_of_two().max(INITIAL_MATERIAL_CAPACITY);
            self.materials_buf = allocate_materials_buffer(device, new_cap);
            self.material_capacity = new_cap;
            self.generation = next_generation();
        }
        self.material_count = needed;
        self.base_material_count = needed;
        queue.write_buffer(&self.materials_buf, 0, bytemuck::cast_slice(effective));
        self.materials_cpu.clear();
        self.materials_cpu.extend_from_slice(effective);
        self.material_write_count = self.material_write_count.saturating_add(1);
        self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
        self.recompute_vol_caches();
    }

    /// O(1) single-material GPU update (64 bytes): zero CPU re-bake, zero splat buffer re-upload!
    /// Only bumps `static_shadow_ver` when shadow-relevant fields change (shading model volumetric
    /// toggle, `override_meta`, shadow flags, or `opacity`/`footprint` while `override_meta` is active).
    pub fn update_material_slot(
        &mut self,
        queue: &wgpu::Queue,
        slot: u32,
        material: MaterialGpu,
    ) -> bool {
        let idx = slot as usize;
        if idx >= self.materials_cpu.len() {
            return false;
        }
        let old = self.materials_cpu[idx];
        let old_override_meta = ((old.packed_ext[2] >> 16) & 1) != 0;
        let new_override_meta = ((material.packed_ext[2] >> 16) & 1) != 0;
        let old_is_vol = old.is_volumetric_media();
        let new_is_vol = material.is_volumetric_media();
        let shadow_relevant_changed = old_is_vol != new_is_vol
            || old_override_meta != new_override_meta
            || ((old.packed_ext[1] >> 24) != (material.packed_ext[1] >> 24))
            || ((old_override_meta || new_override_meta)
                && (old.base_color_opacity[3].to_bits() != material.base_color_opacity[3].to_bits()
                    || ((old.packed_ext[1] >> 16) & 0x7) != ((material.packed_ext[1] >> 16) & 0x7)));
        self.materials_cpu[idx] = material;
        let offset = (idx as u64) * std::mem::size_of::<MaterialGpu>() as u64;
        queue.write_buffer(&self.materials_buf, offset, bytemuck::bytes_of(&material));
        self.material_write_count = self.material_write_count.saturating_add(1);
        if shadow_relevant_changed {
            self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
        }
        if old_is_vol != new_is_vol {
            self.recompute_vol_caches();
        }
        true
    }

    /// Partial GPU slice upload into `rest_splats_buf` (and `live_splats_buf` when in Edit mode),
    /// enabling O(entity_splats) 60 FPS live viewport Splat Paint brush preview with ZERO full re-bake!
    pub fn write_rest_splats_slice(
        &self,
        queue: &wgpu::Queue,
        start_idx: usize,
        splats: &[SplatGpu],
    ) -> bool {
        if splats.is_empty() {
            return false;
        }
        let end = start_idx.saturating_add(splats.len());
        if end > self.splat_count as usize {
            return false;
        }
        let byte_offset = (start_idx as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let bytes = bytemuck::cast_slice(splats);
        queue.write_buffer(&self.rest_splats_buf, byte_offset, bytes);
        if !self.use_live && self.live_allocated {
            queue.write_buffer(&self.live_splats_buf, byte_offset, bytes);
        }
        true
    }

    /// Partial GPU slice upload directly into `live_splats_buf` during Play mode,
    /// enabling O(entity_splats) Tier-3 persistent Contact Marks & runtime decals without full scene rebuild!
    pub fn write_live_splats_slice(
        &self,
        queue: &wgpu::Queue,
        start_idx: usize,
        splats: &[SplatGpu],
    ) -> bool {
        if splats.is_empty() || !self.live_allocated {
            return false;
        }
        let end = start_idx.saturating_add(splats.len());
        if end > self.base_splat_count as usize {
            return false;
        }
        let byte_offset = (start_idx as u64) * std::mem::size_of::<SplatGpu>() as u64;
        queue.write_buffer(&self.live_splats_buf, byte_offset, bytemuck::cast_slice(splats));
        true
    }

    /// Bounded per-frame incremental patch into active splats (`MAX_CPU_SPLAT_PATCH_PER_FRAME = 16,384`),
    /// returning the actual patched count. Rejects out-of-bounds slices cleanly.
    pub fn patch_splat_slice(
        &mut self,
        queue: &wgpu::Queue,
        offset: u32,
        splats: &[SplatGpu],
    ) -> Result<usize, String> {
        if splats.is_empty() {
            return Ok(0);
        }
        let count = splats.len().min(MAX_CPU_SPLAT_PATCH_PER_FRAME);
        let start = offset as usize;
        let end = start.saturating_add(count);
        if end > self.splat_count as usize {
            return Err(format!(
                "patch_splat_slice range [{start}..{end}) exceeds pool splat_count ({})",
                self.splat_count
            ));
        }
        let byte_offset = (start as u64) * (std::mem::size_of::<SplatGpu>() as u64);
        let bytes = bytemuck::cast_slice(&splats[..count]);
        if self.use_live && self.live_allocated {
            queue.write_buffer(&self.live_splats_buf, byte_offset, bytes);
        } else {
            queue.write_buffer(&self.rest_splats_buf, byte_offset, bytes);
            if self.live_allocated {
                queue.write_buffer(&self.live_splats_buf, byte_offset, bytes);
            }
        }
        self.splat_upload_count = self.splat_upload_count.saturating_add(1);
        let mut dmin = u32::MAX;
        let mut dmax = 0u32;
        let p_start = start as u32;
        let p_end = end as u32;
        for (cid, c) in self.clusters_cpu.iter_mut().enumerate() {
            let c_end = c.first_splat + c.count();
            if c.first_splat < p_end && c_end > p_start && (c.flags() & CLUSTER_FLAG_DYNAMIC) == 0 {
                c.set_flag(CLUSTER_FLAG_DYNAMIC);
                dmin = dmin.min(cid as u32);
                dmax = dmax.max(cid as u32 + 1);
            }
        }
        if dmin < dmax {
            self.mark_dirty_cluster_range(dmin, dmax);
        }
        Ok(count)
    }

    /// Surgical in-place GPU patch for an entire base entity splat slice (e.g. wildfire-carved
    /// `DestructibleVoxelComp` in Play mode), updating BOTH `rest_splats_buf` (so `chemistry_surface.wgsl`
    /// reads fresh exposed-face colors & zeroed tail slots) and `live_splats_buf` (when allocated)
    /// with ZERO full-world rebuild and ZERO MPM reset! Recomputes only `inst_idx`'s clusters in O(k)
    /// and promotes `inst_idx` to dynamic shadows once.
    pub fn patch_instance_splats_in_place(
        &mut self,
        queue: &wgpu::Queue,
        inst_idx: u32,
        offset: u32,
        splats: &[SplatGpu],
    ) -> Result<usize, String> {
        if splats.is_empty() {
            return Ok(0);
        }
        let start = offset as usize;
        let end = start.saturating_add(splats.len());
        if end > self.base_splat_count as usize {
            return Err(format!(
                "patch_instance_splats_in_place range [{start}..{end}) exceeds base_splat_count ({})",
                self.base_splat_count
            ));
        }
        let byte_offset = (start as u64) * (std::mem::size_of::<SplatGpu>() as u64);
        let bytes = bytemuck::cast_slice(splats);
        write_buffer_chunked(queue, &self.rest_splats_buf, byte_offset, bytes);
        if self.live_allocated {
            write_buffer_chunked(queue, &self.live_splats_buf, byte_offset, bytes);
        }
        self.splat_upload_count = self.splat_upload_count.saturating_add(1);

        // Promote to dynamic shadow overlay once (so subsequent burns never rebake static shadows).
        self.mark_instance_dynamic_shadow(inst_idx);

        // Refresh only `inst_idx`'s cluster bounds/opacity in O(entity_splats) so shifted splats
        // stay accurately bounded for GPU frustum culling and empty zeroed tail clusters cull out.
        let inst_vol = self
            .instances_cpu
            .get(inst_idx as usize)
            .is_some_and(|ins| ins.is_volumetric_media());
        if let Some(&(c_start, c_end)) = self.instance_cluster_ranges.get(inst_idx as usize) {
            if c_start < c_end {
                let lo = (c_start as usize).min(self.clusters_cpu.len());
                let hi = (c_end as usize).min(self.clusters_cpu.len());
                let mut dmin = u32::MAX;
                let mut dmax = 0u32;
                let p_start = offset;
                let p_end = offset.saturating_add(splats.len() as u32);
                for cid in lo..hi {
                    let c = &mut self.clusters_cpu[cid];
                    if c.instance_idx != inst_idx {
                        continue;
                    }
                    let c_cnt = c.count();
                    let c_lo = c.first_splat;
                    let c_hi = c_lo.saturating_add(c_cnt);
                    if c_lo >= p_start && c_hi <= p_end && c_cnt > 0 {
                        let s_lo = (c_lo - p_start) as usize;
                        let s_hi = (c_hi - p_start) as usize;
                        let preserve_flags = c.flags()
                            & (CLUSTER_FLAG_DYNAMIC
                                | CLUSTER_FLAG_SUBDIVIDED
                                | CLUSTER_FLAG_BOUNDARY_ORDERED);
                        let mut aabb_min = [f32::INFINITY; 3];
                        let mut aabb_max = [f32::NEG_INFINITY; 3];
                        let mut max_scale = 0.0f32;
                        let mut max_opacity = 0.0f32;
                        let mut any_vol = inst_vol;
                        let mut all_opaque = !inst_vol;
                        for s in &splats[s_lo..s_hi] {
                            let op = s.pos_density[3].clamp(0.0, 1.0);
                            let trace = (s.cov0_color[0] + s.cov1_kind[0] + s.cov1_kind[2]).max(0.0);
                            // Skip zeroed tail-padding slots so they don't stretch the cluster AABB to origin.
                            if op <= 0.0 && trace <= 0.0 {
                                all_opaque = false;
                                continue;
                            }
                            let p = [s.pos_density[0], s.pos_density[1], s.pos_density[2]];
                            let s_rad = trace.sqrt();
                            let inflate = (3.0 * s_rad).max(1e-3);
                            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                                for k in 0..3 {
                                    aabb_min[k] = aabb_min[k].min(p[k] - inflate);
                                    aabb_max[k] = aabb_max[k].max(p[k] + inflate);
                                }
                            }
                            max_scale = max_scale.max(s_rad);
                            max_opacity = max_opacity.max(op);
                            if op < 0.90 {
                                all_opaque = false;
                                if op > 0.001 {
                                    self.has_low_opacity_base_splats = true;
                                }
                            }
                            if s.is_volumetric_media() {
                                any_vol = true;
                                all_opaque = false;
                            }
                        }
                        if !aabb_min[0].is_finite() {
                            aabb_min = [0.0; 3];
                            aabb_max = [0.0; 3];
                        }
                        let own_sphere = SplatClusterGpu::own_sphere(aabb_min, aabb_max);
                        let prev_lod = c.lod_level();
                        let prev_hlod = c.hlod_tier();
                        let prev_err = c.lod_error_packed;
                        let mut flags = preserve_flags | CLUSTER_FLAG_DYNAMIC;
                        if any_vol {
                            flags |= CLUSTER_FLAG_HAS_VOL;
                        }
                        if all_opaque {
                            flags |= CLUSTER_FLAG_OPAQUE_ONLY;
                        }
                        let max_op_u8 = (max_opacity * 255.0).round().clamp(0.0, 255.0) as u32;
                        *c = SplatClusterGpu {
                            aabb_min,
                            max_scale,
                            aabb_max,
                            instance_idx: inst_idx,
                            first_splat: c_lo,
                            count_opacity_flags: SplatClusterGpu::pack_meta_ex(
                                c_cnt,
                                max_op_u8,
                                flags,
                                prev_lod,
                                prev_hlod,
                            ),
                            lod_error_packed: prev_err,
                            lod_budget: c_cnt as f32,
                            parent_sphere: own_sphere,
                        };
                        dmin = dmin.min(cid as u32);
                        dmax = dmax.max(cid as u32 + 1);
                    }
                }
                if dmin < dmax {
                    self.mark_dirty_cluster_range(dmin, dmax);
                }
            }
        }
        Ok(splats.len())
    }

    /// GPU-side zero-stall copy from `rest_splats_buf` into `live_splats_buf` on Play / Reset.
    /// Copies only `[0..base_splat_count]` so any dynamic Play-mode VFX overlay tail is preserved.
    pub fn copy_rest_to_live(&self, encoder: &mut wgpu::CommandEncoder) {
        if !self.live_allocated {
            return;
        }
        let byte_len = (self.base_splat_count as u64) * std::mem::size_of::<SplatGpu>() as u64;
        if byte_len > 0 {
            encoder.copy_buffer_to_buffer(
                &self.rest_splats_buf,
                0,
                &self.live_splats_buf,
                0,
                byte_len,
            );
        }
    }

    /// M5: Pre-allocate `GpuSplatPool` for an `SPXG v2` coarse-first streaming asset and upload ONLY
    /// its coarse root chunks (`[0..coarse_splats.len())`) for instant Time-To-First-Frame (TTFF).
    /// Keeps `live_splats_buf` lazily unallocated until Play/MPM/Skinning activates.
    #[allow(clippy::too_many_arguments)]
    pub fn init_streaming_coarse_pool(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        total_splat_capacity: u32,
        total_cluster_capacity: u32,
        coarse_splats: &[SplatGpu],
        coarse_chunk_sizes: &[u16],
        instances: &[GpuInstance],
        materials: &[MaterialGpu],
        boundary_ordered: bool,
    ) {
        self.init_streaming_coarse_pool_multi(
            device,
            queue,
            total_splat_capacity,
            total_cluster_capacity,
            coarse_splats,
            &vec![0u32; coarse_splats.len()],
            &coarse_chunk_sizes.iter().map(|&sz| (0u32, sz)).collect::<Vec<_>>(),
            instances,
            materials,
            None,
            boundary_ordered,
        );
    }

    /// M5: Multi-entity `SPXG v2` coarse-first streaming pool initializer (supports 1..N entities such
    /// as Bistro's single asset or Sponza's 5 assets). Pre-allocates all storage buffers once for the
    /// full LOD hierarchy capacity (keeping `live_splats_buf` lazily unallocated -> saving 271 MB VRAM
    /// on Bistro / 251 MB on Sponza!), uploads ONLY coarse root chunks for instant TTFF, and locks
    /// full-scene world bounds immediately from Frame 0.
    #[allow(clippy::too_many_arguments)]
    pub fn init_streaming_coarse_pool_multi(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        total_splat_capacity: u32,
        total_cluster_capacity: u32,
        coarse_splats: &[SplatGpu],
        coarse_splat_inst_ids: &[u32],
        coarse_chunk_specs: &[(u32, u16)],
        instances: &[GpuInstance],
        materials: &[MaterialGpu],
        scene_bounds: Option<([f32; 3], [f32; 3])>,
        boundary_ordered: bool,
    ) {
        debug_assert_eq!(coarse_splats.len(), coarse_splat_inst_ids.len());
        let max_cap = Self::max_splat_capacity(device);
        let cap_target = total_splat_capacity
            .max(total_cluster_capacity.saturating_mul(CLUSTER_SIZE))
            .max(coarse_splats.len() as u32)
            .min(if max_cap > 0 { max_cap } else { u32::MAX });
        let padded_cap = Self::padded_for(cap_target as usize);
        let alloc_live = self.use_live || padded_cap < LAZY_LIVE_SPLAT_THRESHOLD;

        self.instanced_geometry = false;
        self.unique_source_count = 0;
        self.unique_blas_clusters = 0;
        if padded_cap > self.capacity_padded
            || padded_cap > self.projected_slot_capacity
            || self.live_allocated != alloc_live
        {
            let (rest, live, motion_delta, inst_ids, proj, keys, vals) =
                allocate_buffers(device, padded_cap, alloc_live);
            self.rest_splats_buf = rest;
            self.live_splats_buf = live;
            self.motion_delta_buf = motion_delta;
            self.live_allocated = alloc_live;
            self.splat_instance_ids_buf = inst_ids;
            self.projected_buf = proj;
            self.sort_keys_buf = keys;
            self.sort_vals_buf = vals;
            self.capacity_padded = padded_cap;
            self.projected_slot_capacity = padded_cap;
            self.sort_slot_capacity = padded_cap;
            self.generation = next_generation();
        }

        self.sh_splat_count = 0;
        let init_len = coarse_splats.len().min(self.capacity_padded as usize);
        let coarse_slice = &coarse_splats[..init_len];
        let inst_ids = &coarse_splat_inst_ids[..init_len];
        if !coarse_slice.is_empty() {
            let bytes = bytemuck::cast_slice(coarse_slice);
            write_buffer_chunked(queue, &self.rest_splats_buf, 0, bytes);
            write_buffer_chunked(
                queue,
                &self.splat_instance_ids_buf,
                0,
                bytemuck::cast_slice(inst_ids),
            );
            if self.live_allocated {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pool_streaming_coarse_live_copy"),
                });
                enc.copy_buffer_to_buffer(
                    &self.rest_splats_buf,
                    0,
                    &self.live_splats_buf,
                    0,
                    bytes.len() as u64,
                );
                queue.submit(Some(enc.finish()));
            }
        }

        self.splat_count = init_len as u32;
        self.logical_splat_count = init_len as u32;
        self.base_splat_count = init_len as u32;
        self.padded_count = Self::padded_for(init_len);
        self.splat_instance_ids_cpu.clear();
        self.splat_instance_ids_cpu.extend_from_slice(inst_ids);
        self.base_instance_runs.clear();
        if !inst_ids.is_empty() {
            let mut cur_inst = inst_ids[0];
            let mut run_start = 0u32;
            for (i, &iid) in inst_ids.iter().enumerate().skip(1) {
                if iid != cur_inst {
                    self.base_instance_runs.push((cur_inst, run_start, i as u32));
                    cur_inst = iid;
                    run_start = i as u32;
                }
            }
            self.base_instance_runs.push((cur_inst, run_start, inst_ids.len() as u32));
        }
        self.dynamic_shadow_instances.clear();
        self.dynamic_shadow_instances.resize(instances.len().max(1), false);
        self.upload_instances(device, queue, instances);
        let eff_insts = if instances.is_empty() {
            &[GpuInstance::identity_live(0)][..]
        } else {
            instances
        };
        queue.write_buffer(&self.prev_instances_buf, 0, bytemuck::cast_slice(eff_insts));
        self.base_instance_count = self.instance_count;
        if !materials.is_empty() {
            self.upload_materials(device, queue, materials);
            self.base_material_count = self.material_count;
        }
        self.has_vol_tagged_splats = false;
        self.has_vol_overlay_splats = false;
        self.has_low_opacity_base_splats = false;
        self.has_low_opacity_overlay_splats = false;
        self.vol_tagged_bounds = None;
        self.vol_overlay_bounds = None;
        self.vol_tagged_base_ranges.clear();
        self.vol_overlay_ranges.clear();
        self.has_shader_anim_splats = false;
        self.scene_splat_bounds = scene_bounds;

        self.clusters_cpu.clear();
        self.instance_cluster_ranges.clear();
        self.instance_cluster_ranges
            .resize(self.instances_cpu.len(), (u32::MAX, 0));
        self.instance_cull_descs_cpu.clear();
        self.source_chunk_base_cids_cpu.clear();
        self.instanced_source_cull_slots.clear();
        self.instance_cull_ready = false;
        self.instance_cull_has_lod_or_hlod = false;
        self.instance_cull_dirty.store(false, Ordering::Release);
        let mut off = 0usize;
        for &(inst_idx, csz) in coarse_chunk_specs {
            let len = (csz as usize).min(init_len.saturating_sub(off));
            if len == 0 {
                break;
            }
            let prev_len = self.clusters_cpu.len();
            let inst_vol = self
                .instances_cpu
                .get(inst_idx as usize)
                .is_some_and(|ins| ins.is_volumetric_media());
            build_clusters_for_slice(
                &coarse_slice[off..off + len],
                inst_idx,
                off as u32,
                false,
                inst_vol,
                &mut self.clusters_cpu,
            );
            if boundary_ordered {
                for c in &mut self.clusters_cpu[prev_len..] {
                    c.set_flag(CLUSTER_FLAG_BOUNDARY_ORDERED);
                }
            }
            let new_len = self.clusters_cpu.len() as u32;
            self.record_instance_cluster_range(inst_idx, prev_len as u32, new_len);
            off += len;
        }
        self.cluster_count = self.clusters_cpu.len() as u32;
        self.base_cluster_count = self.cluster_count;
        let want_cluster_cap = total_cluster_capacity.max(self.cluster_count).max(64);
        if want_cluster_cap > self.cluster_capacity {
            self.cluster_capacity = want_cluster_cap.next_power_of_two();
            self.clusters_buf = allocate_clusters_buffer(device, self.cluster_capacity);
            self.generation = next_generation();
        }
        if !self.clusters_cpu.is_empty() {
            write_buffer_chunked(
                queue,
                &self.clusters_buf,
                0,
                bytemuck::cast_slice(&self.clusters_cpu),
            );
        }
        self.clear_dirty_cluster_range();
        self.recompute_vol_caches();
        self.recompute_mpm_splat_ranges();
        self.splat_upload_count = self.splat_upload_count.saturating_add(1);
        self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
    }

    /// Batch-stamp monotonic LOD/HLOD metadata (`lod_level`, `hlod_tier`, `CLUSTER_FLAG_TREE_LOD`,
    /// `self_error`, `parent_error`, `parent_sphere`) onto existing clusters in `clusters_cpu` and
    /// upload coalesced contiguous ranges to `clusters_buf`.
    pub fn stamp_cluster_lod_metadata(
        &mut self,
        queue: &wgpu::Queue,
        updates: &[(u32, u8, u8, bool, f32, f32, [f32; 4])],
    ) {
        if updates.is_empty() {
            return;
        }
        let mut dirty_cids: Vec<usize> = Vec::with_capacity(updates.len());
        for &(cid, lod_level, hlod_tier, is_tree_lod, self_err, parent_err, parent_sph) in updates {
            let idx = cid as usize;
            if let Some(c) = self.clusters_cpu.get_mut(idx) {
                c.set_lod_meta(lod_level, hlod_tier, is_tree_lod, self_err, parent_err, parent_sph);
                dirty_cids.push(idx);
            }
        }
        if dirty_cids.is_empty() {
            return;
        }
        dirty_cids.sort_unstable();
        dirty_cids.dedup();
        let stride = std::mem::size_of::<SplatClusterGpu>() as u64;
        let mut i = 0usize;
        while i < dirty_cids.len() {
            let start = dirty_cids[i];
            let mut end = start + 1;
            i += 1;
            while i < dirty_cids.len() && dirty_cids[i] <= end + 64 {
                end = dirty_cids[i] + 1;
                i += 1;
            }
            write_buffer_chunked(
                queue,
                &self.clusters_buf,
                (start as u64) * stride,
                bytemuck::cast_slice(&self.clusters_cpu[start..end]),
            );
        }
    }

    /// GPU-Driven Instanced SPXG v2 streaming initialization:
    /// - Uploads each unique source asset's coarse splats ONCE into `rest_splats_buf` (`phys_splat_capacity`).
    /// - Sizes `projected_buf` / `sort_keys_buf` / `sort_vals_buf` to `visible_slot_capacity` (decoupled from
    ///   physical geometry size and bounded safely for 100..10,000 instances!).
    /// - Emits logical `SplatClusterGpu` entries per `(source_chunk, referencing_instance)` sharing `first_splat`
    ///   and dense `blas_cluster_id` (`CLUSTER_FLAG_SHARED_BLAS`).
    /// Returns per-source `Vec<u32>` mapping each coarse `local_chunk_idx` -> base GPU cluster index
    /// (with `source.instance_refs.len()` contiguous cluster entries per local chunk!).
    #[allow(clippy::too_many_arguments)]
    pub fn init_streaming_coarse_pool_instanced(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        phys_splat_capacity: u32,
        logical_cluster_capacity: u32,
        visible_slot_capacity: u32,
        coarse_splats: &[SplatGpu],
        coarse_splat_inst_ids: &[u32],
        sources: &[InstancedCoarseSourceSpec<'_>],
        instances: &[GpuInstance],
        materials: &[MaterialGpu],
        scene_bounds: Option<([f32; 3], [f32; 3])>,
    ) -> Vec<Vec<u32>> {
        debug_assert_eq!(coarse_splats.len(), coarse_splat_inst_ids.len());
        let max_cap = Self::max_splat_capacity(device);
        let max_cap_eff = if max_cap > 0 { max_cap } else { u32::MAX };

        let phys_target = phys_splat_capacity
            .max(coarse_splats.len() as u32)
            .min(max_cap_eff);
        let phys_padded = Self::padded_for(phys_target as usize);

        let proj_max = max_cap_eff.min(MAX_INSTANCED_PROJECTED_SLOTS);
        let proj_target = visible_slot_capacity
            .max(phys_padded)
            .min(proj_max);
        let proj_padded = Self::padded_for(proj_target as usize);

        // Keep live buffer lazy when instanced unless already in Play mode (saves VRAM even on small unique sources).
        let alloc_live = self.use_live;

        if phys_padded != self.capacity_padded
            || proj_padded != self.projected_slot_capacity
            || self.live_allocated != alloc_live
        {
            let (rest, live, motion_delta, inst_ids, proj, keys, vals) =
                allocate_buffers_split(device, phys_padded, proj_padded, alloc_live);
            self.rest_splats_buf = rest;
            self.live_splats_buf = live;
            self.motion_delta_buf = motion_delta;
            self.live_allocated = alloc_live;
            self.splat_instance_ids_buf = inst_ids;
            self.projected_buf = proj;
            self.sort_keys_buf = keys;
            self.sort_vals_buf = vals;
            self.capacity_padded = phys_padded;
            self.projected_slot_capacity = proj_padded;
            self.sort_slot_capacity = proj_padded;
            self.generation = next_generation();
        }

        self.instanced_geometry = true;
        self.unique_source_count = sources.len() as u32;
        self.unique_blas_clusters = 0;
        self.sh_splat_count = 0;

        let init_len = coarse_splats.len().min(self.capacity_padded as usize);
        let coarse_slice = &coarse_splats[..init_len];
        let inst_ids = &coarse_splat_inst_ids[..init_len];
        if !coarse_slice.is_empty() {
            let bytes = bytemuck::cast_slice(coarse_slice);
            write_buffer_chunked(queue, &self.rest_splats_buf, 0, bytes);
            write_buffer_chunked(
                queue,
                &self.splat_instance_ids_buf,
                0,
                bytemuck::cast_slice(inst_ids),
            );
            if self.live_allocated {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pool_streaming_instanced_live_copy"),
                });
                enc.copy_buffer_to_buffer(
                    &self.rest_splats_buf,
                    0,
                    &self.live_splats_buf,
                    0,
                    bytes.len() as u64,
                );
                queue.submit(Some(enc.finish()));
            }
        }

        self.splat_count = init_len as u32;
        self.base_splat_count = init_len as u32;
        self.padded_count = Self::padded_for(init_len);
        self.splat_instance_ids_cpu.clear();
        self.splat_instance_ids_cpu.extend_from_slice(inst_ids);
        self.base_instance_runs.clear();
        if !inst_ids.is_empty() {
            let mut cur_inst = inst_ids[0];
            let mut run_start = 0u32;
            for (i, &iid) in inst_ids.iter().enumerate().skip(1) {
                if iid != cur_inst {
                    self.base_instance_runs.push((cur_inst, run_start, i as u32));
                    cur_inst = iid;
                    run_start = i as u32;
                }
            }
            self.base_instance_runs.push((cur_inst, run_start, inst_ids.len() as u32));
        }

        self.dynamic_shadow_instances.clear();
        self.dynamic_shadow_instances.resize(instances.len().max(1), false);
        self.upload_instances(device, queue, instances);
        let eff_insts = if instances.is_empty() {
            &[GpuInstance::identity_live(0)][..]
        } else {
            instances
        };
        queue.write_buffer(&self.prev_instances_buf, 0, bytemuck::cast_slice(eff_insts));
        self.base_instance_count = self.instance_count;
        if !materials.is_empty() {
            self.upload_materials(device, queue, materials);
            self.base_material_count = self.material_count;
        }
        self.has_vol_tagged_splats = false;
        self.has_vol_overlay_splats = false;
        self.has_low_opacity_base_splats = false;
        self.has_low_opacity_overlay_splats = false;
        self.vol_tagged_bounds = None;
        self.vol_overlay_bounds = None;
        self.vol_tagged_base_ranges.clear();
        self.vol_overlay_ranges.clear();
        self.has_shader_anim_splats = false;
        self.scene_splat_bounds = scene_bounds;

        self.clusters_cpu.clear();
        self.clusters_cpu.reserve(logical_cluster_capacity as usize);
        self.instance_cluster_ranges.clear();
        self.instance_cluster_ranges
            .resize(self.instances_cpu.len(), (u32::MAX, 0));
        self.instance_cull_descs_cpu.clear();
        self.instance_cull_descs_cpu.reserve(instances.len());
        self.source_chunk_base_cids_cpu.clear();
        let total_src_cid_slots: usize = sources
            .iter()
            .map(|s| (s.total_chunks as usize).max(s.chunk_sizes.len()).max(1))
            .sum();
        self.source_chunk_base_cids_cpu
            .reserve(total_src_cid_slots);
        self.instanced_source_cull_slots.clear();
        self.instanced_source_cull_slots.reserve(sources.len());

        let mut logical_coarse_splats = 0u32;
        let mut source_chunk_bases: Vec<Vec<u32>> = Vec::with_capacity(sources.len());

        for src in sources {
            let cid_offset = self.source_chunk_base_cids_cpu.len() as u32;
            let slot_cap = src.total_chunks.max(src.chunk_sizes.len() as u32).max(1);
            self.source_chunk_base_cids_cpu
                .resize(cid_offset as usize + slot_cap as usize, u32::MAX);
            let mut active_count = 0u32;
            let (mut src_min, mut src_max) = if src.source_bounds.0.iter().all(|v| v.is_finite())
                && src.source_bounds.1.iter().all(|v| v.is_finite())
            {
                src.source_bounds
            } else {
                ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3])
            };
            let mut src_max_scale = 1e-3f32;

            let mut bases = Vec::with_capacity(src.chunk_sizes.len());
            let mut local_off = src.splat_offset as usize;
            let base_flags = if src.boundary_ordered {
                CLUSTER_FLAG_BOUNDARY_ORDERED | CLUSTER_FLAG_SHARED_BLAS
            } else {
                CLUSTER_FLAG_SHARED_BLAS
            };
            for (ci, &csz) in src.chunk_sizes.iter().enumerate() {
                let len = (csz as usize).min(init_len.saturating_sub(local_off));
                if len == 0 {
                    bases.push(u32::MAX);
                    continue;
                }
                let sub_slice = &coarse_slice[local_off..local_off + len];
                let (aabb_min, aabb_max) = src
                    .chunk_bounds
                    .get(ci)
                    .copied()
                    .filter(|(lo, hi)| {
                        lo.iter().all(|v| v.is_finite()) && hi.iter().all(|v| v.is_finite())
                    })
                    .unwrap_or_else(|| {
                        let mut bmin = [f32::INFINITY; 3];
                        let mut bmax = [f32::NEG_INFINITY; 3];
                        for sp in sub_slice {
                            let r = sp.cov0_color[0]
                                .max(sp.cov1_kind[0])
                                .max(sp.cov1_kind[2])
                                .max(0.0)
                                .sqrt()
                                * 3.0;
                            for k in 0..3 {
                                bmin[k] = bmin[k].min(sp.pos_density[k] - r);
                                bmax[k] = bmax[k].max(sp.pos_density[k] + r);
                            }
                        }
                        if bmin[0].is_finite() { (bmin, bmax) } else { ([0.0; 3], [0.0; 3]) }
                    });
                let mut max_scale = 1e-3f32;
                for sp in sub_slice {
                    let s_rad = sp.cov0_color[0]
                        .max(sp.cov1_kind[0])
                        .max(sp.cov1_kind[2])
                        .max(0.0)
                        .sqrt();
                    max_scale = max_scale.max(s_rad);
                }
                for k in 0..3 {
                    src_min[k] = src_min[k].min(aabb_min[k]);
                    src_max[k] = src_max[k].max(aabb_max[k]);
                }
                src_max_scale = src_max_scale.max(max_scale);

                let canonical_blas = self.unique_blas_clusters;
                self.unique_blas_clusters = self.unique_blas_clusters.saturating_add(1);
                let base_gpu_cid = self.clusters_cpu.len() as u32;
                bases.push(base_gpu_cid);
                if active_count < slot_cap {
                    self.source_chunk_base_cids_cpu[(cid_offset + active_count) as usize] =
                        base_gpu_cid;
                    active_count += 1;
                }

                for iref in src.instance_refs {
                    let blas_id = if iref.share_blas {
                        canonical_blas
                    } else {
                        let b = self.unique_blas_clusters;
                        self.unique_blas_clusters = self.unique_blas_clusters.saturating_add(1);
                        b
                    };
                    let inst_vol = self
                        .instances_cpu
                        .get(iref.instance_idx as usize)
                        .is_some_and(|ins| ins.is_volumetric_media());
                    let flags = if inst_vol {
                        base_flags | CLUSTER_FLAG_HAS_VOL
                    } else {
                        base_flags
                    };
                    let cid = self.clusters_cpu.len() as u32;
                    let own_sphere = SplatClusterGpu::own_sphere(aabb_min, aabb_max);
                    self.clusters_cpu.push(SplatClusterGpu {
                        aabb_min,
                        max_scale,
                        aabb_max,
                        instance_idx: iref.instance_idx,
                        first_splat: local_off as u32,
                        count_opacity_flags: SplatClusterGpu::pack_meta(len as u32, 255, flags),
                        lod_error_packed: LOD_ERROR_PACKED_LEAF_ROOT,
                        lod_budget: f32::from_bits(blas_id),
                        parent_sphere: own_sphere,
                    });
                    self.record_instance_cluster_range(iref.instance_idx, cid, cid + 1);
                    logical_coarse_splats = logical_coarse_splats.saturating_add(len as u32);
                }
                local_off += len;
            }
            if !src_min[0].is_finite() {
                src_min = [0.0; 3];
                src_max = [0.0; 3];
            }
            let desc_start = self.instance_cull_descs_cpu.len() as u32;
            for (rank, iref) in src.instance_refs.iter().enumerate() {
                let inst_vol = self
                    .instances_cpu
                    .get(iref.instance_idx as usize)
                    .is_some_and(|ins| ins.is_volumetric_media());
                let mut dflags = INST_CULL_FLAG_CID_LIST;
                if inst_vol {
                    dflags |= INST_CULL_FLAG_HAS_VOL;
                }
                self.instance_cull_descs_cpu.push(InstanceCullDescGpu {
                    aabb_min: src_min,
                    max_scale: src_max_scale,
                    aabb_max: src_max,
                    flags: dflags,
                    chunk_list_offset: cid_offset,
                    chunk_count: active_count,
                    inst_local_rank: rank as u32,
                    instance_idx: iref.instance_idx,
                    lod_min_thresh: 0.0,
                    lod_max_thresh: 1e30,
                    lod_fade_width: 0.0,
                    lod_meta: InstanceCullDescGpu::pack_lod_meta(0, 0, 0, 1.0),
                });
            }
            let desc_end = self.instance_cull_descs_cpu.len() as u32;
            self.instanced_source_cull_slots.push(InstancedSourceCullSlot {
                cid_offset,
                capacity: slot_cap,
                active_count,
                desc_start,
                desc_end,
                aabb_min: src_min,
                aabb_max: src_max,
                max_scale: src_max_scale,
            });
            source_chunk_bases.push(bases);
        }

        self.logical_splat_count = logical_coarse_splats;
        self.cluster_count = self.clusters_cpu.len() as u32;
        self.base_cluster_count = self.cluster_count;
        let want_cluster_cap = logical_cluster_capacity.max(self.cluster_count).max(64);
        if want_cluster_cap > self.cluster_capacity {
            self.cluster_capacity = want_cluster_cap.next_power_of_two();
            self.clusters_buf = allocate_clusters_buffer(device, self.cluster_capacity);
            self.generation = next_generation();
        }
        if !self.clusters_cpu.is_empty() {
            write_buffer_chunked(
                queue,
                &self.clusters_buf,
                0,
                bytemuck::cast_slice(&self.clusters_cpu),
            );
        }
        self.instance_cull_ready = !self.instance_cull_descs_cpu.is_empty();
        self.instance_cull_has_lod_or_hlod = false;
        if self.instance_cull_ready {
            self.ensure_instance_cull_buffers(device);
            write_buffer_chunked(
                queue,
                &self.instance_cull_descs_buf,
                0,
                bytemuck::cast_slice(&self.instance_cull_descs_cpu),
            );
            if !self.source_chunk_base_cids_cpu.is_empty() {
                write_buffer_chunked(
                    queue,
                    &self.source_chunk_base_cids_buf,
                    0,
                    bytemuck::cast_slice(&self.source_chunk_base_cids_cpu),
                );
            }
        }
        self.instance_cull_dirty.store(false, Ordering::Release);
        self.clear_dirty_cluster_range();
        self.recompute_vol_caches();
        self.recompute_mpm_splat_ranges();
        self.splat_upload_count = self.splat_upload_count.saturating_add(1);
        self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
        source_chunk_bases
    }

    /// GPU-Driven Instanced SPXG v2 incremental page upload:
    /// Uploads `splats` ONCE into `rest_splats_buf`, emits `instance_refs.len()` contiguous
    /// `SplatClusterGpu` entries per new chunk sharing `first_splat` and canonical `blas_id`,
    /// and atomically marks every subdivided parent range `[p_base .. p_base + ref_count)` as `SUBDIVIDED`.
    /// Returns `(added_physical_splats, new_chunk_base_cids)`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_streamed_chunks_instanced(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source_index: usize,
        splats: &[SplatGpu],
        chunk_sizes: &[u16],
        chunk_bounds: &[([f32; 3], [f32; 3])],
        instance_refs: &[InstancedSourceRef],
        subdivided_parent_base_cids: &[u32],
        boundary_ordered: bool,
    ) -> (usize, Vec<u32>) {
        if instance_refs.is_empty() {
            return (0, Vec::new());
        }
        let base_s = self.base_splat_count as usize;
        let avail = (self.capacity_padded as usize).saturating_sub(base_s);
        let add_n = splats.len().min(avail);
        if add_n == 0 {
            return (0, Vec::new());
        }

        let canonical_inst = instance_refs[0].instance_idx;
        let slice = &splats[..add_n];
        let splat_byte_off = (base_s as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let id_byte_off = (base_s as u64) * std::mem::size_of::<u32>() as u64;

        self.splat_instance_ids_cpu.truncate(base_s);
        self.splat_instance_ids_cpu.resize(base_s + add_n, canonical_inst);
        let inst_ids_slice = &self.splat_instance_ids_cpu[base_s..base_s + add_n];

        write_buffer_chunked(queue, &self.rest_splats_buf, splat_byte_off, bytemuck::cast_slice(slice));
        write_buffer_chunked(
            queue,
            &self.splat_instance_ids_buf,
            id_byte_off,
            bytemuck::cast_slice(inst_ids_slice),
        );
        if self.live_allocated {
            write_buffer_chunked(
                queue,
                &self.live_splats_buf,
                splat_byte_off,
                bytemuck::cast_slice(slice),
            );
        }

        let new_base_end = (base_s + add_n) as u32;
        if let Some(last) = self.base_instance_runs.last_mut() {
            if last.0 == canonical_inst && last.2 == base_s as u32 {
                last.2 = new_base_end;
            } else {
                self.base_instance_runs
                    .push((canonical_inst, base_s as u32, new_base_end));
            }
        } else {
            self.base_instance_runs
                .push((canonical_inst, base_s as u32, new_base_end));
        }
        self.base_splat_count = new_base_end;
        self.splat_count = self.splat_count.max(self.base_splat_count);
        self.padded_count = Self::padded_for(self.splat_count as usize);

        let first_new_cluster = self.clusters_cpu.len();
        let ref_count = instance_refs.len();
        self.clusters_cpu.reserve(chunk_sizes.len() * ref_count);
        let base_flags = if boundary_ordered {
            CLUSTER_FLAG_BOUNDARY_ORDERED | CLUSTER_FLAG_SHARED_BLAS
        } else {
            CLUSTER_FLAG_SHARED_BLAS
        };

        let mut new_chunk_bases = Vec::with_capacity(chunk_sizes.len());
        let mut off = 0usize;
        for (ci, &csz) in chunk_sizes.iter().enumerate() {
            let len = (csz as usize).min(add_n.saturating_sub(off));
            if len == 0 {
                new_chunk_bases.push(u32::MAX);
                continue;
            }
            let (aabb_min, aabb_max) = chunk_bounds
                .get(ci)
                .copied()
                .filter(|(lo, hi)| {
                    lo.iter().all(|v| v.is_finite()) && hi.iter().all(|v| v.is_finite())
                })
                .unwrap_or(([0.0; 3], [0.0; 3]));
            let mut max_scale = 1e-3f32;
            for sp in &slice[off..off + len] {
                let s_rad = sp.cov0_color[0]
                    .max(sp.cov1_kind[0])
                    .max(sp.cov1_kind[2])
                    .max(0.0)
                    .sqrt();
                max_scale = max_scale.max(s_rad);
            }

            let canonical_blas = self.unique_blas_clusters;
            self.unique_blas_clusters = self.unique_blas_clusters.saturating_add(1);
            let base_gpu_cid = self.clusters_cpu.len() as u32;
            new_chunk_bases.push(base_gpu_cid);

            for iref in instance_refs {
                let blas_id = if iref.share_blas {
                    canonical_blas
                } else {
                    let b = self.unique_blas_clusters;
                    self.unique_blas_clusters = self.unique_blas_clusters.saturating_add(1);
                    b
                };
                let inst_vol = self
                    .instances_cpu
                    .get(iref.instance_idx as usize)
                    .is_some_and(|ins| ins.is_volumetric_media());
                let flags = if inst_vol {
                    base_flags | CLUSTER_FLAG_HAS_VOL
                } else {
                    base_flags
                };
                let cid = self.clusters_cpu.len() as u32;
                let own_sphere = SplatClusterGpu::own_sphere(aabb_min, aabb_max);
                self.clusters_cpu.push(SplatClusterGpu {
                    aabb_min,
                    max_scale,
                    aabb_max,
                    instance_idx: iref.instance_idx,
                    first_splat: (base_s + off) as u32,
                    count_opacity_flags: SplatClusterGpu::pack_meta(len as u32, 255, flags),
                    lod_error_packed: LOD_ERROR_PACKED_LEAF_ROOT,
                    lod_budget: f32::from_bits(blas_id),
                    parent_sphere: own_sphere,
                });
                self.record_instance_cluster_range(iref.instance_idx, cid, cid + 1);
                self.logical_splat_count = self.logical_splat_count.saturating_add(len as u32);
            }
            off += len;
        }

        // Atomically mark all subdivided parent ranges `[p_base .. p_base + ref_count)` as SUBDIVIDED
        // and retire the unique physical parent splat range in `splat_instance_ids_cpu`.
        let mut dirty_parent_ranges: Vec<(usize, usize)> =
            Vec::with_capacity(subdivided_parent_base_cids.len());
        let mut retired_splat_ranges: Vec<(usize, usize)> =
            Vec::with_capacity(subdivided_parent_base_cids.len());
        for &p_base in subdivided_parent_base_cids {
            if p_base == u32::MAX {
                continue;
            }
            let r0 = p_base as usize;
            let r1 = (r0 + ref_count).min(self.clusters_cpu.len());
            if r0 < r1 {
                let s0 = self.clusters_cpu[r0].first_splat as usize;
                let s1 = s0
                    .saturating_add(self.clusters_cpu[r0].count() as usize)
                    .min(self.splat_instance_ids_cpu.len());
                if s0 < s1 {
                    self.splat_instance_ids_cpu[s0..s1].fill(u32::MAX);
                    retired_splat_ranges.push((s0, s1));
                }
                for p in &mut self.clusters_cpu[r0..r1] {
                    p.set_flag(CLUSTER_FLAG_SUBDIVIDED);
                }
                dirty_parent_ranges.push((r0, r1));
            }
        }
        if !retired_splat_ranges.is_empty() {
            retired_splat_ranges.sort_unstable_by_key(|&(s0, _)| s0);
            let mut i = 0usize;
            while i < retired_splat_ranges.len() {
                let run_start = retired_splat_ranges[i].0;
                let mut run_end = retired_splat_ranges[i].1;
                i += 1;
                while i < retired_splat_ranges.len() && retired_splat_ranges[i].0 <= run_end + 1024 {
                    run_end = run_end.max(retired_splat_ranges[i].1);
                    i += 1;
                }
                let id_off = (run_start as u64) * std::mem::size_of::<u32>() as u64;
                write_buffer_chunked(
                    queue,
                    &self.splat_instance_ids_buf,
                    id_off,
                    bytemuck::cast_slice(&self.splat_instance_ids_cpu[run_start..run_end]),
                );
            }
        }

        self.cluster_count = self.clusters_cpu.len() as u32;
        self.base_cluster_count = self.cluster_count;
        let prev_cluster_cap = self.cluster_capacity;
        self.ensure_cluster_and_sort_capacity(device);

        if self.cluster_capacity != prev_cluster_cap {
            if !self.clusters_cpu.is_empty() {
                write_buffer_chunked(
                    queue,
                    &self.clusters_buf,
                    0,
                    bytemuck::cast_slice(&self.clusters_cpu),
                );
            }
        } else {
            if !dirty_parent_ranges.is_empty() {
                dirty_parent_ranges.sort_unstable_by_key(|&(r0, _)| r0);
                let mut i = 0usize;
                while i < dirty_parent_ranges.len() {
                    let run_start = dirty_parent_ranges[i].0;
                    let mut run_end = dirty_parent_ranges[i].1;
                    i += 1;
                    while i < dirty_parent_ranges.len() && dirty_parent_ranges[i].0 <= run_end + 64 {
                        run_end = run_end.max(dirty_parent_ranges[i].1);
                        i += 1;
                    }
                    let c_off = (run_start as u64) * std::mem::size_of::<SplatClusterGpu>() as u64;
                    write_buffer_chunked(
                        queue,
                        &self.clusters_buf,
                        c_off,
                        bytemuck::cast_slice(&self.clusters_cpu[run_start..run_end]),
                    );
                }
            }
            if first_new_cluster < self.clusters_cpu.len() {
                let c_off = (first_new_cluster as u64) * std::mem::size_of::<SplatClusterGpu>() as u64;
                write_buffer_chunked(
                    queue,
                    &self.clusters_buf,
                    c_off,
                    bytemuck::cast_slice(&self.clusters_cpu[first_new_cluster..]),
                );
            }
        }
        self.clear_dirty_cluster_range();
        // Update two-level instance cull chunk directory: swap-remove SUBDIVIDED parent chunks
        // and append active fine chunks so GPU culling skips dead parent clusters completely!
        if self.instance_cull_ready {
            if let Some(slot) = self.instanced_source_cull_slots.get_mut(source_index) {
                let base_off = slot.cid_offset as usize;
                let cap = slot.capacity as usize;
                let mut active = slot.active_count as usize;
                let prev_active = active;
                // 1. Swap-remove non-tree subdivided parent base CIDs from this source's active list.
                //    Tree-LOD parents (`CLUSTER_FLAG_TREE_LOD`) stay in the source chunk directory so
                //    `cluster_cull_indirect.wgsl` can run lock-free per-viewport Cluster-Tree Cut!
                for &p_base in subdivided_parent_base_cids {
                    if p_base == u32::MAX {
                        continue;
                    }
                    let keep_for_tree_lod = self
                        .clusters_cpu
                        .get(p_base as usize)
                        .is_some_and(|c| (c.flags() & CLUSTER_FLAG_TREE_LOD) != 0);
                    if keep_for_tree_lod {
                        continue;
                    }
                    if let Some(pos) = self.source_chunk_base_cids_cpu[base_off..base_off + active]
                        .iter()
                        .position(|&v| v == p_base)
                    {
                        active -= 1;
                        self.source_chunk_base_cids_cpu[base_off + pos] =
                            self.source_chunk_base_cids_cpu[base_off + active];
                        self.source_chunk_base_cids_cpu[base_off + active] = u32::MAX;
                    }
                }
                // 2. Append newly streamed active chunk base CIDs and expand source union AABB/max_scale.
                let mut overflowed = false;
                for &new_base in &new_chunk_bases {
                    if new_base == u32::MAX {
                        continue;
                    }
                    if let Some(c0) = self.clusters_cpu.get(new_base as usize) {
                        for k in 0..3 {
                            slot.aabb_min[k] = slot.aabb_min[k].min(c0.aabb_min[k]);
                            slot.aabb_max[k] = slot.aabb_max[k].max(c0.aabb_max[k]);
                        }
                        slot.max_scale = slot.max_scale.max(c0.max_scale);
                    }
                    if active < cap {
                        self.source_chunk_base_cids_cpu[base_off + active] = new_base;
                        active += 1;
                    } else {
                        overflowed = true;
                    }
                }
                if overflowed {
                    // Safety valve if a malformed file exceeds header total_chunks: disable 2-level cleanly.
                    self.instance_cull_ready = false;
        self.instance_cull_has_lod_or_hlod = false;
                } else {
                    slot.active_count = active as u32;
                    let touched_len = active.max(prev_active);
                    if touched_len > 0 {
                        write_buffer_chunked(
                            queue,
                            &self.source_chunk_base_cids_buf,
                            (base_off as u64) * 4,
                            bytemuck::cast_slice(
                                &self.source_chunk_base_cids_cpu[base_off..base_off + touched_len],
                            ),
                        );
                    }
                    let d0 = slot.desc_start as usize;
                    let d1 = (slot.desc_end as usize).min(self.instance_cull_descs_cpu.len());
                    if d0 < d1 {
                        let smin = slot.aabb_min;
                        let smax = slot.aabb_max;
                        let smax_s = slot.max_scale;
                        let ac = slot.active_count;
                        for d in &mut self.instance_cull_descs_cpu[d0..d1] {
                            d.aabb_min = smin;
                            d.aabb_max = smax;
                            d.max_scale = smax_s;
                            d.chunk_count = ac;
                        }
                        let d_off = (d0 as u64) * std::mem::size_of::<InstanceCullDescGpu>() as u64;
                        write_buffer_chunked(
                            queue,
                            &self.instance_cull_descs_buf,
                            d_off,
                            bytemuck::cast_slice(&self.instance_cull_descs_cpu[d0..d1]),
                        );
                    }
                }
            }
        }
        self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
        (add_n, new_chunk_bases)
    }

    /// M5: Incrementally upload a batch of streamed fine-LOD chunks without reallocating buffers,
    /// and atomically set `CLUSTER_FLAG_SUBDIVIDED` on completed parent clusters (zero holes, zero
    /// duplicate parent+child overdraw!). Returns `(added_splats, first_new_cluster_idx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_streamed_chunks_indexed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
        chunk_sizes: &[u16],
        instance_idx: u32,
        subdivided_parent_clusters: &[u32],
        boundary_ordered: bool,
    ) -> (usize, u32) {
        self.append_streamed_chunks_inner(
            device,
            queue,
            splats,
            chunk_sizes,
            None,
            instance_idx,
            subdivided_parent_clusters,
            boundary_ordered,
        )
    }

    /// M5: O(chunks) streaming upload using precomputed per-chunk 3-sigma `(aabb_min, aabb_max)`
    /// bounds from `SpxgV2ChunkEntry`, constructing `SplatClusterGpu` directly without scanning
    /// every splat with `sqrt()` on the main thread, and coalescing parent `SUBDIVIDED` flag writes.
    /// Returns `(added_splats, first_new_cluster_idx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_streamed_chunks_with_bounds(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
        chunk_sizes: &[u16],
        chunk_bounds: &[([f32; 3], [f32; 3])],
        instance_idx: u32,
        subdivided_parent_clusters: &[u32],
        boundary_ordered: bool,
    ) -> (usize, u32) {
        let bounds_opt = (chunk_bounds.len() == chunk_sizes.len()).then_some(chunk_bounds);
        self.append_streamed_chunks_inner(
            device,
            queue,
            splats,
            chunk_sizes,
            bounds_opt,
            instance_idx,
            subdivided_parent_clusters,
            boundary_ordered,
        )
    }

    /// M5: Incrementally upload a batch of streamed fine-LOD chunks without reallocating buffers,
    /// and atomically set `CLUSTER_FLAG_SUBDIVIDED` on completed parent clusters (zero holes, zero
    /// duplicate parent+child overdraw!).
    #[allow(clippy::too_many_arguments)]
    pub fn append_streamed_chunks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
        chunk_sizes: &[u16],
        instance_idx: u32,
        subdivided_parent_clusters: &[u32],
        boundary_ordered: bool,
    ) -> usize {
        self.append_streamed_chunks_inner(
            device,
            queue,
            splats,
            chunk_sizes,
            None,
            instance_idx,
            subdivided_parent_clusters,
            boundary_ordered,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    fn append_streamed_chunks_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
        chunk_sizes: &[u16],
        chunk_bounds: Option<&[([f32; 3], [f32; 3])]>,
        instance_idx: u32,
        subdivided_parent_clusters: &[u32],
        boundary_ordered: bool,
    ) -> (usize, u32) {
        let first_new_cluster = self.clusters_cpu.len();
        let base_s = self.base_splat_count as usize;
        let avail = (self.capacity_padded as usize).saturating_sub(base_s);
        let add_n = splats.len().min(avail);
        if add_n == 0 {
            return (0, first_new_cluster as u32);
        }
        let slice = &splats[..add_n];
        let splat_byte_off = (base_s as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let id_byte_off = (base_s as u64) * std::mem::size_of::<u32>() as u64;

        self.splat_instance_ids_cpu.truncate(base_s);
        self.splat_instance_ids_cpu.resize(base_s + add_n, instance_idx);
        let inst_ids_slice = &self.splat_instance_ids_cpu[base_s..base_s + add_n];

        write_buffer_chunked(
            queue,
            &self.rest_splats_buf,
            splat_byte_off,
            bytemuck::cast_slice(slice),
        );
        write_buffer_chunked(
            queue,
            &self.splat_instance_ids_buf,
            id_byte_off,
            bytemuck::cast_slice(inst_ids_slice),
        );
        if self.live_allocated {
            write_buffer_chunked(
                queue,
                &self.live_splats_buf,
                splat_byte_off,
                bytemuck::cast_slice(slice),
            );
        }

        let new_base_end = (base_s + add_n) as u32;
        if let Some(last) = self.base_instance_runs.last_mut() {
            if last.0 == instance_idx && last.2 == base_s as u32 {
                last.2 = new_base_end;
            } else {
                self.base_instance_runs
                    .push((instance_idx, base_s as u32, new_base_end));
            }
        } else {
            self.base_instance_runs
                .push((instance_idx, base_s as u32, new_base_end));
        }
        self.base_splat_count = new_base_end;
        self.splat_count = self.splat_count.max(self.base_splat_count);
        self.logical_splat_count = self.logical_splat_count.max(self.splat_count);
        self.padded_count = Self::padded_for(self.splat_count as usize);

        let inst_vol = self
            .instances_cpu
            .get(instance_idx as usize)
            .is_some_and(|ins| ins.is_volumetric_media());
        let mut off = 0usize;
        if let Some(bounds) = chunk_bounds {
            let mut flags = 0u32;
            if boundary_ordered {
                flags |= CLUSTER_FLAG_BOUNDARY_ORDERED;
            }
            if inst_vol {
                flags |= CLUSTER_FLAG_HAS_VOL;
            }
            self.clusters_cpu.reserve(chunk_sizes.len());
            for (&csz, &(raw_min, raw_max)) in chunk_sizes.iter().zip(bounds.iter()) {
                let len = (csz as usize).min(add_n.saturating_sub(off));
                if len == 0 {
                    break;
                }
                let (aabb_min, aabb_max) = if raw_min[0].is_finite()
                    && raw_min[1].is_finite()
                    && raw_min[2].is_finite()
                    && raw_max[0].is_finite()
                    && raw_max[1].is_finite()
                    && raw_max[2].is_finite()
                {
                    (raw_min, raw_max)
                } else {
                    ([0.0; 3], [0.0; 3])
                };
                let is_multi_subcluster = len > CLUSTER_SIZE as usize;
                let mut sub_off = 0usize;
                while sub_off < len {
                    let sub_len = (len - sub_off).min(CLUSTER_SIZE as usize);
                    // Compute tight `max_scale` from L1-resident slice; tighten per-subcluster AABB ONLY when a
                    // chunk splits across multiple 256-splat subclusters so single-node SPXG v2 LOD chunks preserve
                    // exact parent/child hierarchy bounds (`cluster_cull.wgsl` crack-free Cluster-Tree Cut!).
                    let mut max_scale = 1e-3f32;
                    let mut sub_min = [f32::INFINITY; 3];
                    let mut sub_max = [f32::NEG_INFINITY; 3];
                    let sub_slice = &slice[off + sub_off..off + sub_off + sub_len];
                    for sp in sub_slice {
                        let rx = sp.cov0_color[0].max(0.0).sqrt();
                        let ry = sp.cov1_kind[0].max(0.0).sqrt();
                        let rz = sp.cov1_kind[2].max(0.0).sqrt();
                        let s_rad = rx.max(ry).max(rz);
                        max_scale = max_scale.max(s_rad);
                        if is_multi_subcluster {
                            let p = [sp.pos_density[0], sp.pos_density[1], sp.pos_density[2]];
                            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                                let inf = [(3.0 * rx).max(1e-3), (3.0 * ry).max(1e-3), (3.0 * rz).max(1e-3)];
                                for k in 0..3 {
                                    sub_min[k] = sub_min[k].min(p[k] - inf[k]);
                                    sub_max[k] = sub_max[k].max(p[k] + inf[k]);
                                }
                            }
                        }
                    }
                    let (cl_min, cl_max) = if is_multi_subcluster
                        && sub_min[0].is_finite()
                        && sub_max[0].is_finite()
                        && sub_min[0] <= sub_max[0]
                    {
                        (sub_min, sub_max)
                    } else {
                        (aabb_min, aabb_max)
                    };
                    let own_sphere = SplatClusterGpu::own_sphere(cl_min, cl_max);
                    self.clusters_cpu.push(SplatClusterGpu {
                        aabb_min: cl_min,
                        max_scale,
                        aabb_max: cl_max,
                        instance_idx,
                        first_splat: (base_s + off + sub_off) as u32,
                        count_opacity_flags: SplatClusterGpu::pack_meta(
                            sub_len as u32,
                            255,
                            flags,
                        ),
                        lod_error_packed: LOD_ERROR_PACKED_LEAF_ROOT,
                        lod_budget: sub_len as f32,
                        parent_sphere: own_sphere,
                    });
                    sub_off += sub_len;
                }
                off += len;
            }
        } else {
            for &csz in chunk_sizes {
                let len = (csz as usize).min(add_n.saturating_sub(off));
                if len == 0 {
                    break;
                }
                let prev_len = self.clusters_cpu.len();
                build_clusters_for_slice(
                    &slice[off..off + len],
                    instance_idx,
                    (base_s + off) as u32,
                    false,
                    inst_vol,
                    &mut self.clusters_cpu,
                );
                if boundary_ordered {
                    for c in &mut self.clusters_cpu[prev_len..] {
                        c.set_flag(CLUSTER_FLAG_BOUNDARY_ORDERED);
                    }
                }
                off += len;
            }
        }
        let end_new_cluster = self.clusters_cpu.len() as u32;
        self.record_instance_cluster_range(instance_idx, first_new_cluster as u32, end_new_cluster);

        // Atomically mark every completed parent cluster as SUBDIVIDED so GPU cullers skip it,
        // and retire its splats' `splat_instance_ids` to `u32::MAX` so flat per-splat passes
        // (especially `cs_surfel_inject`, which is at 8/8 WebGPU storage buffers) never double-inject
        // retired coarse parent splats alongside resident leaf splats!
        let mut dirty_parents: Vec<u32> = Vec::with_capacity(subdivided_parent_clusters.len());
        let mut retired_splat_ranges: Vec<(usize, usize)> =
            Vec::with_capacity(subdivided_parent_clusters.len());
        for &parent_cid in subdivided_parent_clusters {
            if let Some(p) = self.clusters_cpu.get_mut(parent_cid as usize) {
                p.set_flag(CLUSTER_FLAG_SUBDIVIDED);
                dirty_parents.push(parent_cid);
                let s0 = p.first_splat as usize;
                let s1 = s0
                    .saturating_add(p.count() as usize)
                    .min(self.splat_instance_ids_cpu.len());
                if s0 < s1 {
                    self.splat_instance_ids_cpu[s0..s1].fill(u32::MAX);
                    retired_splat_ranges.push((s0, s1));
                }
            }
        }
        if !retired_splat_ranges.is_empty() {
            retired_splat_ranges.sort_unstable_by_key(|&(s0, _)| s0);
            let mut i = 0usize;
            while i < retired_splat_ranges.len() {
                let run_start = retired_splat_ranges[i].0;
                let mut run_end = retired_splat_ranges[i].1;
                i += 1;
                while i < retired_splat_ranges.len() && retired_splat_ranges[i].0 <= run_end + 1024 {
                    run_end = run_end.max(retired_splat_ranges[i].1);
                    i += 1;
                }
                let id_off = (run_start as u64) * std::mem::size_of::<u32>() as u64;
                write_buffer_chunked(
                    queue,
                    &self.splat_instance_ids_buf,
                    id_off,
                    bytemuck::cast_slice(&self.splat_instance_ids_cpu[run_start..run_end]),
                );
            }
        }

        self.cluster_count = self.clusters_cpu.len() as u32;
        self.base_cluster_count = self.cluster_count;
        let prev_cluster_cap = self.cluster_capacity;
        self.ensure_cluster_and_sort_capacity(device);

        if self.cluster_capacity != prev_cluster_cap {
            // Reallocated clusters_buf -> upload full cluster table once.
            if !self.clusters_cpu.is_empty() {
                write_buffer_chunked(
                    queue,
                    &self.clusters_buf,
                    0,
                    bytemuck::cast_slice(&self.clusters_cpu),
                );
            }
        } else {
            // Batch updated parent cluster flags into coalesced contiguous writes (gap <= 64 clusters = 3 KiB)
            // instead of 100-200 individual 48-byte `queue.write_buffer` calls!
            if !dirty_parents.is_empty() {
                dirty_parents.sort_unstable();
                dirty_parents.dedup();
                let mut i = 0usize;
                while i < dirty_parents.len() {
                    let run_start = dirty_parents[i] as usize;
                    let mut run_end = run_start;
                    i += 1;
                    while i < dirty_parents.len() && (dirty_parents[i] as usize) <= run_end + 64 {
                        run_end = dirty_parents[i] as usize;
                        i += 1;
                    }
                    let p_off = (run_start as u64) * std::mem::size_of::<SplatClusterGpu>() as u64;
                    write_buffer_chunked(
                        queue,
                        &self.clusters_buf,
                        p_off,
                        bytemuck::cast_slice(&self.clusters_cpu[run_start..=run_end]),
                    );
                }
            }
            if self.clusters_cpu.len() > first_new_cluster {
                let tail_off =
                    (first_new_cluster as u64) * std::mem::size_of::<SplatClusterGpu>() as u64;
                write_buffer_chunked(
                    queue,
                    &self.clusters_buf,
                    tail_off,
                    bytemuck::cast_slice(&self.clusters_cpu[first_new_cluster..]),
                );
            }
        }
        self.clear_dirty_cluster_range();
        (add_n, first_new_cluster as u32)
    }

    /// Explicitly trigger a static CSM shadow refresh (e.g. on SPXG v2 streaming milestones / completion).
    pub fn mark_static_shadow_dirty(&mut self) {
        self.static_shadow_ver = self.static_shadow_ver.saturating_add(1);
    }

    /// Append or replace Play-mode dynamic overlay splats (e.g. Pixel-GS Cue VFX particle bursts)
    /// directly after `[0..base_splat_count]` in `live_splats_buf` without touching or resetting
    /// live MPM particles! If capacity grows, GPU `copy_buffer_to_buffer` preserves all live MPM data.
    pub fn update_live_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay_splats: &[SplatGpu],
        overlay_inst_ids: &[u32],
        overlay_instances: &[GpuInstance],
    ) {
        self.update_live_overlay_with_materials(
            device,
            queue,
            overlay_splats,
            overlay_inst_ids,
            overlay_instances,
            &[],
        );
    }

    /// Append or replace Play-mode dynamic overlay splats, instances, AND dedicated overlay materials
    /// (for Dual-Track VFX particles, Ribbon Trails, and Tier-2 Transient Contact Marks).
    /// Automatically tracks `SPLAT_KIND_VOLUMETRIC_MEDIA` so Track B activates dynamically!
    pub fn update_live_overlay_with_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay_splats: &[SplatGpu],
        overlay_inst_ids: &[u32],
        overlay_instances: &[GpuInstance],
        overlay_materials: &[MaterialGpu],
    ) {
        debug_assert_eq!(overlay_splats.len(), overlay_inst_ids.len());
        let base_s = self.base_splat_count as usize;
        let base_i = self.base_instance_count as usize;
        let base_m = self.base_material_count.max(1) as usize;
        let max_cap = Self::max_splat_capacity(device) as usize;
        let (overlay_splats, overlay_inst_ids) = if max_cap > 0 && base_s.saturating_add(overlay_splats.len()) > max_cap {
            let avail = max_cap.saturating_sub(base_s);
            log::warn!(
                "Live overlay splats ({} + {} = {}) exceed device GpuSplatPool capacity {}; truncating overlay to {}",
                base_s,
                overlay_splats.len(),
                base_s.saturating_add(overlay_splats.len()),
                max_cap,
                avail
            );
            (&overlay_splats[..avail], &overlay_inst_ids[..avail])
        } else {
            (overlay_splats, overlay_inst_ids)
        };
        let total_splats = base_s + overlay_splats.len();
        let total_padded = Self::padded_for(total_splats);

        self.ensure_live_allocated(device, queue);
        if total_padded > self.capacity_padded {
            let grown = total_padded.max(self.capacity_padded.saturating_add(1024));
            let new_cap = if max_cap > 0 {
                grown.min(max_cap as u32).max(total_padded)
            } else {
                grown
            };
            let (rest, live, motion_delta, inst_ids, proj, keys, vals) = allocate_buffers(device, new_cap, true);
            if base_s > 0 {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pool_overlay_grow_copy"),
                });
                let splat_bytes = (base_s as u64) * std::mem::size_of::<SplatGpu>() as u64;
                let motion_bytes = (base_s as u64) * 16;
                let id_bytes = (base_s as u64) * std::mem::size_of::<u32>() as u64;
                enc.copy_buffer_to_buffer(&self.rest_splats_buf, 0, &rest, 0, splat_bytes);
                enc.copy_buffer_to_buffer(&self.live_splats_buf, 0, &live, 0, splat_bytes);
                if self.motion_delta_buf.size() >= motion_bytes {
                    enc.copy_buffer_to_buffer(&self.motion_delta_buf, 0, &motion_delta, 0, motion_bytes);
                }
                enc.copy_buffer_to_buffer(&self.splat_instance_ids_buf, 0, &inst_ids, 0, id_bytes);
                queue.submit(Some(enc.finish()));
            }
            self.rest_splats_buf = rest;
            self.live_splats_buf = live;
            self.motion_delta_buf = motion_delta;
            self.live_allocated = true;
            self.splat_instance_ids_buf = inst_ids;
            self.projected_buf = proj;
            self.sort_keys_buf = keys;
            self.sort_vals_buf = vals;
            self.capacity_padded = new_cap;
            self.sort_slot_capacity = new_cap;
            self.generation = next_generation();
        }

        self.splat_count = total_splats as u32;
        self.padded_count = total_padded;

        // Scan dynamic overlay splats for Track B volumetric media & surface low-opacity tags
        let mut has_vol = false;
        let mut has_low_op = false;
        let mut vmin = [f32::INFINITY; 3];
        let mut vmax = [f32::NEG_INFINITY; 3];
        for sp in overlay_splats {
            if (sp.cov1_kind[3].to_bits() & (engine_splat::types::SPLAT_KIND_VOLUMETRIC_MEDIA as u32)) != 0 {
                has_vol = true;
                for a in 0..3 {
                    let v = sp.pos_density[a];
                    if v.is_finite() {
                        vmin[a] = vmin[a].min(v - 0.5);
                        vmax[a] = vmax[a].max(v + 0.5);
                    }
                }
            } else if sp.pos_density[3] > 0.001 && sp.pos_density[3] < 0.90 {
                has_low_op = true;
            }
        }
        self.has_vol_overlay_splats = has_vol;
        self.has_low_opacity_overlay_splats = has_low_op;
        self.vol_overlay_bounds = if has_vol && vmin[0].is_finite() {
            Some((vmin, vmax))
        } else {
            None
        };

        if !overlay_splats.is_empty() {
            let splat_off = (base_s as u64) * std::mem::size_of::<SplatGpu>() as u64;
            let id_off = (base_s as u64) * std::mem::size_of::<u32>() as u64;
            write_buffer_chunked(
                queue,
                &self.live_splats_buf,
                splat_off,
                bytemuck::cast_slice(overlay_splats),
            );
            write_buffer_chunked(
                queue,
                &self.splat_instance_ids_buf,
                id_off,
                bytemuck::cast_slice(overlay_inst_ids),
            );
        }

        self.splat_instance_ids_cpu.truncate(base_s);
        self.splat_instance_ids_cpu.extend_from_slice(overlay_inst_ids);

        let old_inst_count = self.instance_count;
        // Update instance table tail (preserving base [0..base_i] live overrides)
        self.instances_cpu.truncate(base_i);
        self.instances_cpu.extend_from_slice(overlay_instances);
        let needed_insts = self.instances_cpu.len().max(1) as u32;
        if needed_insts > self.instance_capacity {
            let new_cap = needed_insts
                .next_power_of_two()
                .max(INITIAL_INSTANCE_CAPACITY);
            let new_instances_buf = allocate_instances_buffer(device, new_cap);
            let new_prev_instances_buf = allocate_instances_buffer(device, new_cap);
            // Preserve existing GPU `prev_instances_buf` slots [0..preserve_n) so moving root entities
            // do not lose their previous-frame transforms on overlay instance growth!
            let preserve_n = (old_inst_count as usize).min(base_i).min(self.instance_capacity as usize);
            let stride = std::mem::size_of::<GpuInstance>() as u64;
            if preserve_n > 0 {
                let copy_bytes = (preserve_n as u64) * stride;
                if self.prev_instances_buf.size() >= copy_bytes {
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pool_grow_preserve_prev_instances"),
                    });
                    enc.copy_buffer_to_buffer(
                        &self.prev_instances_buf,
                        0,
                        &new_prev_instances_buf,
                        0,
                        copy_bytes,
                    );
                    queue.submit(Some(enc.finish()));
                }
            }
            if preserve_n < self.instances_cpu.len() {
                let tail_off = (preserve_n as u64) * stride;
                queue.write_buffer(
                    &new_prev_instances_buf,
                    tail_off,
                    bytemuck::cast_slice(&self.instances_cpu[preserve_n..]),
                );
            }
            self.instances_buf = new_instances_buf;
            self.prev_instances_buf = new_prev_instances_buf;
            self.instance_capacity = new_cap;
            self.generation = next_generation();
            queue.write_buffer(
                &self.instances_buf,
                0,
                bytemuck::cast_slice(&self.instances_cpu),
            );
        } else if !overlay_instances.is_empty() {
            let off = (base_i as u64) * std::mem::size_of::<GpuInstance>() as u64;
            queue.write_buffer(
                &self.instances_buf,
                off,
                bytemuck::cast_slice(overlay_instances),
            );
        }
        self.instance_count = needed_insts;
        self.instance_write_count = self.instance_write_count.saturating_add(1);
        if !overlay_instances.is_empty() {
            self.dynamic_shadow_ver = self.dynamic_shadow_ver.saturating_add(1);
        }

        // Update material table tail (preserving base [0..base_m])
        self.materials_cpu.truncate(base_m);
        self.materials_cpu.extend_from_slice(overlay_materials);
        let needed_mats = self.materials_cpu.len().max(1) as u32;
        if needed_mats > self.material_capacity {
            let new_cap = needed_mats
                .next_power_of_two()
                .max(INITIAL_MATERIAL_CAPACITY);
            self.materials_buf = allocate_materials_buffer(device, new_cap);
            self.material_capacity = new_cap;
            self.generation = next_generation();
            queue.write_buffer(
                &self.materials_buf,
                0,
                bytemuck::cast_slice(&self.materials_cpu),
            );
        } else if !overlay_materials.is_empty() {
            let off = (base_m as u64) * std::mem::size_of::<MaterialGpu>() as u64;
            queue.write_buffer(
                &self.materials_buf,
                off,
                bytemuck::cast_slice(overlay_materials),
            );
        }
        self.material_count = needed_mats;

        // Append dynamic overlay clusters after `base_cluster_count` (all marked CLUSTER_FLAG_DYNAMIC).
        self.clusters_cpu.truncate(self.base_cluster_count as usize);
        self.instance_cluster_ranges
            .truncate(self.instances_cpu.len());
        for r in &mut self.instance_cluster_ranges {
            if r.1 > self.base_cluster_count {
                r.1 = self.base_cluster_count;
                if r.0 >= r.1 {
                    *r = (u32::MAX, 0);
                }
            }
        }
        self.vol_overlay_ranges.clear();
        if !overlay_splats.is_empty() {
            let mut cur_vol_run: Option<(u32, u32)> = None;
            let mut cur_inst = overlay_inst_ids[0];
            let mut run_start = 0usize;
            for i in 1..=overlay_splats.len() {
                let boundary = i == overlay_splats.len() || overlay_inst_ids[i] != cur_inst;
                if boundary {
                    let inst_opt = self.instances_cpu.get(cur_inst as usize);
                    let inst_vol = inst_opt.is_some_and(|ins| {
                        ins.is_volumetric_media()
                            || self
                                .materials_cpu
                                .get(ins.material_id() as usize)
                                .is_some_and(|m| m.is_volumetric_media())
                    });
                    if inst_vol {
                        let rs = (base_s + run_start) as u32;
                        let re = (base_s + i) as u32;
                        match cur_vol_run {
                            Some((ps, pe)) if pe >= rs => cur_vol_run = Some((ps, pe.max(re))),
                            Some((ps, pe)) => {
                                self.vol_overlay_ranges.push(ps..pe);
                                cur_vol_run = Some((rs, re));
                            }
                            None => cur_vol_run = Some((rs, re)),
                        }
                    } else {
                        for (j, sp) in overlay_splats[run_start..i].iter().enumerate() {
                            if sp.is_volumetric_media() {
                                let idx_u32 = (base_s + run_start + j) as u32;
                                match cur_vol_run {
                                    Some((ps, pe)) if pe == idx_u32 => {
                                        cur_vol_run = Some((ps, idx_u32 + 1))
                                    }
                                    Some((ps, pe)) => {
                                        self.vol_overlay_ranges.push(ps..pe);
                                        cur_vol_run = Some((idx_u32, idx_u32 + 1));
                                    }
                                    None => cur_vol_run = Some((idx_u32, idx_u32 + 1)),
                                }
                            }
                        }
                    }
                    let c_start = self.clusters_cpu.len() as u32;
                    build_clusters_for_slice(
                        &overlay_splats[run_start..i],
                        cur_inst,
                        (base_s + run_start) as u32,
                        true,
                        inst_vol,
                        &mut self.clusters_cpu,
                    );
                    let c_end = self.clusters_cpu.len() as u32;
                    self.record_instance_cluster_range(cur_inst, c_start, c_end);
                    if i < overlay_splats.len() {
                        cur_inst = overlay_inst_ids[i];
                        run_start = i;
                    }
                }
            }
            if let Some((ps, pe)) = cur_vol_run {
                self.vol_overlay_ranges.push(ps..pe);
            }
        }
        self.cluster_count = self.clusters_cpu.len() as u32;
        self.ensure_cluster_and_sort_capacity(device);
        if self.cluster_count > self.base_cluster_count {
            let off = (self.base_cluster_count as u64) * std::mem::size_of::<SplatClusterGpu>() as u64;
            write_buffer_chunked(
                queue,
                &self.clusters_buf,
                off,
                bytemuck::cast_slice(&self.clusters_cpu[self.base_cluster_count as usize..]),
            );
        }
        self.recompute_vol_caches();
        self.recompute_mpm_splat_ranges();
    }

    /// Strip any Play-mode dynamic overlay tail and restore `splat_count` / `instance_count` / `material_count`.
    pub fn clear_live_overlay(&mut self) {
        self.splat_count = self.base_splat_count;
        self.padded_count = Self::padded_for(self.base_splat_count as usize);
        self.instance_count = self.base_instance_count.max(1);
        self.material_count = self.base_material_count.max(1);
        self.cluster_count = self.base_cluster_count;
        self.clusters_cpu.truncate(self.base_cluster_count as usize);
        self.has_vol_overlay_splats = false;
        self.has_low_opacity_overlay_splats = false;
        self.vol_overlay_bounds = None;
        self.vol_overlay_ranges.clear();
        self.splat_instance_ids_cpu
            .truncate(self.base_splat_count as usize);
        self.instances_cpu
            .truncate(self.base_instance_count.max(1) as usize);
        self.materials_cpu
            .truncate(self.base_material_count.max(1) as usize);
        self.instance_cluster_ranges
            .truncate(self.base_instance_count.max(1) as usize);
        for r in &mut self.instance_cluster_ranges {
            if r.1 > self.base_cluster_count {
                r.1 = self.base_cluster_count;
                if r.0 >= r.1 {
                    *r = (u32::MAX, 0);
                }
            }
        }
        self.recompute_vol_caches();
        self.recompute_mpm_splat_ranges();
    }

    fn ensure_cluster_and_sort_capacity(&mut self, device: &wgpu::Device) {
        let mut realloc = false;
        if self.cluster_count > self.cluster_capacity {
            let new_cap = self.cluster_count.next_power_of_two().max(64);
            self.clusters_buf = allocate_clusters_buffer(device, new_cap);
            self.cluster_capacity = new_cap;
            realloc = true;
        }
        let needed_sort_slots = self.sort_slot_count();
        let max_proj = Self::max_splat_capacity(device);
        let needed_proj_slots = if max_proj > 0 {
            needed_sort_slots.min(max_proj)
        } else {
            needed_sort_slots
        };
        if !self.instanced_geometry && needed_proj_slots > self.projected_slot_capacity {
            let mut new_proj = needed_proj_slots.next_power_of_two().max(POOL_BLOCK_ALIGN);
            if max_proj > 0 {
                new_proj = new_proj.min(max_proj);
            }
            self.projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_projected_splats"),
                size: (new_proj as u64) * (std::mem::size_of::<ProjectedSplat>() as u64),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.projected_slot_capacity = new_proj;
            realloc = true;
        }
        if needed_sort_slots > self.sort_slot_capacity {
            let new_slots = needed_sort_slots.next_power_of_two().max(POOL_BLOCK_ALIGN);
            self.sort_keys_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_sort_keys"),
                size: (new_slots as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.sort_vals_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_sort_vals"),
                size: (new_slots as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.sort_slot_capacity = new_slots;
            realloc = true;
        }
        if realloc {
            self.generation = next_generation();
        }
    }

    /// Snapshot current `instances_buf` into `prev_instances_buf` on-GPU at end of frame.
    pub fn encode_snapshot_prev_instances(&self, encoder: &mut wgpu::CommandEncoder) {
        let count = self.instance_count.min(self.instance_capacity) as u64;
        let bytes = count * std::mem::size_of::<GpuInstance>() as u64;
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(&self.instances_buf, 0, &self.prev_instances_buf, 0, bytes);
        }
    }

    pub fn reset_draw_indirect(&self, queue: &wgpu::Queue) {
        let reset_args = DualDrawIndirectArgs {
            opaque: DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
            vol: DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
            opaque_earlyz: DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
            opaque_earlyz_p2: DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
            cluster_state: [0, 0, 0, 0],
            shade_dispatch: [0, 1, 1, 0],
        };
        queue.write_buffer(&self.draw_indirect_buf, 0, bytemuck::bytes_of(&reset_args));
    }
}

fn write_buffer_chunked(queue: &wgpu::Queue, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
    const CHUNK_BYTES: usize = 16 * 1024 * 1024;
    let mut pos = 0usize;
    while pos < data.len() {
        let end = (pos + CHUNK_BYTES).min(data.len());
        queue.write_buffer(buffer, offset + pos as u64, &data[pos..end]);
        pos = end;
    }
}

fn allocate_clusters_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
    let cap = capacity.max(1) as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_splat_clusters"),
        size: cap * std::mem::size_of::<SplatClusterGpu>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn build_clusters_for_run(
    all_splats: &[SplatGpu],
    instance_idx: u32,
    run_start: u32,
    run_end: u32,
    force_dynamic: bool,
    inst_vol: bool,
    out: &mut Vec<SplatClusterGpu>,
) {
    let start = run_start as usize;
    let end = (run_end as usize).min(all_splats.len());
    if start >= end {
        return;
    }
    build_clusters_for_slice(
        &all_splats[start..end],
        instance_idx,
        run_start,
        force_dynamic,
        inst_vol,
        out,
    );
}

fn build_clusters_for_slice(
    slice: &[SplatGpu],
    instance_idx: u32,
    first_global_idx: u32,
    force_dynamic: bool,
    inst_vol: bool,
    out: &mut Vec<SplatClusterGpu>,
) {
    let mut offset = 0usize;
    while offset < slice.len() {
        let len = (slice.len() - offset).min(CLUSTER_SIZE as usize);
        let chunk = &slice[offset..offset + len];
        let mut aabb_min = [f32::INFINITY; 3];
        let mut aabb_max = [f32::NEG_INFINITY; 3];
        let mut max_scale = 0.0f32;
        let mut max_opacity = 0.0f32;
        let mut any_dyn = force_dynamic;
        let mut any_vol = inst_vol;
        let mut all_opaque = !inst_vol;

        for s in chunk {
            let p = [s.pos_density[0], s.pos_density[1], s.pos_density[2]];
            // Exact upper bound on sqrt(lambda_max) of 3x3 symmetric PSD covariance: sqrt(trace)
            let trace = (s.cov0_color[0] + s.cov1_kind[0] + s.cov1_kind[2]).max(0.0);
            let s_rad = trace.sqrt();
            let anim_mode = (s.anim_extra[3].to_bits() >> 24) & 0xFF;
            let mut anim_pad = 0.0f32;
            if anim_mode != 0 && anim_mode < 64 {
                any_dyn = true;
                let range = s.anim_extra[2].abs();
                let speed = s.anim_extra[1].abs();
                if speed > 0.0 && range > 0.0 {
                    anim_pad = match anim_mode {
                        4 => (p[0] * p[0] + p[2] * p[2]).sqrt() + 0.08,
                        _ => range + 0.08,
                    };
                }
            }
            let inflate = [
                (3.0 * s.cov0_color[0].max(0.0).sqrt() + anim_pad).max(1e-3),
                (3.0 * s.cov1_kind[0].max(0.0).sqrt() + anim_pad).max(1e-3),
                (3.0 * s.cov1_kind[2].max(0.0).sqrt() + anim_pad).max(1e-3),
            ];
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                for k in 0..3 {
                    aabb_min[k] = aabb_min[k].min(p[k] - inflate[k]);
                    aabb_max[k] = aabb_max[k].max(p[k] + inflate[k]);
                }
            }
            max_scale = max_scale.max(s_rad);
            let op = s.pos_density[3].clamp(0.0, 1.0);
            max_opacity = max_opacity.max(op);
            if op < 0.90 {
                all_opaque = false;
            }
            if s.is_volumetric_media() {
                any_vol = true;
                all_opaque = false;
            }
        }

        if !aabb_min[0].is_finite() {
            aabb_min = [0.0; 3];
            aabb_max = [0.0; 3];
        }
        let own_sphere = SplatClusterGpu::own_sphere(aabb_min, aabb_max);

        let mut flags = 0u32;
        if any_dyn {
            flags |= CLUSTER_FLAG_DYNAMIC;
        }
        if any_vol {
            flags |= CLUSTER_FLAG_HAS_VOL;
        }
        if all_opaque {
            flags |= CLUSTER_FLAG_OPAQUE_ONLY;
        }
        let max_op_u8 = (max_opacity * 255.0).round().clamp(0.0, 255.0) as u32;

        out.push(SplatClusterGpu {
            aabb_min,
            max_scale,
            aabb_max,
            instance_idx,
            first_splat: first_global_idx + offset as u32,
            count_opacity_flags: SplatClusterGpu::pack_meta(len as u32, max_op_u8, flags),
            lod_error_packed: LOD_ERROR_PACKED_LEAF_ROOT,
            lod_budget: len as f32,
            parent_sphere: own_sphere,
        });
        offset += len;
    }
}

fn allocate_materials_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
    let cap = capacity.max(1) as usize;
    let initial = vec![MaterialGpu::default(); cap];
    wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("pool_gpu_materials"),
            contents: bytemuck::cast_slice(&initial),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        },
    )
}

fn allocate_instances_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
    let cap = capacity.max(1) as usize;
    let mut initial = vec![GpuInstance::zeroed(); cap];
    initial[0] = GpuInstance::identity_live(0);
    wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("pool_gpu_instances"),
            contents: bytemuck::cast_slice(&initial),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        },
    )
}

fn allocate_buffers(
    device: &wgpu::Device,
    padded_n: u32,
    alloc_live: bool,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
) {
    allocate_buffers_split(device, padded_n, padded_n, alloc_live)
}

fn allocate_buffers_split(
    device: &wgpu::Device,
    phys_padded_n: u32,
    proj_padded_n: u32,
    alloc_live: bool,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
) {
    let n_phys = phys_padded_n.max(POOL_BLOCK_ALIGN) as u64;
    let n_proj = proj_padded_n.max(POOL_BLOCK_ALIGN) as u64;
    let splat_bytes = n_phys * std::mem::size_of::<SplatGpu>() as u64;
    let splat_usage = wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_DST
        | wgpu::BufferUsages::COPY_SRC;

    let rest = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_rest_splats"),
        size: splat_bytes,
        usage: splat_usage,
        mapped_at_creation: false,
    });
    let live = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(if alloc_live {
            "pool_live_splats"
        } else {
            "pool_live_splats_lazy_stub"
        }),
        size: if alloc_live { splat_bytes } else { 64 },
        usage: splat_usage,
        mapped_at_creation: false,
    });
    let motion_delta = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(if alloc_live {
            "pool_motion_delta"
        } else {
            "pool_motion_delta_lazy_stub"
        }),
        size: if alloc_live { n_phys * 16 } else { 16 },
        usage: splat_usage,
        mapped_at_creation: false,
    });
    let inst_ids = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_splat_instance_ids"),
        size: n_phys * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let proj = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_projected_splats"),
        size: n_proj * std::mem::size_of::<ProjectedSplat>() as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let keys = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_sort_keys"),
        size: n_proj * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let vals = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_sort_vals"),
        size: n_proj * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (rest, live, motion_delta, inst_ids, proj, keys, vals)
}

#[derive(Copy, Clone)]
enum GstexMipKind {
    SrgbAlbedo,
    Normal,
    LinearOrm,
}

fn create_dummy_gstex_array(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view)
}

#[inline]
fn srgb_u8_to_lin(v: u8) -> f32 {
    let s = (v as f32) * (1.0 / 255.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lin_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn upload_gstex_layer_mips(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layer: u32,
    dim: u32,
    mips: u32,
    mip0_rgba: &[u8],
    kind: GstexMipKind,
) {
    let mut cur_dim = dim;
    let mut cur_buf = mip0_rgba.to_vec();
    for mip in 0..mips {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: mip,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &cur_buf,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cur_dim * 4),
                rows_per_image: Some(cur_dim),
            },
            wgpu::Extent3d {
                width: cur_dim,
                height: cur_dim,
                depth_or_array_layers: 1,
            },
        );
        if cur_dim <= 1 || mip + 1 >= mips {
            break;
        }
        let next_dim = (cur_dim / 2).max(1);
        let mut next_buf = vec![0u8; (next_dim as usize) * (next_dim as usize) * 4];
        let stride = cur_dim as usize;
        for ny in 0..(next_dim as usize) {
            let sy0 = ny * 2;
            let sy1 = (sy0 + 1).min(stride - 1);
            for nx in 0..(next_dim as usize) {
                let sx0 = nx * 2;
                let sx1 = (sx0 + 1).min(stride - 1);
                let i00 = (sy0 * stride + sx0) * 4;
                let i10 = (sy0 * stride + sx1) * 4;
                let i01 = (sy1 * stride + sx0) * 4;
                let i11 = (sy1 * stride + sx1) * 4;
                let dst = (ny * (next_dim as usize) + nx) * 4;
                match kind {
                    GstexMipKind::SrgbAlbedo => {
                        for ch in 0..3 {
                            let avg = 0.25
                                * (srgb_u8_to_lin(cur_buf[i00 + ch])
                                    + srgb_u8_to_lin(cur_buf[i10 + ch])
                                    + srgb_u8_to_lin(cur_buf[i01 + ch])
                                    + srgb_u8_to_lin(cur_buf[i11 + ch]));
                            next_buf[dst + ch] = lin_to_srgb_u8(avg);
                        }
                        let a = ((cur_buf[i00 + 3] as u32
                            + cur_buf[i10 + 3] as u32
                            + cur_buf[i01 + 3] as u32
                            + cur_buf[i11 + 3] as u32
                            + 2)
                            / 4) as u8;
                        next_buf[dst + 3] = a;
                    }
                    GstexMipKind::Normal => {
                        let mut vx = 0.0f32;
                        let mut vy = 0.0f32;
                        let mut vz = 0.0f32;
                        let mut sa = 0u32;
                        for idx in [i00, i10, i01, i11] {
                            vx += (cur_buf[idx] as f32) * (2.0 / 255.0) - 1.0;
                            vy += (cur_buf[idx + 1] as f32) * (2.0 / 255.0) - 1.0;
                            vz += (cur_buf[idx + 2] as f32) * (2.0 / 255.0) - 1.0;
                            sa += cur_buf[idx + 3] as u32;
                        }
                        let len = (vx * vx + vy * vy + vz * vz).sqrt();
                        if len > 1e-5 {
                            vx /= len;
                            vy /= len;
                            vz /= len;
                        } else {
                            vx = 0.0;
                            vy = 0.0;
                            vz = 1.0;
                        }
                        next_buf[dst] = ((vx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                        next_buf[dst + 1] = ((vy * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                        next_buf[dst + 2] = ((vz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                        next_buf[dst + 3] = ((sa + 2) / 4) as u8;
                    }
                    GstexMipKind::LinearOrm => {
                        for ch in 0..4 {
                            next_buf[dst + ch] = ((cur_buf[i00 + ch] as u32
                                + cur_buf[i10 + ch] as u32
                                + cur_buf[i01 + ch] as u32
                                + cur_buf[i11 + ch] as u32
                                + 2)
                                / 4) as u8;
                        }
                    }
                }
            }
        }
        cur_dim = next_dim;
        cur_buf = next_buf;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use engine_splat::types::{AnimMode, FootprintShape};
    use glam::Vec3;

    fn make_test_splat(pos: Vec3, rgb: [u8; 3]) -> SplatGpu {
        SplatGpu::new(
            pos,
            0.95,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            rgb,
            0,
            1,
            FootprintShape::HardDisc,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        )
    }

    fn readback_splats(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        count: usize,
    ) -> Vec<SplatGpu> {
        let byte_len = (count * std::mem::size_of::<SplatGpu>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_splat_readback"),
            size: byte_len.max(64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..byte_len);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let mapped = slice.get_mapped_range();
        let out: Vec<SplatGpu> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        out
    }

    #[test]
    fn gpu_splat_pool_upload_growth_and_generation_bump() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut pool = GpuSplatPool::new(&gpu.device, 16);
        assert_eq!(pool.capacity_padded, POOL_BLOCK_ALIGN);
        let gen0 = pool.generation;

        // Upload within existing 256 capacity -> no reallocation, generation stays stable
        let small: Vec<SplatGpu> = (0..32)
            .map(|i| make_test_splat(Vec3::new(i as f32 * 0.1, 0.5, 0.0), [200, 100, 80]))
            .collect();
        let handle_small = pool.upload_rest(&gpu.device, &gpu.queue, &small);
        assert_eq!(handle_small.count, 32);
        assert_eq!(pool.splat_count, 32);
        assert_eq!(pool.base_splat_count, 32);
        assert_eq!(pool.splat_upload_count(), 1);
        assert_eq!(pool.generation, gen0);

        // Upload exceeding capacity (300 > 256) -> capacity grows to 512 and generation bumps
        let large: Vec<SplatGpu> = (0..300)
            .map(|i| make_test_splat(Vec3::new(i as f32 * 0.05, 1.25, -0.5), [80, 180, 255]))
            .collect();
        let handle_large = pool.upload_rest(&gpu.device, &gpu.queue, &large);
        assert_eq!(handle_large.count, 300);
        assert_eq!(pool.splat_count, 300);
        assert_eq!(pool.capacity_padded, 512);
        assert_eq!(pool.splat_upload_count(), 2);
        assert!(
            pool.generation > gen0,
            "Capacity growth must bump pool generation"
        );
        assert_eq!(handle_large.generation, pool.generation);

        let rb = readback_splats(&gpu.device, &gpu.queue, &pool.rest_splats_buf, 300);
        assert!((rb[0].pos_density[0] - 0.0).abs() < 1e-5);
        assert!((rb[299].pos_density[0] - 299.0 * 0.05).abs() < 1e-4);
        assert!((rb[299].pos_density[1] - 1.25).abs() < 1e-5);
    }

    #[test]
    fn gpu_splat_pool_live_overlay_append_grow_and_clear() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut pool = GpuSplatPool::new(&gpu.device, 200);
        let base: Vec<SplatGpu> = (0..200)
            .map(|i| make_test_splat(Vec3::new(i as f32 * 0.02, 0.2, 0.0), [120, 200, 140]))
            .collect();
        pool.upload_rest(&gpu.device, &gpu.queue, &base);
        let gen_before = pool.generation;
        assert!(!pool.has_vol_media());

        // Append 100 dynamic overlay splats (200 + 100 = 300 > 256 -> triggers GPU grow & preserves base!)
        let mut overlay_splats: Vec<SplatGpu> = (0..99)
            .map(|i| make_test_splat(Vec3::new(10.0 + i as f32 * 0.05, 2.0, 0.0), [255, 180, 60]))
            .collect();
        overlay_splats.push(SplatGpu::new_volumetric(
            Vec3::new(2.0, 3.0, -1.0),
            2.0,
            [0.05, 0.0, 0.0, 0.05, 0.0, 0.05],
            [240, 240, 255],
            0,
            7,
            0,
            0.0,
            0.5,
            0.2,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ));
        let overlay_inst_idx = pool.base_instance_count;
        let overlay_ids = vec![overlay_inst_idx; overlay_splats.len()];
        let overlay_insts = [GpuInstance::identity_live(999)];
        let overlay_mats = [MaterialGpu::default()];

        pool.update_live_overlay_with_materials(
            &gpu.device,
            &gpu.queue,
            &overlay_splats,
            &overlay_ids,
            &overlay_insts,
            &overlay_mats,
        );

        assert_eq!(pool.base_splat_count, 200);
        assert_eq!(pool.splat_count, 300);
        assert!(pool.capacity_padded >= 512);
        assert!(pool.generation > gen_before);
        assert!(pool.has_vol_media());
        assert!(pool.vol_media_world_bounds().is_some());

        // Verify base live data [0..200] was preserved across grow AND overlay [200..300] landed intact
        let rb = readback_splats(&gpu.device, &gpu.queue, &pool.live_splats_buf, 300);
        assert!((rb[10].pos_density[0] - 0.2).abs() < 1e-4);
        assert!((rb[200].pos_density[0] - 10.0).abs() < 1e-4);
        assert!(rb[299].is_volumetric_media());

        // Clear overlay tail -> counts & volumetric flags cleanly restore to base state
        pool.clear_live_overlay();
        assert_eq!(pool.splat_count, 200);
        assert_eq!(pool.instance_count, pool.base_instance_count);
        assert_eq!(pool.material_count, pool.base_material_count);
        assert!(!pool.has_vol_media());
    }

    #[test]
    fn gpu_splat_pool_rest_live_snapshot_rollback_parity() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut pool = GpuSplatPool::new(&gpu.device, 32);
        let rest_splats: Vec<SplatGpu> = (0..16)
            .map(|i| make_test_splat(Vec3::new(i as f32, 1.0, -2.0), [90, 140, 230]))
            .collect();
        pool.upload_rest(&gpu.device, &gpu.queue, &rest_splats);
        let gen_edit = pool.generation;

        // Toggle into Play (live) mode -> bumps generation
        pool.set_use_live(true);
        assert!(pool.use_live);
        assert!(pool.generation > gen_edit);
        let gen_play = pool.generation;

        // Mutate live_splats_buf directly without altering rest_splats_buf
        let mutated: Vec<SplatGpu> = (0..16)
            .map(|i| make_test_splat(Vec3::new(i as f32 + 50.0, 9.5, 4.0), [255, 60, 60]))
            .collect();
        assert!(pool.write_live_splats_slice(&gpu.queue, 0, &mutated));

        let live_after_mut = readback_splats(&gpu.device, &gpu.queue, &pool.live_splats_buf, 16);
        let rest_after_mut = readback_splats(&gpu.device, &gpu.queue, &pool.rest_splats_buf, 16);
        assert!((live_after_mut[0].pos_density[0] - 50.0).abs() < 1e-4);
        assert!((rest_after_mut[0].pos_density[0] - 0.0).abs() < 1e-4);

        // Zero-stall GPU copy_rest_to_live restores live_splats_buf bit-for-bit to rest_splats_buf
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut enc);
        gpu.queue.submit(Some(enc.finish()));

        let live_after_reset = readback_splats(&gpu.device, &gpu.queue, &pool.live_splats_buf, 16);
        assert_eq!(
            bytemuck::cast_slice::<SplatGpu, u8>(&live_after_reset),
            bytemuck::cast_slice::<SplatGpu, u8>(&rest_after_mut),
            "copy_rest_to_live must restore live_splats_buf with bit-exact parity"
        );

        // Toggle back to Edit (rest) mode -> bumps generation again
        pool.set_use_live(false);
        assert!(!pool.use_live);
        assert!(pool.generation > gen_play);
    }

    #[test]
    fn gpu_splat_pool_capacity_and_chunked_gpu_copy_parity() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let cap = GpuSplatPool::max_splat_capacity(&gpu.device);
        assert!(
            cap >= 1_398_016 - POOL_BLOCK_ALIGN,
            "max_splat_capacity ({cap}) must be at least WebGPU default 128 MiB floor"
        );
        assert_eq!(cap % POOL_BLOCK_ALIGN, 0);

        // Verify chunked upload + GPU rest->live copy works cleanly across >1 block
        let mut pool = GpuSplatPool::new(&gpu.device, 16);
        let splats: Vec<SplatGpu> = (0..1024)
            .map(|i| make_test_splat(Vec3::new(i as f32 * 0.25, 0.5, -1.0), [180, 210, 240]))
            .collect();
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);

        let rb_rest = readback_splats(&gpu.device, &gpu.queue, &pool.rest_splats_buf, 1024);
        let rb_live = readback_splats(&gpu.device, &gpu.queue, &pool.live_splats_buf, 1024);
        assert_eq!(
            bytemuck::cast_slice::<SplatGpu, u8>(&rb_rest),
            bytemuck::cast_slice::<SplatGpu, u8>(&rb_live),
            "upload_rest must keep rest_splats_buf and live_splats_buf bit-exact via GPU copy"
        );
    }

    #[test]
    fn gpu_splat_clusters_split_instances_inflate_bounds_and_track_dynamic_flags() {
        assert_eq!(std::mem::size_of::<SplatClusterGpu>(), 64);
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut pool = GpuSplatPool::new(&gpu.device, 16);
        // Instance 0: 300 splats (should produce 2 clusters: 256 + 44)
        // Instance 1: 50 splats  (should produce 1 cluster: 50)
        let mut splats = Vec::with_capacity(350);
        let mut inst_ids = Vec::with_capacity(350);
        for i in 0..300 {
            splats.push(make_test_splat(Vec3::new(i as f32 * 0.1, 1.0, 2.0), [200, 120, 80]));
            inst_ids.push(0);
        }
        for i in 0..50 {
            splats.push(make_test_splat(Vec3::new(10.0 + i as f32 * 0.1, 0.0, 0.0), [80, 200, 120]));
            inst_ids.push(1);
        }
        let instances = [GpuInstance::identity_live(10), GpuInstance::identity_live(20)];
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);

        assert_eq!(pool.cluster_count, 3);
        assert_eq!(pool.clusters_cpu[0].instance_idx, 0);
        assert_eq!(pool.clusters_cpu[0].first_splat, 0);
        assert_eq!(pool.clusters_cpu[0].count(), 256);
        assert_eq!(pool.clusters_cpu[1].instance_idx, 0);
        assert_eq!(pool.clusters_cpu[1].first_splat, 256);
        assert_eq!(pool.clusters_cpu[1].count(), 44);
        assert_eq!(pool.clusters_cpu[2].instance_idx, 1);
        assert_eq!(pool.clusters_cpu[2].first_splat, 300);
        assert_eq!(pool.clusters_cpu[2].count(), 50);
        assert!(pool.clusters_cpu[2].aabb_min[0] < 10.0, "AABB must be inflated by 3-sigma splat radius");
        assert!(pool.clusters_cpu[2].aabb_max[0] > 14.9);
        assert_eq!(pool.clusters_cpu[0].flags() & CLUSTER_FLAG_DYNAMIC, 0);
        assert!(pool.sort_slot_count() >= 3 * CLUSTER_SIZE);

        // Promoting instance 1 marks only instance 1's cluster dynamic
        pool.mark_instance_dynamic_shadow(1);
        assert_eq!(pool.clusters_cpu[0].flags() & CLUSTER_FLAG_DYNAMIC, 0);
        assert_ne!(pool.clusters_cpu[2].flags() & CLUSTER_FLAG_DYNAMIC, 0);
        pool.flush_dirty_clusters(&gpu.queue);

        // Live overlay appends dynamic clusters cleanly and clear_live_overlay restores base count
        let ov_splats = vec![make_test_splat(Vec3::new(0.0, 5.0, 0.0), [255, 255, 255]); 10];
        let ov_ids = vec![2u32; 10];
        let ov_insts = [GpuInstance::identity_live(30)];
        pool.update_live_overlay(&gpu.device, &gpu.queue, &ov_splats, &ov_ids, &ov_insts);
        assert_eq!(pool.cluster_count, 4);
        assert_ne!(pool.clusters_cpu[3].flags() & CLUSTER_FLAG_DYNAMIC, 0);
        pool.clear_live_overlay();
        assert_eq!(pool.cluster_count, 3);
    }

    #[test]
    fn lazy_live_buffer_saves_vram_and_streaming_subdivision_is_atomic() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // 1. Large static upload (>= LAZY_LIVE_SPLAT_THRESHOLD) keeps live_splats_buf lazy (64 B stub)
        let n_large = (LAZY_LIVE_SPLAT_THRESHOLD + 512) as usize;
        let large_splats = vec![make_test_splat(Vec3::new(1.0, 2.0, 3.0), [200, 180, 160]); n_large];
        let mut pool = GpuSplatPool::new(&gpu.device, 16);
        pool.upload_rest(&gpu.device, &gpu.queue, &large_splats);
        assert!(
            !pool.is_live_allocated(),
            "large static scenes must keep live_splats_buf lazily unallocated"
        );
        let vram_lazy = pool.vram_bytes_estimate();

        // Activating Play / MPM allocates live_splats_buf on demand and copies rest -> live bit-exact
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);
        assert!(pool.is_live_allocated());
        let vram_live = pool.vram_bytes_estimate();
        assert!(
            vram_live > vram_lazy + (n_large as u64 * 64) - 1024,
            "lazy allocation must save full live_splats_buf VRAM ({vram_lazy} vs {vram_live})"
        );
        let rb_live = readback_splats(&gpu.device, &gpu.queue, &pool.live_splats_buf, 16);
        assert_eq!(rb_live[0].position(), Vec3::new(1.0, 2.0, 3.0));

        // 2. Coarse-first progressive streaming upload + atomic CLUSTER_FLAG_SUBDIVIDED handoff
        let mut stream_pool = GpuSplatPool::new(&gpu.device, 16);
        let coarse = vec![make_test_splat(Vec3::ZERO, [120, 140, 160]); 256];
        let insts = [GpuInstance::identity_live(1)];
        let mats = [MaterialGpu::default()];
        stream_pool.init_streaming_coarse_pool(
            &gpu.device,
            &gpu.queue,
            1280,
            8,
            &coarse,
            &[256],
            &insts,
            &mats,
            true,
        );
        let gen_after_coarse = stream_pool.generation;
        assert_eq!(stream_pool.base_splat_count, 256);
        assert_eq!(stream_pool.cluster_count, 1);
        assert_ne!(
            stream_pool.clusters_cpu[0].flags() & CLUSTER_FLAG_BOUNDARY_ORDERED,
            0
        );
        assert_eq!(
            stream_pool.clusters_cpu[0].flags() & CLUSTER_FLAG_SUBDIVIDED,
            0
        );

        let fine = vec![make_test_splat(Vec3::new(0.5, 0.5, 0.5), [220, 100, 80]); 1024];
        let added = stream_pool.append_streamed_chunks(
            &gpu.device,
            &gpu.queue,
            &fine,
            &[256, 256, 256, 256],
            0,
            &[0], // atomically subdivide coarse root cluster 0!
            true,
        );
        assert_eq!(added, 1024);
        assert_eq!(stream_pool.generation, gen_after_coarse, "streaming append must NOT reallocate buffers");
        assert_eq!(stream_pool.base_splat_count, 1280);
        assert_eq!(stream_pool.cluster_count, 5);
        assert_ne!(
            stream_pool.clusters_cpu[0].flags() & CLUSTER_FLAG_SUBDIVIDED,
            0,
            "parent cluster 0 must be atomically marked SUBDIVIDED once all 4 children arrive"
        );
        for cid in 1..5 {
            assert_eq!(stream_pool.clusters_cpu[cid].flags() & CLUSTER_FLAG_SUBDIVIDED, 0);
            assert_ne!(
                stream_pool.clusters_cpu[cid].flags() & CLUSTER_FLAG_BOUNDARY_ORDERED,
                0
            );
        }
        // Retired coarse parent splats [0..256] must have splat_instance_ids == u32::MAX
        // so flat per-splat GI injection never double-injects them alongside leaf splats!
        assert!(
            stream_pool.splat_instance_ids_cpu[..256].iter().all(|&id| id == u32::MAX),
            "subdivided parent cluster splats must retire splat_instance_ids to u32::MAX"
        );
        assert!(
            stream_pool.splat_instance_ids_cpu[256..1280].iter().all(|&id| id == 0),
            "active leaf splats must retain valid instance_idx"
        );

        // 3. Moving an instance excluded from BOTH shadows and GI must NOT bump shadow/GI versions
        let mut sky_inst = GpuInstance::from_transform(99, glam::Mat4::IDENTITY, true)
            .with_no_shadow(true)
            .with_no_gi(true);
        stream_pool.upload_instances(&gpu.device, &gpu.queue, &[sky_inst]);
        stream_pool.set_use_live(true);
        let sv_before = stream_pool.static_shadow_ver();
        let dv_before = stream_pool.dynamic_shadow_ver();
        sky_inst.model = glam::Mat4::from_rotation_y(0.25).to_cols_array_2d();
        assert!(stream_pool.update_single_instance(&gpu.queue, 0, sky_inst));
        assert_eq!(stream_pool.static_shadow_ver(), sv_before);
        assert_eq!(
            stream_pool.dynamic_shadow_ver(),
            dv_before,
            "NO_SHADOW|NO_GI backdrop rotation must not invalidate ShadowBvh or GI"
        );
    }
}
