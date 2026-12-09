use crate::bloom_kernel::{BloomKernelData, default_embedded_kernel};
use crate::cluster_cull::{GpuClusterCuller, GpuShadowClusterCuller, OcclusionHiZ};
use crate::custom_graph::{CustomRenderGraphRuntime, HookTexSlots};
use crate::dynamic_textures::DynamicTexturePool;
use crate::gpu_profiler::{GpuPassTiming, GpuTimestampProfiler};
use crate::graph::{
    BindGroupCache, BindGroupCacheStats, ExternalTexture, ExtractedTargets, ExtractionSlot,
    FrameResolutionConfig, GraphStats, LayoutKey, PhysicalBindingKey, PhysicalId,
    RenderGraphBuilder, RgBufferDesc, RgBufferId, RgPassFlags, RgTextureDesc, RgTextureId,
    TransientPoolStats, TransientResourcePool,
};
use crate::textured_surface::{SceneTexturedSurfaceItem, TexturedSurfacePassResources};
use engine_core::render_ext::{CustomRenderGraphSpec, CustomRenderHook, DynamicTextureFormat};
use crate::lighting::{
    CLUSTER_TOTAL, CachedSceneFarBounds, GpuLight, LightingUniform, MAX_LIGHTS_PER_CLUSTER,
    SHADOW_ATLAS_SIZE, SURFEL_ATLAS_D, SURFEL_ATLAS_H, SURFEL_ATLAS_W, SURFEL_CASCADES,
    SURFEL_GRID_DIM, SURFEL_GRID_MIPS, SURFEL_TOTAL_DIRECTED_VOXELS, ShadowDrawJob,
    ShadowPassUniform, ShadowSlotGpu, WRC_C0_DIM, WRC_C1_DIM, WRC_C2_DIM, WRC_C3_DIM,
    WRC_FAR_DIM, WRC_MAX_C0_PROBES, WorldRcUniform, compute_near_rc_bounds,
    compute_world_rc_intervals, prepare_frame_lighting,
};
use crate::postfx::{
    BloomRoi, COLOR_LUT_DIM, CombineLutUniform, ConvolutionBloomUniform, DofUniform,
    ExposureUniform, FinalCompositeUniform, GlyphAsciiUniform, HISTOGRAM_BINS, PainterlyUniform,
    TemporalUniform, UpscalerUniform, compute_bloom_roi,
};
use crate::radix_sort::{
    GpuRadixSorter, RADIX_BLOCK_SIZE, cpu_counting_sort_back_to_front,
};
use crate::settings::{DebugCompareMode, DebugView, GiTier, RenderSettings, SortMode, StyleUniform};
use crate::targets::VirtualTargets;
use crate::volume::{
    GpuVolumePool, MAX_VOL_SHADOW_SLOTS, SceneVolumeInput, TileSegmentGpu,
    VOL_PASS_FLAG_VOL_SPLAT_SHADOWS, VOL_SHADOW_ATLAS_H, VOL_SHADOW_ATLAS_W,
    VOL_SOURCE_DYNAMIC_SIM, VOL_TILE_SIZE, VOLFOG_D, VOLFOG_H, VOLFOG_W, VolFogUniform,
    VolSplatShadowUniform, VolSplatUniform, VolumePassUniform, prepare_vol_shadow_slots,
};
use crate::volume_sim::{
    DynamicVolumePool, FluidForceGpu, FluidSimSlotGpu, MAX_SIM_SLOTS, SIM_ATLAS_DEPTH,
    SIM_GRID_DIM, SIM_SLOT_FLUID, SIM_SLOT_INACTIVE, SIM_SLOT_MPM_INJECT,
};
use engine_core::camera::{CameraUniform, OrbitCamera, halton_jitter_23};
use engine_core::lighting::{MAX_LOCAL_LIGHTS, SceneLightingInput};
use engine_core::palette::{PalettePreset, PaletteUniform, generate_blue_noise_64};
use engine_core::render_settings::{
    DofMode, DofStage, NormalFilterMode, StylizationPipelineMode, UpscalerMode, VolSplatBlendMode,
};
use engine_gpu::splat_pool::GpuSplatPool;
use engine_splat::footprint_atlas::{ATLAS_HEIGHT, ATLAS_WIDTH, generate_footprint_atlas};
use engine_splat::types::{MaterialGpu, SplatGpu};
use serde::{Deserialize, Serialize};
use std::path::Path;

const MAX_SHADOW_JOBS: usize = 68;
const SHADOW_UNIFORM_STRIDE: u64 = 256;
const EXTRACTION_DIRECT_HDR: ExtractionSlot = ExtractionSlot::Custom(1);
const EXTRACTION_AO_BENT: ExtractionSlot = ExtractionSlot::Custom(2);
const EXTRACTION_STYLIZED_VIRTUAL: ExtractionSlot = ExtractionSlot::Custom(3);
const EXTRACTION_BLOOM: ExtractionSlot = ExtractionSlot::Custom(4);
const EXTRACTION_VOL_DEBUG: ExtractionSlot = ExtractionSlot::Custom(6);

const PBR_COMMON_WGSL: &str = include_str!("../shaders/common/pbr_brdf.wgsl");
const LIGHT_EVAL_COMMON_WGSL: &str = include_str!("../shaders/common/light_eval.wgsl");
const SPLAT_ANIM_COMMON_WGSL: &str = include_str!("../shaders/common/splat_anim.wgsl");
const VOLUME_SHADOW_COMMON_WGSL: &str = include_str!("../shaders/common/volume_shadow.wgsl");
const VOLUME_COMMON_WGSL: &str = include_str!("../shaders/common/volume_sample.wgsl");
const VOL_SPLAT_MATH_WGSL: &str = include_str!("../shaders/common/vol_splat_math.wgsl");
const SURFEL_CLIPMAP_COMMON_WGSL: &str = include_str!("../shaders/common/surfel_clipmap.wgsl");
const OCTAHEDRAL_COMMON_WGSL: &str = include_str!("../shaders/common/octahedral.wgsl");
const HIZ_TRACE_COMMON_WGSL: &str = include_str!("../shaders/common/hiz_trace.wgsl");
const WORLD_RC_COMMON_WGSL: &str = include_str!("../shaders/common/world_rc.wgsl");
const BLOOM_FFT_WGSL: &str = include_str!("../shaders/bloom_fft.wgsl");

fn compose_bloom_fft_wgsl(fft_n: u32) -> String {
    let (half, log2, wg_size, elems, bflies) = match fft_n {
        256 => (128u32, 8u32, 128u32, 2u32, 1u32),
        1024 => (512u32, 10u32, 256u32, 4u32, 2u32),
        _ => (256u32, 9u32, 128u32, 4u32, 2u32),
    };
    let n = half * 2;
    format!(
        "const FFT_N: u32 = {n}u;\n\
         const FFT_HALF: u32 = {half}u;\n\
         const FFT_LOG2: u32 = {log2}u;\n\
         const WG_SIZE: u32 = {wg_size}u;\n\
         const ELEMS_PER_THREAD: u32 = {elems}u;\n\
         const BUTTERFLIES_PER_THREAD: u32 = {bflies}u;\n\
         {BLOOM_FFT_WGSL}"
    )
}

#[inline]
fn bloom_freq_buf_size(fft_n: u32) -> u64 {
    let n = fft_n.max(256) as u64;
    3 * (n / 2) * n * 8
}

fn compose_wgsl(body: &str) -> String {
    let mut s = String::with_capacity(
        PBR_COMMON_WGSL.len()
            + LIGHT_EVAL_COMMON_WGSL.len()
            + SPLAT_ANIM_COMMON_WGSL.len()
            + SURFEL_CLIPMAP_COMMON_WGSL.len()
            + WORLD_RC_COMMON_WGSL.len()
            + body.len()
            + 10,
    );
    s.push_str(PBR_COMMON_WGSL);
    s.push('\n');
    s.push_str(LIGHT_EVAL_COMMON_WGSL);
    s.push('\n');
    s.push_str(SPLAT_ANIM_COMMON_WGSL);
    s.push('\n');
    s.push_str(SURFEL_CLIPMAP_COMMON_WGSL);
    s.push('\n');
    s.push_str(WORLD_RC_COMMON_WGSL);
    s.push('\n');
    s.push_str(body);
    s
}

fn compose_world_rc_wgsl(body: &str) -> String {
    let mut s = String::with_capacity(
        PBR_COMMON_WGSL.len()
            + SURFEL_CLIPMAP_COMMON_WGSL.len()
            + OCTAHEDRAL_COMMON_WGSL.len()
            + WORLD_RC_COMMON_WGSL.len()
            + body.len()
            + 10,
    );
    s.push_str(PBR_COMMON_WGSL);
    s.push('\n');
    s.push_str(SURFEL_CLIPMAP_COMMON_WGSL);
    s.push('\n');
    s.push_str(OCTAHEDRAL_COMMON_WGSL);
    s.push('\n');
    s.push_str(WORLD_RC_COMMON_WGSL);
    s.push('\n');
    s.push_str(body);
    s
}

fn compose_gi_ssr_wgsl(body: &str) -> String {
    let mut s = String::with_capacity(
        PBR_COMMON_WGSL.len()
            + LIGHT_EVAL_COMMON_WGSL.len()
            + SPLAT_ANIM_COMMON_WGSL.len()
            + SURFEL_CLIPMAP_COMMON_WGSL.len()
            + OCTAHEDRAL_COMMON_WGSL.len()
            + HIZ_TRACE_COMMON_WGSL.len()
            + WORLD_RC_COMMON_WGSL.len()
            + body.len()
            + 16,
    );
    s.push_str(PBR_COMMON_WGSL);
    s.push('\n');
    s.push_str(LIGHT_EVAL_COMMON_WGSL);
    s.push('\n');
    s.push_str(SPLAT_ANIM_COMMON_WGSL);
    s.push('\n');
    s.push_str(SURFEL_CLIPMAP_COMMON_WGSL);
    s.push('\n');
    s.push_str(OCTAHEDRAL_COMMON_WGSL);
    s.push('\n');
    s.push_str(HIZ_TRACE_COMMON_WGSL);
    s.push('\n');
    s.push_str(WORLD_RC_COMMON_WGSL);
    s.push('\n');
    s.push_str(body);
    s
}

fn compose_deferred_wgsl(body: &str) -> String {
    let mut s = String::with_capacity(
        PBR_COMMON_WGSL.len()
            + LIGHT_EVAL_COMMON_WGSL.len()
            + VOLUME_SHADOW_COMMON_WGSL.len()
            + SURFEL_CLIPMAP_COMMON_WGSL.len()
            + body.len()
            + 8,
    );
    s.push_str(PBR_COMMON_WGSL);
    s.push('\n');
    s.push_str(LIGHT_EVAL_COMMON_WGSL);
    s.push('\n');
    s.push_str(VOLUME_SHADOW_COMMON_WGSL);
    s.push('\n');
    s.push_str(SURFEL_CLIPMAP_COMMON_WGSL);
    s.push('\n');
    s.push_str(body);
    s
}

fn compose_volume_wgsl(body: &str) -> String {
    let mut s = String::with_capacity(
        LIGHT_EVAL_COMMON_WGSL.len()
            + VOLUME_SHADOW_COMMON_WGSL.len()
            + VOLUME_COMMON_WGSL.len()
            + SURFEL_CLIPMAP_COMMON_WGSL.len()
            + WORLD_RC_COMMON_WGSL.len()
            + body.len()
            + 10,
    );
    s.push_str(LIGHT_EVAL_COMMON_WGSL);
    s.push('\n');
    s.push_str(VOLUME_SHADOW_COMMON_WGSL);
    s.push('\n');
    s.push_str(VOLUME_COMMON_WGSL);
    s.push('\n');
    s.push_str(SURFEL_CLIPMAP_COMMON_WGSL);
    s.push('\n');
    s.push_str(WORLD_RC_COMMON_WGSL);
    s.push('\n');
    s.push_str(body);
    s
}

fn compose_vol_splat_wgsl(body: &str) -> String {
    let mut s = String::with_capacity(VOL_SPLAT_MATH_WGSL.len() + body.len() + 2);
    s.push_str(VOL_SPLAT_MATH_WGSL);
    s.push('\n');
    s.push_str(body);
    s
}

fn compose_vol_splat_shade_wgsl(body: &str) -> String {
    let mut s = String::with_capacity(
        PBR_COMMON_WGSL.len()
            + LIGHT_EVAL_COMMON_WGSL.len()
            + VOLUME_SHADOW_COMMON_WGSL.len()
            + VOLUME_COMMON_WGSL.len()
            + VOL_SPLAT_MATH_WGSL.len()
            + SURFEL_CLIPMAP_COMMON_WGSL.len()
            + body.len()
            + 12,
    );
    s.push_str(PBR_COMMON_WGSL);
    s.push('\n');
    s.push_str(LIGHT_EVAL_COMMON_WGSL);
    s.push('\n');
    s.push_str(VOLUME_SHADOW_COMMON_WGSL);
    s.push('\n');
    s.push_str(VOLUME_COMMON_WGSL);
    s.push('\n');
    s.push_str(VOL_SPLAT_MATH_WGSL);
    s.push('\n');
    s.push_str(SURFEL_CLIPMAP_COMMON_WGSL);
    s.push('\n');
    s.push_str(body);
    s
}

/// Result of a 1x1 GPU pixel pick on the virtual 7-RT Hybrid G-Buffer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PixelPickResult {
    pub pixel: [u32; 2],
    pub hit: bool,
    /// Exact 64-bit ECS `EntityId` resolved in O(1) from RT5 `instance_idx + 1`.
    pub entity_id: u64,
    pub kind_id: u16,
    pub ramp_id: u8,
    pub linear_depth: f32,
    pub world_normal: [f32; 3],
}

/// Virtual handles for the 7-RT Hybrid Material-ID G-Buffer stored on `RgBlackboard`.
#[derive(Copy, Clone, Debug)]
pub struct SceneGBuffer {
    pub albedo: RgTextureId,
    pub normal: RgTextureId,
    pub depth: RgTextureId,
    pub pbr: RgTextureId,
    pub mat_kind: RgTextureId,
    pub instance_id: RgTextureId,
    pub velocity: RgTextureId,
}

/// Imported `GpuSplatPool` buffer handles stored on `RgBlackboard`.
#[derive(Copy, Clone, Debug)]
pub struct ImportedSplatPoolBuffers {
    pub active_splats: RgBufferId,
    pub projected: RgBufferId,
    pub sort_keys: RgBufferId,
    pub sort_vals: RgBufferId,
    pub opaque_vals: RgBufferId,
    pub draw_indirect: RgBufferId,
    pub instances: RgBufferId,
    pub prev_instances: RgBufferId,
    pub splat_instance_ids: RgBufferId,
    pub materials: RgBufferId,
    pub sh_coeffs: RgBufferId,
    pub sh_meta: RgBufferId,
}

/// Stable `PhysicalId`s for static uniforms, textures, samplers, and imported pool slots.
struct StaticPhysicalIds {
    cam_buf: PhysicalId,
    style_buf: PhysicalId,
    style_final_buf: PhysicalId,
    palette_buf: PhysicalId,
    lighting_buf: PhysicalId,
    lights_buf: PhysicalId,
    shadow_slots_buf: PhysicalId,
    shadow_pass_buf: PhysicalId,
    lut_buf: PhysicalId,
    exposure_buf: PhysicalId,
    exposure_state_buf: PhysicalId,
    bloom_buf: PhysicalId,
    bloom_kernel_src_buf: PhysicalId,
    bloom_kernel_freq_buf: PhysicalId,
    bloom_kernel_energy_buf: PhysicalId,
    composite_buf: PhysicalId,
    export_composite_buf: PhysicalId,
    painterly_buf: PhysicalId,
    glyph_ascii_buf: PhysicalId,
    sh_eval_buf: PhysicalId,
    temporal_buf: PhysicalId,
    upscaler_buf: PhysicalId,
    dof_buf: PhysicalId,
    footprint_tex: PhysicalId,
    atlas_sampler: PhysicalId,
    blue_noise_tex: PhysicalId,
    paper_tex: PhysicalId,
    shadow_cmp_sampler: PhysicalId,
    linear_sampler: PhysicalId,
    dir_shadow_tex: PhysicalId,
    local_shadow_atlas_tex: PhysicalId,
    surfel_vol_a: PhysicalId,
    surfel_vol_b: PhysicalId,
    color_lut_tex: PhysicalId,
    black_dummy_tex: PhysicalId,
    white_dummy_tex: PhysicalId,
    vol_pass_buf: PhysicalId,
    vol_dummy_rgba16f: PhysicalId,
    vol_dummy_3d: PhysicalId,
    vol_volumes_buf: PhysicalId,
    vol_sparse_buf: PhysicalId,
    vol_shadow_slots_buf: PhysicalId,
    vol_shadow_m0_tex: PhysicalId,
    vol_shadow_m14_tex: PhysicalId,
    volfog_buf: PhysicalId,
    volfog_scatter_3d: PhysicalId,
    volfog_integrated_3d: PhysicalId,
    vol_sim_vel_a: PhysicalId,
    vol_sim_vel_b: PhysicalId,
    vol_sim_scalar_a: PhysicalId,
    vol_sim_scalar_b: PhysicalId,
    vol_sim_slots_buf: PhysicalId,
    vol_sim_forces_buf: PhysicalId,
    vol_sim_mpm_accum_buf: PhysicalId,
    vol_splat_buf: PhysicalId,
    vol_splat_shadow_buf: PhysicalId,
    output_view: PhysicalId,
    pool_active_splats: PhysicalId,
    pool_projected: PhysicalId,
    pool_sort_keys: PhysicalId,
    pool_sort_vals: PhysicalId,
    pool_opaque_vals: PhysicalId,
    pool_draw_indirect: PhysicalId,
    cluster_vis_clusters: PhysicalId,
    shadow_vis_clusters: PhysicalId,
    pool_instances: PhysicalId,
    pool_prev_instances: PhysicalId,
    pool_splat_instance_ids: PhysicalId,
    pool_materials: PhysicalId,
    pool_sh_coeffs: PhysicalId,
    pool_sh_meta: PhysicalId,
    cpu_sort_staging: PhysicalId,
    retained_materials: PhysicalId,
}

impl StaticPhysicalIds {
    fn new() -> Self {
        Self {
            cam_buf: PhysicalId::next(),
            style_buf: PhysicalId::next(),
            style_final_buf: PhysicalId::next(),
            palette_buf: PhysicalId::next(),
            lighting_buf: PhysicalId::next(),
            lights_buf: PhysicalId::next(),
            shadow_slots_buf: PhysicalId::next(),
            shadow_pass_buf: PhysicalId::next(),
            lut_buf: PhysicalId::next(),
            exposure_buf: PhysicalId::next(),
            exposure_state_buf: PhysicalId::next(),
            bloom_buf: PhysicalId::next(),
            bloom_kernel_src_buf: PhysicalId::next(),
            bloom_kernel_freq_buf: PhysicalId::next(),
            bloom_kernel_energy_buf: PhysicalId::next(),
            composite_buf: PhysicalId::next(),
            export_composite_buf: PhysicalId::next(),
            painterly_buf: PhysicalId::next(),
            glyph_ascii_buf: PhysicalId::next(),
            sh_eval_buf: PhysicalId::next(),
            temporal_buf: PhysicalId::next(),
            upscaler_buf: PhysicalId::next(),
            dof_buf: PhysicalId::next(),
            footprint_tex: PhysicalId::next(),
            atlas_sampler: PhysicalId::next(),
            blue_noise_tex: PhysicalId::next(),
            paper_tex: PhysicalId::next(),
            shadow_cmp_sampler: PhysicalId::next(),
            linear_sampler: PhysicalId::next(),
            dir_shadow_tex: PhysicalId::next(),
            local_shadow_atlas_tex: PhysicalId::next(),
            surfel_vol_a: PhysicalId::next(),
            surfel_vol_b: PhysicalId::next(),
            color_lut_tex: PhysicalId::next(),
            black_dummy_tex: PhysicalId::next(),
            white_dummy_tex: PhysicalId::next(),
            vol_pass_buf: PhysicalId::next(),
            vol_dummy_rgba16f: PhysicalId::next(),
            vol_dummy_3d: PhysicalId::next(),
            vol_volumes_buf: PhysicalId::next(),
            vol_sparse_buf: PhysicalId::next(),
            vol_shadow_slots_buf: PhysicalId::next(),
            vol_shadow_m0_tex: PhysicalId::next(),
            vol_shadow_m14_tex: PhysicalId::next(),
            volfog_buf: PhysicalId::next(),
            volfog_scatter_3d: PhysicalId::next(),
            volfog_integrated_3d: PhysicalId::next(),
            vol_sim_vel_a: PhysicalId::next(),
            vol_sim_vel_b: PhysicalId::next(),
            vol_sim_scalar_a: PhysicalId::next(),
            vol_sim_scalar_b: PhysicalId::next(),
            vol_sim_slots_buf: PhysicalId::next(),
            vol_sim_forces_buf: PhysicalId::next(),
            vol_sim_mpm_accum_buf: PhysicalId::next(),
            vol_splat_buf: PhysicalId::next(),
            vol_splat_shadow_buf: PhysicalId::next(),
            output_view: PhysicalId::next(),
            pool_active_splats: PhysicalId::next(),
            pool_projected: PhysicalId::next(),
            pool_sort_keys: PhysicalId::next(),
            pool_sort_vals: PhysicalId::next(),
            pool_opaque_vals: PhysicalId::next(),
            pool_draw_indirect: PhysicalId::next(),
            cluster_vis_clusters: PhysicalId::next(),
            shadow_vis_clusters: PhysicalId::next(),
            pool_instances: PhysicalId::next(),
            pool_prev_instances: PhysicalId::next(),
            pool_splat_instance_ids: PhysicalId::next(),
            pool_materials: PhysicalId::next(),
            pool_sh_coeffs: PhysicalId::next(),
            pool_sh_meta: PhysicalId::next(),
            cpu_sort_staging: PhysicalId::next(),
            retained_materials: PhysicalId::next(),
        }
    }
}

/// Persistent `96x64x128` (4 cascades x 32^3 x 6 faces) 4-mip `Rgba16Float` 3D texture for Anisotropic Clipmap Surfel Volume.
struct SurfelVolumeTex {
    tex: wgpu::Texture,
    full_view: wgpu::TextureView,
    mip_views: [wgpu::TextureView; 4],
}

impl SurfelVolumeTex {
    fn new(device: &wgpu::Device, label: &str) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: SURFEL_ATLAS_W,
                height: SURFEL_ATLAS_H,
                depth_or_array_layers: SURFEL_ATLAS_D,
            },
            mip_level_count: SURFEL_GRID_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let full_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mip_views = std::array::from_fn(|m| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("surfel_vol_mip"),
                dimension: Some(wgpu::TextureViewDimension::D3),
                base_mip_level: m as u32,
                mip_level_count: Some(1),
                ..Default::default()
            })
        });
        Self {
            tex,
            full_view,
            mip_views,
        }
    }
}

/// Persistent World-Space 3D Radiance Cascades GPU resources (~7.1 MiB, resolution-independent):
///   - Dense Near C3 (128x128x4), C2 (128x128x8), C1 (128x128x16) `Rgba16Float` 3D textures
///   - Ping-pong Near C1 Geomerics L1 SH (64x16x16 `Rgba16Float`)
///   - Ping-pong Full-Scene Far World RC Geomerics L1 SH (64x16x16 `Rgba16Float`, 128 KiB x2, time-sliced Z updates)
///   - Sparse C0 (64^3 lock-free indirection -> up to 32,768 probes) + Geomerics L1 SH storage buffer
struct WorldRcTargets {
    _c3_tex: wgpu::Texture,
    c3_view: wgpu::TextureView,
    c3_pid: PhysicalId,
    _c2_tex: wgpu::Texture,
    c2_view: wgpu::TextureView,
    c2_pid: PhysicalId,
    _c1_tex: wgpu::Texture,
    c1_view: wgpu::TextureView,
    c1_pid: PhysicalId,
    _c1_sh_a_tex: wgpu::Texture,
    c1_sh_a_view: wgpu::TextureView,
    c1_sh_a_pid: PhysicalId,
    _c1_sh_b_tex: wgpu::Texture,
    c1_sh_b_view: wgpu::TextureView,
    c1_sh_b_pid: PhysicalId,
    far_sh_a_tex: wgpu::Texture,
    far_sh_a_view: wgpu::TextureView,
    far_sh_a_pid: PhysicalId,
    far_sh_b_tex: wgpu::Texture,
    far_sh_b_view: wgpu::TextureView,
    far_sh_b_pid: PhysicalId,
    _black_dummy_3d_tex: wgpu::Texture,
    black_dummy_3d_view: wgpu::TextureView,
    black_dummy_3d_pid: PhysicalId,
    c0_indirection_buf: wgpu::Buffer,
    c0_probe_coords_buf: wgpu::Buffer,
    c0_sh_buf: wgpu::Buffer,
    c0_counter_buf: wgpu::Buffer,
    c0_indirect_buf: wgpu::Buffer,
}

impl WorldRcTargets {
    fn create_3d(device: &wgpu::Device, label: &str, w: u32, h: u32, d: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: d,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    #[inline(never)]
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        // C3: 4^3 probes x 32^2 oct -> 128 x 128 x 4; C2: 8^3 x 16^2 -> 128 x 128 x 8; C1: 16^3 x 8^2 -> 128 x 128 x 16
        let (c3_tex, c3_view) = Self::create_3d(device, "world_rc_c3", WRC_C3_DIM * 32, WRC_C3_DIM * 32, WRC_C3_DIM);
        let (c2_tex, c2_view) = Self::create_3d(device, "world_rc_c2", WRC_C2_DIM * 16, WRC_C2_DIM * 16, WRC_C2_DIM);
        let (c1_tex, c1_view) = Self::create_3d(device, "world_rc_c1", WRC_C1_DIM * 8, WRC_C1_DIM * 8, WRC_C1_DIM);
        let (c1_sh_a_tex, c1_sh_a_view) = Self::create_3d(device, "world_rc_c1_sh_a", WRC_C1_DIM * 4, WRC_C1_DIM, WRC_C1_DIM);
        let (c1_sh_b_tex, c1_sh_b_view) = Self::create_3d(device, "world_rc_c1_sh_b", WRC_C1_DIM * 4, WRC_C1_DIM, WRC_C1_DIM);
        let (far_sh_a_tex, far_sh_a_view) = Self::create_3d(device, "world_rc_far_sh_a", WRC_FAR_DIM * 4, WRC_FAR_DIM, WRC_FAR_DIM);
        let (far_sh_b_tex, far_sh_b_view) = Self::create_3d(device, "world_rc_far_sh_b", WRC_FAR_DIM * 4, WRC_FAR_DIM, WRC_FAR_DIM);

        let black_dummy_3d_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("world_rc_black_dummy_3d"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let zero_f16: [u16; 4] = [0, 0, 0, 0];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &black_dummy_3d_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&zero_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let black_dummy_3d_view = black_dummy_3d_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let indir_size = (WRC_C0_DIM * WRC_C0_DIM * WRC_C0_DIM) as usize;
        let indir_init = vec![u32::MAX; indir_size];
        let c0_indirection_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world_rc_c0_indirection"),
                contents: bytemuck::cast_slice(&indir_init),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let c0_probe_coords_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_rc_c0_probe_coords"),
            size: (WRC_MAX_C0_PROBES as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let c0_sh_zero = vec![0u8; (WRC_MAX_C0_PROBES as usize) * 64];
        let c0_sh_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world_rc_c0_sh"),
                contents: &c0_sh_zero,
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let c0_counter_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world_rc_c0_counter"),
                contents: bytemuck::cast_slice(&[0u32; 4]),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let c0_indirect_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("world_rc_c0_indirect"),
                contents: bytemuck::cast_slice(&[1u32, 1u32, 1u32, 0u32]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            },
        );

        Self {
            _c3_tex: c3_tex,
            c3_view,
            c3_pid: PhysicalId::next(),
            _c2_tex: c2_tex,
            c2_view,
            c2_pid: PhysicalId::next(),
            _c1_tex: c1_tex,
            c1_view,
            c1_pid: PhysicalId::next(),
            _c1_sh_a_tex: c1_sh_a_tex,
            c1_sh_a_view,
            c1_sh_a_pid: PhysicalId::next(),
            _c1_sh_b_tex: c1_sh_b_tex,
            c1_sh_b_view,
            c1_sh_b_pid: PhysicalId::next(),
            far_sh_a_tex,
            far_sh_a_view,
            far_sh_a_pid: PhysicalId::next(),
            far_sh_b_tex,
            far_sh_b_view,
            far_sh_b_pid: PhysicalId::next(),
            _black_dummy_3d_tex: black_dummy_3d_tex,
            black_dummy_3d_view,
            black_dummy_3d_pid: PhysicalId::next(),
            c0_indirection_buf,
            c0_probe_coords_buf,
            c0_sh_buf,
            c0_counter_buf,
            c0_indirect_buf,
        }
    }
}

struct WorldRcPipelines {
    clear_pipeline: wgpu::ComputePipeline,
    mark_bgl: wgpu::BindGroupLayout,
    mark_layout_key: LayoutKey,
    mark_pipeline: wgpu::ComputePipeline,
    prep_ind_pipeline: wgpu::ComputePipeline,
    dense_bgl: wgpu::BindGroupLayout,
    dense_layout_key: LayoutKey,
    dense_pipeline: wgpu::ComputePipeline,
    far_bgl: wgpu::BindGroupLayout,
    far_layout_key: LayoutKey,
    far_pipeline: wgpu::ComputePipeline,
    c0_trace_bgl: wgpu::BindGroupLayout,
    c0_trace_layout_key: LayoutKey,
    c0_trace_pipeline: wgpu::ComputePipeline,
    u_bufs: [wgpu::Buffer; 4],
    u_pids: [PhysicalId; 4],
    clear_bg: wgpu::BindGroup,
    prep_ind_bg: wgpu::BindGroup,
}

#[inline(never)]
fn create_world_rc_pipelines(device: &wgpu::Device, targets: &WorldRcTargets) -> WorldRcPipelines {
    let src = compose_world_rc_wgsl(include_str!("../shaders/world_rc.wgsl"));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("world_rc_wgsl"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });

    let clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wrc_clear_bgl"),
        entries: &[
            storage_entry(11, wgpu::ShaderStages::COMPUTE, false),
            storage_entry(12, wgpu::ShaderStages::COMPUTE, false),
        ],
    });
    let clear_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wrc_clear_pl"),
        bind_group_layouts: &[&clear_bgl],
        push_constant_ranges: &[],
    });
    let clear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("wrc_clear_pipeline"),
        layout: Some(&clear_pl),
        module: &shader,
        entry_point: Some("cs_wrc_c0_clear"),
        compilation_options: Default::default(),
        cache: None,
    });

    let mark_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wrc_mark_bgl"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::COMPUTE),
            uniform_entry(3, wgpu::ShaderStages::COMPUTE),
            tex_unfilterable_compute_entry(4),
            tex_unfilterable_compute_entry(5),
            storage_entry(11, wgpu::ShaderStages::COMPUTE, false),
            storage_entry(12, wgpu::ShaderStages::COMPUTE, false),
            storage_entry(14, wgpu::ShaderStages::COMPUTE, false),
        ],
    });
    let mark_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wrc_mark_pl"),
        bind_group_layouts: &[&mark_bgl],
        push_constant_ranges: &[],
    });
    let mark_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("wrc_mark_pipeline"),
        layout: Some(&mark_pl),
        module: &shader,
        entry_point: Some("cs_wrc_c0_mark"),
        compilation_options: Default::default(),
        cache: None,
    });

    let prep_ind_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wrc_prep_ind_bgl"),
        entries: &[
            storage_entry(12, wgpu::ShaderStages::COMPUTE, false),
            storage_entry(13, wgpu::ShaderStages::COMPUTE, false),
        ],
    });
    let prep_ind_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wrc_prep_ind_pl"),
        bind_group_layouts: &[&prep_ind_bgl],
        push_constant_ranges: &[],
    });
    let prep_ind_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("wrc_prep_ind_pipeline"),
        layout: Some(&prep_ind_pl),
        module: &shader,
        entry_point: Some("cs_wrc_c0_prepare_indirect"),
        compilation_options: Default::default(),
        cache: None,
    });

    let dense_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wrc_dense_bgl"),
        entries: &[
            uniform_entry(1, wgpu::ShaderStages::COMPUTE),
            uniform_entry(2, wgpu::ShaderStages::COMPUTE),
            uniform_entry(3, wgpu::ShaderStages::COMPUTE),
            tex_3d_filterable_entry(6, wgpu::ShaderStages::COMPUTE),
            sampler_filter_entry(7, wgpu::ShaderStages::COMPUTE),
            tex_3d_filterable_entry(8, wgpu::ShaderStages::COMPUTE),
            storage_tex_3d_write_entry(9, wgpu::ShaderStages::COMPUTE),
            storage_tex_3d_write_entry(10, wgpu::ShaderStages::COMPUTE),
        ],
    });
    let dense_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wrc_dense_pl"),
        bind_group_layouts: &[&dense_bgl],
        push_constant_ranges: &[],
    });
    let dense_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("wrc_dense_pipeline"),
        layout: Some(&dense_pl),
        module: &shader,
        entry_point: Some("cs_wrc_dense_cascade"),
        compilation_options: Default::default(),
        cache: None,
    });

    let far_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wrc_far_bgl"),
        entries: &[
            uniform_entry(1, wgpu::ShaderStages::COMPUTE),
            uniform_entry(2, wgpu::ShaderStages::COMPUTE),
            uniform_entry(3, wgpu::ShaderStages::COMPUTE),
            tex_3d_filterable_entry(6, wgpu::ShaderStages::COMPUTE),
            sampler_filter_entry(7, wgpu::ShaderStages::COMPUTE),
            tex_3d_filterable_entry(8, wgpu::ShaderStages::COMPUTE),
            storage_tex_3d_write_entry(10, wgpu::ShaderStages::COMPUTE),
        ],
    });
    let far_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wrc_far_pl"),
        bind_group_layouts: &[&far_bgl],
        push_constant_ranges: &[],
    });
    let far_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("wrc_far_pipeline"),
        layout: Some(&far_pl),
        module: &shader,
        entry_point: Some("cs_wrc_far_update"),
        compilation_options: Default::default(),
        cache: None,
    });

    let c0_trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wrc_c0_trace_bgl"),
        entries: &[
            uniform_entry(2, wgpu::ShaderStages::COMPUTE),
            uniform_entry(3, wgpu::ShaderStages::COMPUTE),
            tex_3d_filterable_entry(6, wgpu::ShaderStages::COMPUTE),
            sampler_filter_entry(7, wgpu::ShaderStages::COMPUTE),
            tex_3d_filterable_entry(8, wgpu::ShaderStages::COMPUTE),
            storage_entry(15, wgpu::ShaderStages::COMPUTE, true),
            storage_entry(16, wgpu::ShaderStages::COMPUTE, true),
            storage_entry(17, wgpu::ShaderStages::COMPUTE, false),
        ],
    });
    let c0_trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wrc_c0_trace_pl"),
        bind_group_layouts: &[&c0_trace_bgl],
        push_constant_ranges: &[],
    });
    let c0_trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("wrc_c0_trace_pipeline"),
        layout: Some(&c0_trace_pl),
        module: &shader,
        entry_point: Some("cs_wrc_c0_trace_merge_bake"),
        compilation_options: Default::default(),
        cache: None,
    });

    let u_bufs = std::array::from_fn(|c| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(match c {
                0 => "wrc_u_c0",
                1 => "wrc_u_c1",
                2 => "wrc_u_c2",
                _ => "wrc_u_c3",
            }),
            size: std::mem::size_of::<WorldRcUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let clear_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_clear_bg"),
        layout: &clear_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 11, resource: targets.c0_indirection_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 12, resource: targets.c0_counter_buf.as_entire_binding() },
        ],
    });
    let prep_ind_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_prep_ind_bg"),
        layout: &prep_ind_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 12, resource: targets.c0_counter_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 13, resource: targets.c0_indirect_buf.as_entire_binding() },
        ],
    });
    WorldRcPipelines {
        clear_pipeline,
        mark_bgl,
        mark_layout_key: LayoutKey::next(),
        mark_pipeline,
        prep_ind_pipeline,
        dense_bgl,
        dense_layout_key: LayoutKey::next(),
        dense_pipeline,
        far_bgl,
        far_layout_key: LayoutKey::next(),
        far_pipeline,
        c0_trace_bgl,
        c0_trace_layout_key: LayoutKey::next(),
        c0_trace_pipeline,
        u_bufs,
        u_pids: std::array::from_fn(|_| PhysicalId::next()),
        clear_bg,
        prep_ind_bg,
    }
}

/// Virtual outputs from Phase 3 Lighting, AO, and GI/SSR passes.
#[derive(Copy, Clone, Debug)]
struct Phase3LightingOutputs {
    direct_hdr: RgTextureId,
    ao_bent: RgTextureId,
    scene_hdr: RgTextureId,
    vol_debug: Option<RgTextureId>,
    debug_branch_src: Option<RgTextureId>,
}

fn needs_custom_direct_branch(v: DebugView) -> bool {
    matches!(
        v,
        DebugView::DirectDiffuse
            | DebugView::DirectSpecular
            | DebugView::ShadowCascades
            | DebugView::LightComplexity
            | DebugView::Emissive
    )
}

fn needs_custom_gi_branch(v: DebugView) -> bool {
    matches!(
        v,
        DebugView::IndirectGi
            | DebugView::Reflections
            | DebugView::SkyIbl
            | DebugView::SurfelVct
            | DebugView::WorldRc
            | DebugView::Ssr
            | DebugView::LightingOnly
            | DebugView::DetailLighting
            | DebugView::Clay
    )
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ShEvalUniform {
    counts: [u32; 4],
    params: [f32; 4],
}

#[derive(Copy, Clone)]
struct ShadowMapBundle<'a> {
    dir_tex: &'a wgpu::Texture,
    dir_view: &'a wgpu::TextureView,
    dir_static_tex: &'a wgpu::Texture,
    dir_static_view: &'a wgpu::TextureView,
    dir_gen: u64,
    dir_res: u32,
    local_tex: &'a wgpu::Texture,
    local_view: &'a wgpu::TextureView,
    local_static_tex: &'a wgpu::Texture,
    local_static_view: &'a wgpu::TextureView,
}

struct FramePrep {
    cpu_draw_count: Option<(u32, u32)>,
    dir_jobs: Vec<ShadowDrawJob>,
    local_jobs: Vec<ShadowDrawJob>,
    shadow_dirty: bool,
    shadow_static_dirty: bool,
    shadow_static_ranges: Vec<std::ops::Range<u32>>,
    shadow_dynamic_ranges: Vec<std::ops::Range<u32>>,
    run_surfel_gi: bool,
    surfel_update_mask: u32,
    run_world_rc: bool,
    surfel_ping: bool,
    wrc_ping: bool,
    wrc_far_ping: bool,
    far_rc_z_count: u32,
    splat_count: u32,
    cluster_count: u32,
    lut_dirty: bool,
    bloom_active: bool,
    bloom_kernel_dirty: bool,
    bloom_roi: BloomRoi,
    volumes_active: bool,
    fog_active: bool,
    vol_shadows_dirty: bool,
    vol_shadow_slot_count: u32,
    vol_shadow_max_res: u32,
    sim_fluid_active: bool,
    sim_mpm_active: bool,
    sim_needs_clear: bool,
    sim_in_ping: bool,
    sim_after_fluid_ping: bool,
    sim_final_ping: bool,
    vol_splats_active: bool,
    vol_splat_blend: VolSplatBlendMode,
    vol_shadow_slot_rects: Vec<[u32; 4]>,
    compare_mode: DebugCompareMode,
    pipeline_mode: StylizationPipelineMode,
    normal_filter_mode: NormalFilterMode,
    opaque_earlyz_active: bool,
    cluster_cull_active: bool,
    glyph_ascii_atlas_slot: String,
    dir_cookie_slot: String,
    sh_eval_active: bool,
    render_w: u32,
    render_h: u32,
    upscaler_mode: UpscalerMode,
    rcas_active: bool,
    dof_mode: DofMode,
    dof_stage: DofStage,
    output_w: u32,
    output_h: u32,
}

#[derive(Copy, Clone)]
struct TemporalHistoryGpuRefs<'a> {
    prev_view: &'a wgpu::TextureView,
    prev_id: PhysicalId,
    next_view: &'a wgpu::TextureView,
    next_id: PhysicalId,
    width: u32,
    height: u32,
    tex_gen: u64,
}

struct TemporalHistoryPair {
    width: u32,
    height: u32,
    _tex: [wgpu::Texture; 2],
    view: [wgpu::TextureView; 2],
    id: [PhysicalId; 2],
    ping: usize,
    valid: bool,
    tex_gen: u64,
}

impl TemporalHistoryPair {
    fn create(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let make = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: VirtualTargets::SCENE_HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view, PhysicalId::next())
        };
        let (t0, v0, i0) = make("temporal_history_a");
        let (t1, v1, i1) = make("temporal_history_b");
        Self {
            width: width.max(1),
            height: height.max(1),
            _tex: [t0, t1],
            view: [v0, v1],
            id: [i0, i1],
            ping: 0,
            valid: false,
            tex_gen: 1,
        }
    }

    fn gpu_refs(&self) -> TemporalHistoryGpuRefs<'_> {
        let prev = self.ping & 1;
        let next = prev ^ 1;
        TemporalHistoryGpuRefs {
            prev_view: &self.view[prev],
            prev_id: self.id[prev],
            next_view: &self.view[next],
            next_id: self.id[next],
            width: self.width,
            height: self.height,
            tex_gen: self.tex_gen,
        }
    }

    fn advance(&mut self) {
        self.ping ^= 1;
        self.valid = true;
    }

    fn reset(&mut self) {
        self.ping = 0;
        self.valid = false;
        self.tex_gen = self.tex_gen.wrapping_add(1).max(1);
    }
}

/// Borrowed persistent FFT Convolution Bloom kernel GPU buffers passed into `build_resolve_pass`.
#[derive(Copy, Clone)]
struct BloomKernelGpuRefs<'a> {
    src_buf: &'a wgpu::Buffer,
    src_gen: u64,
    freq_buf: &'a wgpu::Buffer,
    freq_gen: u64,
    energy_buf: &'a wgpu::Buffer,
}

#[derive(Copy, Clone)]
struct PainterlyHistoryGpuRefs<'a> {
    prev_color_view: &'a wgpu::TextureView,
    prev_color_id: PhysicalId,
    prev_height_view: &'a wgpu::TextureView,
    prev_height_id: PhysicalId,
    next_color_view: &'a wgpu::TextureView,
    next_color_id: PhysicalId,
    next_height_view: &'a wgpu::TextureView,
    next_height_id: PhysicalId,
    width: u32,
    height: u32,
    tex_gen: u64,
}

struct PainterlyHistoryPair {
    width: u32,
    height: u32,
    _color_tex: [wgpu::Texture; 2],
    color_view: [wgpu::TextureView; 2],
    color_id: [PhysicalId; 2],
    _height_tex: [wgpu::Texture; 2],
    height_view: [wgpu::TextureView; 2],
    height_id: [PhysicalId; 2],
    ping: usize,
    valid: bool,
    tex_gen: u64,
}

impl PainterlyHistoryPair {
    fn create(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let make = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: VirtualTargets::SCENE_HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view, PhysicalId::next())
        };
        let (c0, cv0, ci0) = make("painterly_hist_color_a");
        let (c1, cv1, ci1) = make("painterly_hist_color_b");
        let (h0, hv0, hi0) = make("painterly_hist_height_a");
        let (h1, hv1, hi1) = make("painterly_hist_height_b");
        Self {
            width: width.max(1),
            height: height.max(1),
            _color_tex: [c0, c1],
            color_view: [cv0, cv1],
            color_id: [ci0, ci1],
            _height_tex: [h0, h1],
            height_view: [hv0, hv1],
            height_id: [hi0, hi1],
            ping: 0,
            valid: false,
            tex_gen: 1,
        }
    }

    fn gpu_refs(&self) -> PainterlyHistoryGpuRefs<'_> {
        let prev = self.ping & 1;
        let next = prev ^ 1;
        PainterlyHistoryGpuRefs {
            prev_color_view: &self.color_view[prev],
            prev_color_id: self.color_id[prev],
            prev_height_view: &self.height_view[prev],
            prev_height_id: self.height_id[prev],
            next_color_view: &self.color_view[next],
            next_color_id: self.color_id[next],
            next_height_view: &self.height_view[next],
            next_height_id: self.height_id[next],
            width: self.width,
            height: self.height,
            tex_gen: self.tex_gen,
        }
    }

    fn advance(&mut self) {
        self.ping ^= 1;
        self.valid = true;
    }

    fn reset(&mut self) {
        self.ping = 0;
        self.valid = false;
        self.tex_gen = self.tex_gen.wrapping_add(1).max(1);
    }
}

/// Size-specialized (`256`, `512`, or `1024`) compute pipelines for FFT Convolution Bloom.
struct BloomFftTierPipelines {
    kernel_resample_hfft: wgpu::ComputePipeline,
    kernel_energy_reduce: wgpu::ComputePipeline,
    kernel_vfft_normalize: wgpu::ComputePipeline,
    prefilter_hfft: wgpu::ComputePipeline,
    vfft_convolve_vifft: wgpu::ComputePipeline,
    hifft_crop: wgpu::ComputePipeline,
}

/// Complete UE5-style FFT Convolution Bloom compute pipeline set (WebGPU `Limits::default()` compliant).
struct BloomFftPipelines {
    kernel_resample_bgl: wgpu::BindGroupLayout,
    kernel_resample_layout_key: LayoutKey,
    kernel_energy_bgl: wgpu::BindGroupLayout,
    kernel_energy_layout_key: LayoutKey,
    kernel_vfft_bgl: wgpu::BindGroupLayout,
    kernel_vfft_layout_key: LayoutKey,
    prefilter_bgl: wgpu::BindGroupLayout,
    prefilter_layout_key: LayoutKey,
    convolve_bgl: wgpu::BindGroupLayout,
    convolve_layout_key: LayoutKey,
    hifft_bgl: wgpu::BindGroupLayout,
    hifft_layout_key: LayoutKey,
    tier_256: BloomFftTierPipelines,
    tier_512: BloomFftTierPipelines,
    tier_1024: BloomFftTierPipelines,
}

impl BloomFftPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let kernel_resample_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bloom_fft_kernel_resample_bgl"),
                entries: &[
                    uniform_entry(0, cs),
                    storage_entry(4, cs, true),
                    storage_entry(5, cs, false),
                ],
            });
        let kernel_energy_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bloom_fft_kernel_energy_bgl"),
                entries: &[
                    uniform_entry(0, cs),
                    storage_entry(6, cs, true),
                    storage_entry(7, cs, false),
                ],
            });
        let kernel_vfft_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bloom_fft_kernel_vfft_bgl"),
                entries: &[
                    uniform_entry(0, cs),
                    storage_entry(5, cs, false),
                    storage_entry(8, cs, true),
                ],
            });
        let prefilter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_fft_prefilter_bgl"),
            entries: &[
                uniform_entry(0, cs),
                storage_entry(1, cs, true),
                tex_2d_filterable_entry(2, cs),
                sampler_filter_entry(3, cs),
                storage_entry(5, cs, false),
            ],
        });
        let convolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_fft_convolve_bgl"),
            entries: &[
                uniform_entry(0, cs),
                storage_entry(5, cs, false),
                storage_entry(6, cs, true),
            ],
        });
        let hifft_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_fft_hifft_bgl"),
            entries: &[
                uniform_entry(0, cs),
                storage_entry(6, cs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: VirtualTargets::SCENE_HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let make_pl = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            })
        };
        let kernel_resample_pl = make_pl("bloom_fft_kernel_resample_pl", &kernel_resample_bgl);
        let kernel_energy_pl = make_pl("bloom_fft_kernel_energy_pl", &kernel_energy_bgl);
        let kernel_vfft_pl = make_pl("bloom_fft_kernel_vfft_pl", &kernel_vfft_bgl);
        let prefilter_pl = make_pl("bloom_fft_prefilter_pl", &prefilter_bgl);
        let convolve_pl = make_pl("bloom_fft_convolve_pl", &convolve_bgl);
        let hifft_pl = make_pl("bloom_fft_hifft_pl", &hifft_bgl);

        let build_tier = |n: u32| -> BloomFftTierPipelines {
            let src = compose_bloom_fft_wgsl(n);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("bloom_fft_{n}_wgsl")),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let make_cp = |name: &str, pl: &wgpu::PipelineLayout, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("{name}_{n}")),
                    layout: Some(pl),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            BloomFftTierPipelines {
                kernel_resample_hfft: make_cp(
                    "bloom_kernel_resample_hfft",
                    &kernel_resample_pl,
                    "cs_bloom_kernel_resample_hfft",
                ),
                kernel_energy_reduce: make_cp(
                    "bloom_kernel_energy_reduce",
                    &kernel_energy_pl,
                    "cs_bloom_kernel_energy_reduce",
                ),
                kernel_vfft_normalize: make_cp(
                    "bloom_kernel_vfft_normalize",
                    &kernel_vfft_pl,
                    "cs_bloom_kernel_vfft_normalize",
                ),
                prefilter_hfft: make_cp(
                    "bloom_prefilter_hfft",
                    &prefilter_pl,
                    "cs_bloom_prefilter_hfft",
                ),
                vfft_convolve_vifft: make_cp(
                    "bloom_vfft_convolve_vifft",
                    &convolve_pl,
                    "cs_bloom_vfft_convolve_vifft",
                ),
                hifft_crop: make_cp("bloom_hifft_crop", &hifft_pl, "cs_bloom_hifft_crop"),
            }
        };

        let tier_256 = build_tier(256);
        let tier_512 = build_tier(512);
        let tier_1024 = build_tier(1024);

        Self {
            kernel_resample_bgl,
            kernel_resample_layout_key: LayoutKey::next(),
            kernel_energy_bgl,
            kernel_energy_layout_key: LayoutKey::next(),
            kernel_vfft_bgl,
            kernel_vfft_layout_key: LayoutKey::next(),
            prefilter_bgl,
            prefilter_layout_key: LayoutKey::next(),
            convolve_bgl,
            convolve_layout_key: LayoutKey::next(),
            hifft_bgl,
            hifft_layout_key: LayoutKey::next(),
            tier_256,
            tier_512,
            tier_1024,
        }
    }

    #[inline]
    fn tier(&self, fft_n: u32) -> &BloomFftTierPipelines {
        match fft_n {
            256 => &self.tier_256,
            1024 => &self.tier_1024,
            _ => &self.tier_512,
        }
    }
}

/// Immutable-during-execution pipelines, layouts, static LUTs, and uniform buffers.
struct StaticPipelines {
    output_format: wgpu::TextureFormat,
    ids: StaticPhysicalIds,

    cam_buf: wgpu::Buffer,
    style_buf: wgpu::Buffer,
    style_final_buf: wgpu::Buffer,
    palette_buf: wgpu::Buffer,
    lighting_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    shadow_slots_buf: wgpu::Buffer,
    shadow_pass_buf: wgpu::Buffer,
    lut_buf: wgpu::Buffer,
    exposure_buf: wgpu::Buffer,
    exposure_state_buf: wgpu::Buffer,
    bloom_buf: wgpu::Buffer,
    composite_buf: wgpu::Buffer,
    export_composite_buf: wgpu::Buffer,
    painterly_buf: wgpu::Buffer,
    glyph_ascii_buf: wgpu::Buffer,
    sh_eval_buf: wgpu::Buffer,
    temporal_buf: wgpu::Buffer,
    upscaler_buf: wgpu::Buffer,
    dof_buf: wgpu::Buffer,
    vol_pass_buf: wgpu::Buffer,
    vol_splat_buf: wgpu::Buffer,
    vol_splat_shadow_buf: wgpu::Buffer,

    _footprint_tex: wgpu::Texture,
    footprint_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    _blue_noise_tex: wgpu::Texture,
    blue_noise_view: wgpu::TextureView,
    _paper_tex: wgpu::Texture,
    paper_view: wgpu::TextureView,
    shadow_cmp_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    _color_lut_tex: wgpu::Texture,
    color_lut_view: wgpu::TextureView,
    _black_dummy_tex: wgpu::Texture,
    black_dummy_view: wgpu::TextureView,
    _white_dummy_tex: wgpu::Texture,
    white_dummy_view: wgpu::TextureView,
    _vol_dummy_rgba16f_tex: wgpu::Texture,
    vol_dummy_rgba16f_view: wgpu::TextureView,
    _vol_dummy_3d_tex: wgpu::Texture,
    vol_dummy_3d_view: wgpu::TextureView,
    _vol_shadow_m0_tex: wgpu::Texture,
    vol_shadow_m0_view: wgpu::TextureView,
    _vol_shadow_m14_tex: wgpu::Texture,
    vol_shadow_m14_view: wgpu::TextureView,
    volfog_buf: wgpu::Buffer,
    _volfog_scatter_3d_tex: wgpu::Texture,
    volfog_scatter_3d_view: wgpu::TextureView,
    _volfog_integrated_3d_tex: wgpu::Texture,
    volfog_integrated_3d_view: wgpu::TextureView,
    vol_sim: DynamicVolumePool,

    project_bgl: wgpu::BindGroupLayout,
    project_layout_key: LayoutKey,
    project_pipeline: wgpu::ComputePipeline,
    project_clustered_pipeline: wgpu::ComputePipeline,

    occlusion_hiz: OcclusionHiZ,
    cluster_culler: GpuClusterCuller,
    shadow_culler: GpuShadowClusterCuller,

    sh_eval_bgl: wgpu::BindGroupLayout,
    sh_eval_layout_key: LayoutKey,
    sh_eval_pipeline: wgpu::ComputePipeline,

    vol_splat_fixup_bgl: wgpu::BindGroupLayout,
    vol_splat_fixup_layout_key: LayoutKey,
    vol_splat_fixup_pipeline: wgpu::ComputePipeline,

    radix_sorter: GpuRadixSorter,

    raster_bgl: wgpu::BindGroupLayout,
    raster_layout_key: LayoutKey,
    raster_pipeline: wgpu::RenderPipeline,
    raster_opaque_earlyz_pipeline: wgpu::RenderPipeline,
    raster_translucent_depth_tested_pipeline: wgpu::RenderPipeline,

    splat_depth_prepass_bgl: wgpu::BindGroupLayout,
    splat_depth_prepass_layout_key: LayoutKey,
    splat_depth_prepass_pipeline: wgpu::RenderPipeline,

    normal_ewa_accum_bgl: wgpu::BindGroupLayout,
    normal_ewa_accum_layout_key: LayoutKey,
    normal_ewa_accum_pipeline: wgpu::RenderPipeline,

    normal_ewa_resolve_bgl: wgpu::BindGroupLayout,
    normal_ewa_resolve_layout_key: LayoutKey,
    normal_ewa_resolve_pipeline: wgpu::RenderPipeline,

    normal_bilateral_bgl: wgpu::BindGroupLayout,
    normal_bilateral_layout_key: LayoutKey,
    normal_bilateral_pipeline: wgpu::RenderPipeline,

    // Phase 3 pipelines
    cluster_froxel_bgl: wgpu::BindGroupLayout,
    cluster_froxel_layout_key: LayoutKey,
    cluster_froxel_pipeline: wgpu::ComputePipeline,

    splat_shadow_bgl: wgpu::BindGroupLayout,
    splat_shadow_layout_key: LayoutKey,
    splat_shadow_pipeline: wgpu::RenderPipeline,
    splat_shadow_clustered_pipeline: wgpu::RenderPipeline,

    virtual_hiz_bgl: wgpu::BindGroupLayout,
    virtual_hiz_layout_key: LayoutKey,
    virtual_hiz_base_pipeline: wgpu::RenderPipeline,
    virtual_hiz_down_pipeline: wgpu::RenderPipeline,

    surfel_clear_bgl: wgpu::BindGroupLayout,
    surfel_clear_layout_key: LayoutKey,
    surfel_clear_pipeline: wgpu::ComputePipeline,

    surfel_inject_bgl: wgpu::BindGroupLayout,
    surfel_inject_layout_key: LayoutKey,
    surfel_inject_pipeline: wgpu::ComputePipeline,

    surfel_resolve_bgl: wgpu::BindGroupLayout,
    surfel_resolve_layout_key: LayoutKey,
    surfel_resolve_pipeline: wgpu::ComputePipeline,

    surfel_mipgen_bgl: wgpu::BindGroupLayout,
    surfel_mipgen_layout_key: LayoutKey,
    surfel_mipgen_pipeline: wgpu::ComputePipeline,

    hybrid_ao_bgl: wgpu::BindGroupLayout,
    hybrid_ao_layout_key: LayoutKey,
    hybrid_ao_pipeline: wgpu::RenderPipeline,

    deferred_pbr_bgl: wgpu::BindGroupLayout,
    deferred_pbr_vol_bgl: wgpu::BindGroupLayout,
    deferred_pbr_layout_key: LayoutKey,
    deferred_pbr_vol_layout_key: LayoutKey,
    deferred_pbr_pipeline: wgpu::RenderPipeline,

    gi_ssr_bgl: wgpu::BindGroupLayout,
    gi_ssr_layout_key: LayoutKey,
    gi_ssr_pipeline: wgpu::RenderPipeline,
    world_rc: WorldRcPipelines,
    gpu_profiler: GpuTimestampProfiler,

    // Phase 4 pipelines (Color Management 32^3 LUT, EV100 Auto-Exposure, FFT Convolution Bloom, 2-Mode Composite)
    combine_lut_bgl: wgpu::BindGroupLayout,
    combine_lut_layout_key: LayoutKey,
    combine_lut_pipeline: wgpu::ComputePipeline,

    hist_clear_bgl: wgpu::BindGroupLayout,
    hist_clear_layout_key: LayoutKey,
    hist_clear_pipeline: wgpu::ComputePipeline,

    hist_build_bgl: wgpu::BindGroupLayout,
    hist_build_layout_key: LayoutKey,
    hist_build_pipeline: wgpu::ComputePipeline,

    eye_adapt_bgl: wgpu::BindGroupLayout,
    eye_adapt_layout_key: LayoutKey,
    eye_adapt_pipeline: wgpu::ComputePipeline,

    bloom_fft: BloomFftPipelines,

    pixel_stylize_bgl: wgpu::BindGroupLayout,
    pixel_stylize_layout_key: LayoutKey,
    pixel_stylize_pipeline: wgpu::RenderPipeline,

    // 3DGS-Native Painterly Impasto pipelines
    painterly_tensor_bgl: wgpu::BindGroupLayout,
    painterly_tensor_layout_key: LayoutKey,
    painterly_tensor_pipeline: wgpu::ComputePipeline,

    painterly_bg_bgl: wgpu::BindGroupLayout,
    painterly_bg_layout_key: LayoutKey,
    painterly_bg_pipeline: wgpu::RenderPipeline,

    painterly_splat_bgl: wgpu::BindGroupLayout,
    painterly_splat_layout_key: LayoutKey,
    painterly_splat_pipeline: wgpu::RenderPipeline,

    painterly_resolve_bgl: wgpu::BindGroupLayout,
    painterly_resolve_layout_key: LayoutKey,
    painterly_resolve_pipeline: wgpu::RenderPipeline,

    painterly_history_blend_bgl: wgpu::BindGroupLayout,
    painterly_history_blend_layout_key: LayoutKey,
    painterly_history_blend_pipeline: wgpu::RenderPipeline,

    // 3DGS-Native Screen-Space Glyph / ASCII pipeline
    glyph_ascii_bgl: wgpu::BindGroupLayout,
    glyph_ascii_layout_key: LayoutKey,
    glyph_ascii_pipeline: wgpu::RenderPipeline,

    temporal_upscale_bgl: wgpu::BindGroupLayout,
    taa_resolve_layout_key: LayoutKey,
    taa_resolve_pipeline: wgpu::RenderPipeline,
    fsr2_temporal_layout_key: LayoutKey,
    fsr2_temporal_pipeline: wgpu::RenderPipeline,

    fsr_easu_bgl: wgpu::BindGroupLayout,
    fsr_easu_layout_key: LayoutKey,
    fsr_easu_pipeline: wgpu::RenderPipeline,

    fsr_rcas_bgl: wgpu::BindGroupLayout,
    fsr_rcas_layout_key: LayoutKey,
    fsr_rcas_pipeline: wgpu::RenderPipeline,

    dof_coc_bgl: wgpu::BindGroupLayout,
    dof_coc_layout_key: LayoutKey,
    dof_coc_pipeline: wgpu::RenderPipeline,

    dof_gather_bgl: wgpu::BindGroupLayout,
    dof_gather_layout_key: LayoutKey,
    dof_gather_pipeline: wgpu::RenderPipeline,

    dof_combine_bgl: wgpu::BindGroupLayout,
    dof_combine_layout_key: LayoutKey,
    dof_combine_pipeline: wgpu::RenderPipeline,

    final_composite_bgl: wgpu::BindGroupLayout,
    final_composite_layout_key: LayoutKey,
    final_composite_pipeline: wgpu::RenderPipeline,
    export_final_composite_pipeline: wgpu::RenderPipeline,

    debug_resolve_bgl: wgpu::BindGroupLayout,
    debug_resolve_layout_key: LayoutKey,
    debug_resolve_pipeline: wgpu::RenderPipeline,
    export_debug_resolve_pipeline: wgpu::RenderPipeline,

    lighting_debug_bgl: wgpu::BindGroupLayout,
    lighting_debug_layout_key: LayoutKey,
    lighting_debug_pipeline: wgpu::RenderPipeline,
    export_lighting_debug_pipeline: wgpu::RenderPipeline,

    // Smolder Volume pipelines (Phase 2 & Phase 3)
    vol_cull_bgl: wgpu::BindGroupLayout,
    vol_cull_layout_key: LayoutKey,
    vol_cull_pipeline: wgpu::ComputePipeline,

    vol_raymarch_bgl0: wgpu::BindGroupLayout,
    vol_raymarch_bgl1: wgpu::BindGroupLayout,
    vol_raymarch_layout0_key: LayoutKey,
    vol_raymarch_layout1_key: LayoutKey,
    vol_raymarch_pipeline: wgpu::ComputePipeline,

    vol_shadow_gen_bgl: wgpu::BindGroupLayout,
    vol_shadow_gen_layout_key: LayoutKey,
    vol_shadow_gen_pipeline: wgpu::ComputePipeline,

    // Phase 4 Global Froxel Volumetric Fog pipelines
    volfog_inject_bgl0: wgpu::BindGroupLayout,
    volfog_inject_bgl1: wgpu::BindGroupLayout,
    volfog_inject_layout0_key: LayoutKey,
    volfog_inject_layout1_key: LayoutKey,
    volfog_inject_pipeline: wgpu::ComputePipeline,

    volfog_integrate_bgl: wgpu::BindGroupLayout,
    volfog_integrate_layout_key: LayoutKey,
    volfog_integrate_pipeline: wgpu::ComputePipeline,

    // Phase 5 Real-Time GPU 3D Fluid/Smoke Simulation & MLS-MPM Particle Injection pipelines
    vol_fluid_bgl: wgpu::BindGroupLayout,
    vol_fluid_layout_key: LayoutKey,
    vol_fluid_clear_pipeline: wgpu::ComputePipeline,
    vol_fluid_emit_pipeline: wgpu::ComputePipeline,
    vol_fluid_div_pipeline: wgpu::ComputePipeline,
    vol_fluid_jacobi_pipeline: wgpu::ComputePipeline,
    vol_fluid_advect_pipeline: wgpu::ComputePipeline,

    vol_mpm_bgl: wgpu::BindGroupLayout,
    vol_mpm_layout_key: LayoutKey,
    vol_mpm_clear_pipeline: wgpu::ComputePipeline,
    vol_mpm_splat_pipeline: wgpu::ComputePipeline,
    vol_mpm_resolve_pipeline: wgpu::ComputePipeline,

    // Track B: Native Volumetric Gaussian pipelines (Phase B)
    vol_splat_shade_bgl0: wgpu::BindGroupLayout,
    vol_splat_shade_bgl1: wgpu::BindGroupLayout,
    vol_splat_shade_layout0_key: LayoutKey,
    vol_splat_shade_layout1_key: LayoutKey,
    vol_splat_shade_pipeline: wgpu::ComputePipeline,

    vol_splat_raster_bgl: wgpu::BindGroupLayout,
    vol_splat_raster_layout_key: LayoutKey,
    vol_splat_raster_pipeline: wgpu::RenderPipeline,

    vol_splat_stoch_bgl: wgpu::BindGroupLayout,
    vol_splat_stoch_layout_key: LayoutKey,
    vol_splat_stoch_pipeline: wgpu::RenderPipeline,

    vol_stoch_resolve_bgl: wgpu::BindGroupLayout,
    vol_stoch_resolve_layout_key: LayoutKey,
    vol_splat_stoch_resolve_pipeline: wgpu::ComputePipeline,

    vol_dual_comp_bgl: wgpu::BindGroupLayout,
    vol_dual_comp_layout_key: LayoutKey,
    vol_dual_composite_pipeline: wgpu::ComputePipeline,

    // Phase C: Bidirectional 4-Moment MBOIT Volumetric Gaussian Shadow Caster
    vol_splat_shadow_bgl: wgpu::BindGroupLayout,
    vol_splat_shadow_layout_key: LayoutKey,
    vol_splat_shadow_pipeline: wgpu::RenderPipeline,
}

#[derive(Clone, Debug)]
pub struct PendingRttUi {
    pub target_slot: String,
    pub width: u32,
    pub height: u32,
    pub vertices: Vec<engine_ui::UiQuadVertex>,
    pub indices: Vec<u32>,
}

/// Pure WebGPU Pixel Gaussian Splat + UE 5.9 PBR Deferred Renderer powered by RenderGraph.
/// Consumes `&GpuSplatPool` zero-copy (shared seamlessly with `engine-physics-mpm`).
pub struct SplatRenderer {
    res: StaticPipelines,
    virtual_w: u32,
    virtual_h: u32,

    rg_pool: TransientResourcePool,
    bind_cache: BindGroupCache,
    extracted: ExtractedTargets,
    last_graph_stats: GraphStats,
    last_pool_stats: TransientPoolStats,

    // Phase 3 live scene lighting, dirty-cached shadows & persistent multi-bounce Surfel GI volume
    scene_lighting: SceneLightingInput,
    dir_shadow_res: u32,
    dir_shadow_gen: u64,
    dir_shadow_tex: wgpu::Texture,
    dir_shadow_view: wgpu::TextureView,
    dir_shadow_static_tex: wgpu::Texture,
    dir_shadow_static_view: wgpu::TextureView,
    local_shadow_atlas_tex: wgpu::Texture,
    local_shadow_atlas_view: wgpu::TextureView,
    local_shadow_static_tex: wgpu::Texture,
    local_shadow_static_view: wgpu::TextureView,
    shadow_maps_never_rendered: bool,
    last_shadow_signature: u64,
    last_static_shadow_ver: (u64, u64),
    last_dynamic_shadow_ver: u64,
    last_had_dynamic_shadows: bool,
    last_shadow_pass_ran: bool,
    surfel_vol_a: SurfelVolumeTex,
    surfel_vol_b: SurfelVolumeTex,
    surfel_ping: bool,
    prev_surfel_cascades: [[f32; 4]; 4],
    surfel_ready: bool,
    wrc_targets: WorldRcTargets,
    wrc_ping: bool,
    prev_wrc_bounds: [f32; 4],
    wrc_ready: bool,
    wrc_far_ping: bool,
    wrc_far_ready: bool,
    wrc_far_slice_cursor: u32,
    cached_far_bounds: CachedSceneFarBounds,
    gi_static_frames: u32,
    gi_burst_frames: u32,
    last_gi_scene_sig: u64,
    last_gi_pool_gen: u64,
    frame_counter: u64,

    // Phase 4 dirty-cached 32^3 Color LUT, exposure history, & FFT Convolution Bloom kernel state
    lut_never_baked: bool,
    last_lut_signature: u64,
    last_lut_pass_ran: bool,
    last_elapsed_time: f32,
    last_bloom_active: bool,
    last_bloom_roi: BloomRoi,
    bloom_kernel_src_buf: wgpu::Buffer,
    bloom_kernel_src_dims: (u32, u32),
    bloom_kernel_src_sig: u64,
    bloom_kernel_src_gen: u64,
    bloom_kernel_freq_buf: wgpu::Buffer,
    bloom_kernel_freq_n: u32,
    bloom_kernel_freq_gen: u64,
    bloom_kernel_energy_buf: wgpu::Buffer,
    bloom_kernel_never_baked: bool,
    last_bloom_kernel_sig: u64,
    last_bloom_kernel_pass_ran: bool,

    // Smolder Volume state (Phase 2+)
    scene_volumes: SceneVolumeInput,
    vol_pool: GpuVolumePool,
    last_volumes_active: bool,
    last_pipeline_mode: StylizationPipelineMode,
    last_fog_active: bool,
    vol_shadows_never_rendered: bool,
    last_vol_shadow_signature: u64,
    last_vol_shadow_pass_ran: bool,
    vol_sim_ping: bool,
    vol_sim_needs_clear: bool,
    vol_sim_step: u32,
    pending_fluid_impulses: Vec<FluidForceGpu>,

    bound_pool_generation: u64,
    bound_padded_count: u32,
    last_splat_counts: (u32, u32),
    last_debug_view: DebugView,
    last_compare_mode: DebugCompareMode,
    /// Snapshot of `pool.instances_cpu[i].entity_id()` for O(1) exact 64-bit GPU picking from RT5 (`R32Uint`).
    last_instance_entity_ids: Vec<u64>,
    /// Retained copy of `MaterialGpu[]` so immutable `&self` `render_resolved_rgba8` / `export_png` has live material modes.
    retained_materials_buf: wgpu::Buffer,
    retained_materials_cap: u32,
    retained_materials_write_ver: u64,

    cpu_sort_staging_buf: wgpu::Buffer,
    cpu_sort_staging_cap: u32,
    cpu_sort_staging_gen: u64,
    cpu_sorted_indices: Vec<u32>,
    ui_overlay_live: crate::ui_overlay::UiOverlayRenderer,
    ui_overlay_export: crate::ui_overlay::UiOverlayRenderer,
    pending_ui_verts: Vec<engine_ui::UiQuadVertex>,
    pending_ui_indices: Vec<u32>,
    dynamic_textures: DynamicTexturePool,
    scene_textured_surfaces: Vec<SceneTexturedSurfaceItem>,
    pending_rtt_ui: Vec<PendingRttUi>,
    textured_surface_res: TexturedSurfacePassResources,
    custom_graphs: CustomRenderGraphRuntime,
    custom_graphs_persistent_dirty: bool,
    painterly_history: Option<PainterlyHistoryPair>,
    temporal_history: Option<TemporalHistoryPair>,
    temporal_frame_idx: u32,
    prev_upscaler_mode: UpscalerMode,
    prev_render_dims: (u32, u32),
    prev_cam_eye: glam::Vec3,
    prev_cam_forward: glam::Vec3,
    prev_jitter_px: [f32; 2],
    has_prev_frame: bool,
    prev_view_proj: glam::Mat4,
    prev_frame_time: f32,
    resolved_dir_cookie_slot: Option<String>,
    pub last_visible_estimate: u32,
}

impl SplatRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        win_w: u32,
        win_h: u32,
        pixel_scale: u32,
        initial_palette: &PalettePreset,
        settings: &RenderSettings,
    ) -> Self {
        let virtual_w = (win_w / pixel_scale.max(1)).max(32);
        let virtual_h = (win_h / pixel_scale.max(1)).max(32);

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cam_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let style_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("style_uniform"),
            size: std::mem::size_of::<StyleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let style_final_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("style_final_uniform"),
            size: std::mem::size_of::<StyleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let palette_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette_uniform"),
            size: std::mem::size_of::<PaletteUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pal_u = initial_palette.to_uniform(settings.use_color_ramps);
        queue.write_buffer(&palette_buf, 0, bytemuck::bytes_of(&pal_u));

        let lighting_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting_uniform"),
            size: std::mem::size_of::<LightingUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_local_lights"),
            size: ((MAX_LOCAL_LIGHTS + 1) as u64) * std::mem::size_of::<GpuLight>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_shadow_slots"),
            size: 64 * std::mem::size_of::<ShadowSlotGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_pass_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_pass_dynamic_uniform"),
            size: (MAX_SHADOW_JOBS as u64) * SHADOW_UNIFORM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sh_eval_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_eval_uniform"),
            size: std::mem::size_of::<ShEvalUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let temporal_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temporal_uniform"),
            size: std::mem::size_of::<TemporalUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let upscaler_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upscaler_uniform"),
            size: std::mem::size_of::<UpscalerUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dof_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dof_uniform"),
            size: std::mem::size_of::<DofUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lut_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("combine_lut_uniform"),
            size: std::mem::size_of::<CombineLutUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let exposure_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("exposure_uniform"),
            size: std::mem::size_of::<ExposureUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let exposure_init: [f32; 4] = [1.0, 1.0, 0.18, 0.0];
        let exposure_state_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("exposure_state_storage"),
                contents: bytemuck::cast_slice(&exposure_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            },
        );
        let bloom_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_fft_uniform"),
            size: std::mem::size_of::<ConvolutionBloomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_kernel = default_embedded_kernel();
        let bloom_kernel_src_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("bloom_kernel_src_f32"),
                contents: bytemuck::cast_slice(&default_kernel.rgba_f32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            },
        );
        let bloom_kernel_src_dims = (default_kernel.width, default_kernel.height);
        let bloom_kernel_src_sig = default_kernel.signature;
        let init_fft_n = settings.post.bloom_fft_size.dim();
        let bloom_kernel_freq_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_kernel_freq_f32"),
            size: bloom_freq_buf_size(init_fft_n),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bloom_kernel_energy_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_kernel_energy_f32"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let composite_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("final_composite_uniform"),
            size: std::mem::size_of::<FinalCompositeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let export_composite_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("export_final_composite_uniform"),
            size: std::mem::size_of::<FinalCompositeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let painterly_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("painterly_uniform"),
            size: std::mem::size_of::<PainterlyUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let glyph_ascii_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glyph_ascii_uniform"),
            size: std::mem::size_of::<GlyphAsciiUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_pass_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smolder_vol_pass_uniform"),
            size: std::mem::size_of::<VolumePassUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_splat_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("track_b_vol_splat_uniform"),
            size: std::mem::size_of::<VolSplatUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_splat_shadow_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("track_b_vol_splat_shadow_uniform"),
            size: (MAX_VOL_SHADOW_SLOTS as u64) * SHADOW_UNIFORM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vol_dummy_rgba16f_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vol_dummy_rgba16f"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Initialize (0, 0, 0, 1.0) in f16 (0x3C00 = 1.0) so smooth_vol dummy has T = 1.0!
        let f16_clear_pixel: [u16; 4] = [0, 0, 0, 0x3C00];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &vol_dummy_rgba16f_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&f16_clear_pixel),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let vol_dummy_rgba16f_view =
            vol_dummy_rgba16f_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let vol_dummy_3d_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vol_dummy_3d_rgba16f"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &vol_dummy_3d_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&f16_clear_pixel),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let vol_dummy_3d_view =
            vol_dummy_3d_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let vol_shadow_m0_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smolder_vol_shadow_m0_atlas"),
            size: wgpu::Extent3d {
                width: VOL_SHADOW_ATLAS_W,
                height: VOL_SHADOW_ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let vol_shadow_m0_view =
            vol_shadow_m0_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let vol_shadow_m14_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smolder_vol_shadow_m14_atlas"),
            size: wgpu::Extent3d {
                width: VOL_SHADOW_ATLAS_W,
                height: VOL_SHADOW_ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let vol_shadow_m14_view =
            vol_shadow_m14_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let volfog_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volfog_uniform_buf"),
            size: std::mem::size_of::<VolFogUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let volfog_scatter_3d_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("volfog_scatter_3d"),
            size: wgpu::Extent3d {
                width: VOLFOG_W,
                height: VOLFOG_H,
                depth_or_array_layers: VOLFOG_D,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let volfog_scatter_3d_view =
            volfog_scatter_3d_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let volfog_integrated_3d_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("volfog_integrated_3d"),
            size: wgpu::Extent3d {
                width: VOLFOG_W,
                height: VOLFOG_H,
                depth_or_array_layers: VOLFOG_D,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let volfog_integrated_3d_view =
            volfog_integrated_3d_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let color_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ue5_color_grading_lut_32"),
            size: wgpu::Extent3d {
                width: COLOR_LUT_DIM,
                height: COLOR_LUT_DIM,
                depth_or_array_layers: COLOR_LUT_DIM,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let color_lut_view = color_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let black_dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom_black_dummy_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let black_dummy_view = black_dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let white_dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dir_cookie_white_dummy_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &white_dummy_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let white_dummy_view = white_dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let shadow_cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_cmp_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_trilinear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let dir_shadow_res = settings.lighting.shadow_resolution.clamp(256, 2048);
        let (dir_shadow_tex, dir_shadow_view) = create_depth_shadow_tex(
            device,
            "dir_csm_shadow_map",
            dir_shadow_res * 2,
            dir_shadow_res,
        );
        let (dir_shadow_static_tex, dir_shadow_static_view) = create_depth_shadow_tex(
            device,
            "dir_csm_shadow_static",
            dir_shadow_res * 2,
            dir_shadow_res,
        );
        let (local_shadow_atlas_tex, local_shadow_atlas_view) = create_depth_shadow_tex(
            device,
            "local_shadow_atlas",
            SHADOW_ATLAS_SIZE,
            SHADOW_ATLAS_SIZE,
        );
        let (local_shadow_static_tex, local_shadow_static_view) = create_depth_shadow_tex(
            device,
            "local_shadow_static",
            SHADOW_ATLAS_SIZE,
            SHADOW_ATLAS_SIZE,
        );
        // Clear both active & static shadow depth maps to 1.0 once so sampling before the first shadow draw is well-defined
        {
            let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shadow_init_clear"),
            });
            clear_depth_view(&mut init_enc, &dir_shadow_view, "dir_shadow_init_clear");
            clear_depth_view(&mut init_enc, &dir_shadow_static_view, "dir_shadow_static_init_clear");
            clear_depth_view(
                &mut init_enc,
                &local_shadow_atlas_view,
                "local_shadow_init_clear",
            );
            clear_depth_view(
                &mut init_enc,
                &local_shadow_static_view,
                "local_shadow_static_init_clear",
            );
            queue.submit(Some(init_enc.finish()));
        }

        let surfel_vol_a = SurfelVolumeTex::new(device, "surfel_radiance_vol_a");
        let surfel_vol_b = SurfelVolumeTex::new(device, "surfel_radiance_vol_b");

        // 2D SDF Footprint Atlas (512x256 R8Unorm)
        let atlas_bytes = generate_footprint_atlas();
        let footprint_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("footprint_sdf_atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_WIDTH,
                height: ATLAS_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &footprint_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_WIDTH),
                rows_per_image: Some(ATLAS_HEIGHT),
            },
            wgpu::Extent3d {
                width: ATLAS_WIDTH,
                height: ATLAS_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        let footprint_view = footprint_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("footprint_atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        // 64x64 Blue-Noise LUT
        let bn_bytes = generate_blue_noise_64();
        let blue_noise_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blue_noise_64"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &blue_noise_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bn_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(64),
                rows_per_image: Some(64),
            },
            wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
        );
        let blue_noise_view = blue_noise_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 256x256 Deterministic Tileable Cold-Press Watercolor / Canvas Paper Tooth LUT (R8Unorm)
        let paper_bytes = generate_cold_press_paper_256();
        let paper_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cold_press_paper_256"),
            size: wgpu::Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &paper_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &paper_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(256),
            },
            wgpu::Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
        );
        let paper_view = paper_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Pass 1: Compute Projection (8/8 storage buffers: includes `materials[]`)
        let project_src = compose_wgsl(include_str!("../shaders/project_splats.wgsl"));
        let project_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("project_splats_wgsl"),
            source: wgpu::ShaderSource::Wgsl(project_src.into()),
        });
        let project_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("project_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(5, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(6, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(7, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(8, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(9, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let project_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("project_layout"),
            bind_group_layouts: &[&project_bgl],
            push_constant_ranges: &[],
        });
        let project_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("project_splats_pipeline"),
            layout: Some(&project_layout),
            module: &project_shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let project_clustered_src =
            compose_wgsl(include_str!("../shaders/project_splats_clustered.wgsl"));
        let project_clustered_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("project_splats_clustered_wgsl"),
            source: wgpu::ShaderSource::Wgsl(project_clustered_src.into()),
        });
        let project_clustered_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("project_splats_clustered_pipeline"),
                layout: Some(&project_layout),
                module: &project_clustered_shader,
                entry_point: Some("cs_project_clusters"),
                compilation_options: Default::default(),
                cache: None,
            });
        let occlusion_hiz = OcclusionHiZ::new(device);
        let cluster_culler = GpuClusterCuller::new(device);
        let shadow_culler = GpuShadowClusterCuller::new(device);

        // Pass 1A: Conditional Sideband SH1-3 Evaluation Pass (6/8 storage buffers)
        let sh_eval_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sh_eval_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/sh_eval.wgsl").into()),
        });
        let sh_eval_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sh_eval_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(5, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(6, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(7, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let sh_eval_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sh_eval_layout"),
            bind_group_layouts: &[&sh_eval_bgl],
            push_constant_ranges: &[],
        });
        let sh_eval_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sh_eval_pipeline"),
            layout: Some(&sh_eval_layout),
            module: &sh_eval_shader,
            entry_point: Some("cs_sh_eval"),
            compilation_options: Default::default(),
            cache: None,
        });

        let vol_splat_fixup_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vol_splat_fixup_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/vol_splat_fixup.wgsl").into()),
        });
        let vol_splat_fixup_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_splat_fixup_bgl"),
                entries: &[storage_entry(0, wgpu::ShaderStages::COMPUTE, false)],
            });
        let vol_splat_fixup_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_splat_fixup_layout"),
                bind_group_layouts: &[&vol_splat_fixup_bgl],
                push_constant_ranges: &[],
            });
        let vol_splat_fixup_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("vol_splat_fixup_pipeline"),
                layout: Some(&vol_splat_fixup_layout),
                module: &vol_splat_fixup_shader,
                entry_point: Some("cs_vol_splat_fixup"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Pass 2: GPU Radix Sort
        let radix_sorter = GpuRadixSorter::new(device);

        // Pass 3: Virtual Canvas 7-RT Hybrid G-Buffer Splat Rasterization (EXACT 32B/sample!)
        let raster_src = compose_wgsl(include_str!("../shaders/splat_raster.wgsl"));
        let raster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(raster_src.into()),
        });
        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raster_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                uniform_entry(6, wgpu::ShaderStages::VERTEX),
                storage_entry(7, wgpu::ShaderStages::VERTEX, true),
                storage_entry(8, wgpu::ShaderStages::VERTEX, true),
                storage_entry(9, wgpu::ShaderStages::VERTEX, true),
            ],
        });
        let raster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raster_layout"),
            bind_group_layouts: &[&raster_bgl],
            push_constant_ranges: &[],
        });
        let raster_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splat_raster_gbuffer_pipeline"),
            layout: Some(&raster_layout),
            vertex: wgpu::VertexState {
                module: &raster_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &raster_shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_ALBEDO_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_NORMAL_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_DEPTH_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_PBR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_MAT_KIND_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_INSTANCE_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_VELOCITY_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let splat_depth_prepass_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("splat_depth_prepass_wgsl"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../shaders/splat_depth_prepass.wgsl").into(),
                ),
            });
        let splat_depth_prepass_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("splat_depth_prepass_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                    storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let splat_depth_prepass_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("splat_depth_prepass_layout"),
                bind_group_layouts: &[&splat_depth_prepass_bgl],
                push_constant_ranges: &[],
            });
        let splat_depth_prepass_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("splat_depth_prepass_pipeline"),
                layout: Some(&splat_depth_prepass_layout),
                vertex: wgpu::VertexState {
                    module: &splat_depth_prepass_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &splat_depth_prepass_shader,
                    entry_point: Some("fs_main"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let raster_opaque_earlyz_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("splat_raster_opaque_earlyz_pipeline"),
                layout: Some(&raster_layout),
                vertex: wgpu::VertexState {
                    module: &raster_shader,
                    entry_point: Some("vs_main_earlyz"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &raster_shader,
                    entry_point: Some("fs_main_opaque_earlyz"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_ALBEDO_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_NORMAL_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_DEPTH_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_PBR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_MAT_KIND_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_INSTANCE_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_VELOCITY_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Equal,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let raster_translucent_depth_tested_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("splat_raster_translucent_depth_tested_pipeline"),
                layout: Some(&raster_layout),
                vertex: wgpu::VertexState {
                    module: &raster_shader,
                    entry_point: Some("vs_main_earlyz"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &raster_shader,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_ALBEDO_FORMAT,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_NORMAL_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_DEPTH_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_PBR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_MAT_KIND_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_INSTANCE_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_VELOCITY_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        // Sub-pass 1b & 1c: Edge-Aware EWA Normal & Delta-Depth Accumulation + Resolve
        let normal_ewa_accum_src =
            compose_wgsl(include_str!("../shaders/splat_normal_ewa_accum.wgsl"));
        let normal_ewa_accum_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat_normal_ewa_accum_wgsl"),
            source: wgpu::ShaderSource::Wgsl(normal_ewa_accum_src.into()),
        });
        let normal_ewa_accum_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("normal_ewa_accum_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    storage_entry(1, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                    tex_unfilterable_entry(3), // gbuf_raw_normal
                    tex_unfilterable_entry(4), // gbuf_raw_depth
                    tex_uint_entry(5),         // gbuf_instance
                ],
            });
        let normal_ewa_accum_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("normal_ewa_accum_layout"),
                bind_group_layouts: &[&normal_ewa_accum_bgl],
                push_constant_ranges: &[],
            });
        let ewa_add_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let normal_ewa_accum_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("splat_normal_ewa_accum_pipeline"),
                layout: Some(&normal_ewa_accum_layout),
                vertex: wgpu::VertexState {
                    module: &normal_ewa_accum_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &normal_ewa_accum_shader,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(ewa_add_blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rg16Float,
                            blend: Some(ewa_add_blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        let normal_ewa_resolve_src =
            compose_wgsl(include_str!("../shaders/splat_normal_ewa_resolve.wgsl"));
        let normal_ewa_resolve_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("splat_normal_ewa_resolve_wgsl"),
                source: wgpu::ShaderSource::Wgsl(normal_ewa_resolve_src.into()),
            });
        let normal_ewa_resolve_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("normal_ewa_resolve_bgl"),
                entries: &[
                    tex_unfilterable_entry(0), // gbuf_raw_normal
                    tex_unfilterable_entry(1), // gbuf_raw_depth
                    tex_unfilterable_entry(2), // normal_accum
                    tex_unfilterable_entry(3), // depth_delta_accum
                ],
            });
        let normal_ewa_resolve_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("normal_ewa_resolve_layout"),
                bind_group_layouts: &[&normal_ewa_resolve_bgl],
                push_constant_ranges: &[],
            });
        let normal_ewa_resolve_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("splat_normal_ewa_resolve_pipeline"),
                layout: Some(&normal_ewa_resolve_layout),
                vertex: wgpu::VertexState {
                    module: &normal_ewa_resolve_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &normal_ewa_resolve_shader,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_NORMAL_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::GBUF_DEPTH_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let normal_bilateral_src =
            compose_wgsl(include_str!("../shaders/normal_bilateral.wgsl"));
        let normal_bilateral_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("normal_bilateral_wgsl"),
                source: wgpu::ShaderSource::Wgsl(normal_bilateral_src.into()),
            });
        let normal_bilateral_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("normal_bilateral_bgl"),
                entries: &[
                    tex_unfilterable_entry(0), // gbuf_raw_normal
                    tex_unfilterable_entry(1), // gbuf_depth
                    tex_uint_entry(2),         // gbuf_instance
                ],
            });
        let normal_bilateral_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("normal_bilateral_layout"),
                bind_group_layouts: &[&normal_bilateral_bgl],
                push_constant_ranges: &[],
            });
        let normal_bilateral_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("normal_bilateral_pipeline"),
                layout: Some(&normal_bilateral_layout),
                vertex: wgpu::VertexState {
                    module: &normal_bilateral_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &normal_bilateral_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: VirtualTargets::GBUF_NORMAL_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        // ─── Phase 3A: 3D Clustered Froxel Culling Compute Pipeline ───────────────
        let cluster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cluster_froxel_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/cluster_froxel.wgsl").into()),
        });
        let cluster_froxel_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cluster_froxel_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                    storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                    storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
                    storage_entry(4, wgpu::ShaderStages::COMPUTE, false),
                ],
            });
        let cluster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cluster_froxel_layout"),
            bind_group_layouts: &[&cluster_froxel_bgl],
            push_constant_ranges: &[],
        });
        let cluster_froxel_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cluster_froxel_pipeline"),
                layout: Some(&cluster_layout),
                module: &cluster_shader,
                entry_point: Some("cs_cull_clusters"),
                compilation_options: Default::default(),
                cache: None,
            });

        // ─── Phase 3B: Unsorted Depth-Only 3DGS Splat Shadow Caster Pipeline ───
        let shadow_src = compose_wgsl(include_str!("../shaders/splat_shadow.wgsl"));
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat_shadow_wgsl"),
            source: wgpu::ShaderSource::Wgsl(shadow_src.into()),
        });
        let splat_shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat_shadow_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<ShadowPassUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_entry(1, wgpu::ShaderStages::VERTEX, true),
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                storage_entry(4, wgpu::ShaderStages::VERTEX, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat_shadow_layout"),
            bind_group_layouts: &[&splat_shadow_bgl],
            push_constant_ranges: &[],
        });
        let splat_shadow_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("splat_shadow_depth_pipeline"),
                layout: Some(&shadow_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shadow_shader,
                    entry_point: Some("fs_main"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.25,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });
        let shadow_clustered_src =
            compose_wgsl(include_str!("../shaders/splat_shadow_clustered.wgsl"));
        let shadow_clustered_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("splat_shadow_clustered_wgsl"),
                source: wgpu::ShaderSource::Wgsl(shadow_clustered_src.into()),
            });
        let splat_shadow_clustered_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("splat_shadow_clustered_depth_pipeline"),
                layout: Some(&shadow_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_clustered_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shadow_clustered_shader,
                    entry_point: Some("fs_main"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.25,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        // ─── Phase 3C: Virtual Hi-Z Min/Max Depth Pyramid Pipelines ──────────────
        let hiz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("virtual_hiz_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/virtual_hiz.wgsl").into()),
        });
        let virtual_hiz_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("virtual_hiz_bgl"),
            entries: &[tex_unfilterable_entry(0)],
        });
        let hiz_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("virtual_hiz_layout"),
            bind_group_layouts: &[&virtual_hiz_bgl],
            push_constant_ranges: &[],
        });
        let make_hiz_pipe = |label: &str, entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&hiz_layout),
                vertex: wgpu::VertexState {
                    module: &hiz_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &hiz_shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rg32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let virtual_hiz_base_pipeline = make_hiz_pipe("virtual_hiz_base_pipeline", "fs_hiz_base");
        let virtual_hiz_down_pipeline = make_hiz_pipe("virtual_hiz_down_pipeline", "fs_hiz_down");

        // ─── Phase 3D: 3DGS Surfel-Injected Radiance Volume (32^3 x 4 mips) ───
        let surfel_src = compose_wgsl(include_str!("../shaders/surfel_gi.wgsl"));
        let surfel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("surfel_gi_wgsl"),
            source: wgpu::ShaderSource::Wgsl(surfel_src.into()),
        });
        let surfel_clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfel_clear_bgl"),
            entries: &[storage_entry(6, wgpu::ShaderStages::COMPUTE, false)],
        });
        let surfel_clear_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("surfel_clear_layout"),
                bind_group_layouts: &[&surfel_clear_bgl],
                push_constant_ranges: &[],
            });
        let surfel_clear_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("surfel_clear_pipeline"),
                layout: Some(&surfel_clear_layout),
                module: &surfel_shader,
                entry_point: Some("cs_surfel_clear"),
                compilation_options: Default::default(),
                cache: None,
            });

        let surfel_inject_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfel_inject_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(5, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(6, wgpu::ShaderStages::COMPUTE, false),
                tex_depth_entry(7, wgpu::ShaderStages::COMPUTE),
                sampler_cmp_entry(8, wgpu::ShaderStages::COMPUTE),
                tex_3d_filterable_entry(9, wgpu::ShaderStages::COMPUTE),
                sampler_filter_entry(10, wgpu::ShaderStages::COMPUTE),
                storage_entry(12, wgpu::ShaderStages::COMPUTE, true),
                tex_3d_filterable_entry(13, wgpu::ShaderStages::COMPUTE),
                uniform_entry(14, wgpu::ShaderStages::COMPUTE),
                tex_3d_filterable_entry(15, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let surfel_inject_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("surfel_inject_layout"),
                bind_group_layouts: &[&surfel_inject_bgl],
                push_constant_ranges: &[],
            });
        let surfel_inject_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("surfel_inject_pipeline"),
                layout: Some(&surfel_inject_layout),
                module: &surfel_shader,
                entry_point: Some("cs_surfel_inject"),
                compilation_options: Default::default(),
                cache: None,
            });

        let surfel_resolve_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("surfel_resolve_bgl"),
                entries: &[
                    uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                    storage_entry(6, wgpu::ShaderStages::COMPUTE, false),
                    tex_3d_filterable_entry(9, wgpu::ShaderStages::COMPUTE),
                    sampler_filter_entry(10, wgpu::ShaderStages::COMPUTE),
                    storage_tex_3d_write_entry(11, wgpu::ShaderStages::COMPUTE),
                ],
            });
        let surfel_resolve_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("surfel_resolve_layout"),
                bind_group_layouts: &[&surfel_resolve_bgl],
                push_constant_ranges: &[],
            });
        let surfel_resolve_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("surfel_resolve_pipeline"),
                layout: Some(&surfel_resolve_layout),
                module: &surfel_shader,
                entry_point: Some("cs_surfel_resolve"),
                compilation_options: Default::default(),
                cache: None,
            });

        let surfel_mipgen_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfel_mipgen_bgl"),
            entries: &[
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                tex_3d_filterable_entry(9, wgpu::ShaderStages::COMPUTE),
                storage_tex_3d_write_entry(11, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let surfel_mipgen_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("surfel_mipgen_layout"),
                bind_group_layouts: &[&surfel_mipgen_bgl],
                push_constant_ranges: &[],
            });
        let surfel_mipgen_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("surfel_mipgen_pipeline"),
                layout: Some(&surfel_mipgen_layout),
                module: &surfel_shader,
                entry_point: Some("cs_surfel_mipgen"),
                compilation_options: Default::default(),
                cache: None,
            });

        // ─── Phase 3E: Hybrid AO Pass (World-Space Voxel AO + Short-Radius Virtual GTAO) ─
        let hybrid_ao_src = compose_wgsl(include_str!("../shaders/hybrid_ao.wgsl"));
        let hybrid_ao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hybrid_ao_wgsl"),
            source: wgpu::ShaderSource::Wgsl(hybrid_ao_src.into()),
        });
        let hybrid_ao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hybrid_ao_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(2),
                tex_unfilterable_entry(3),
                tex_unfilterable_entry(4),
                tex_uint_entry(5),
                tex_unfilterable_entry(6),
                tex_3d_filterable_entry(7, wgpu::ShaderStages::FRAGMENT),
                sampler_filter_entry(8, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(9),
            ],
        });
        let hybrid_ao_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hybrid_ao_layout"),
            bind_group_layouts: &[&hybrid_ao_bgl],
            push_constant_ranges: &[],
        });
        let hybrid_ao_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid_ao_pipeline"),
            layout: Some(&hybrid_ao_layout),
            vertex: wgpu::VertexState {
                module: &hybrid_ao_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &hybrid_ao_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: VirtualTargets::SCENE_HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // ─── Pass 4: Deferred UE 5.9 Direct PBR + Froxel Multi-Lights + B3 Shadows + Phase 3 Vol Shadows ─
        let deferred_src = compose_deferred_wgsl(include_str!("../shaders/deferred_pbr.wgsl"));
        let deferred_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("deferred_pbr_wgsl"),
            source: wgpu::ShaderSource::Wgsl(deferred_src.into()),
        });
        let deferred_pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("deferred_pbr_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                storage_entry(3, wgpu::ShaderStages::FRAGMENT, true),
                storage_entry(4, wgpu::ShaderStages::FRAGMENT, true),
                storage_entry(5, wgpu::ShaderStages::FRAGMENT, true),
                storage_entry(6, wgpu::ShaderStages::FRAGMENT, true),
                storage_entry(7, wgpu::ShaderStages::FRAGMENT, true),
                tex_unfilterable_entry(8),
                tex_unfilterable_entry(9),
                tex_unfilterable_entry(10),
                tex_uint_entry(11),
                tex_uint_entry(12),
                tex_depth_entry(13, wgpu::ShaderStages::FRAGMENT),
                tex_depth_entry(14, wgpu::ShaderStages::FRAGMENT),
                sampler_cmp_entry(15, wgpu::ShaderStages::FRAGMENT),
                tex_3d_filterable_entry(16, wgpu::ShaderStages::FRAGMENT),
                sampler_filter_entry(17, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(18),
                tex_2d_filterable_entry(19, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let deferred_pbr_vol_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("deferred_pbr_vol_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    storage_entry(1, wgpu::ShaderStages::FRAGMENT, true),
                    tex_2d_filterable_entry(2, wgpu::ShaderStages::FRAGMENT),
                    tex_2d_filterable_entry(3, wgpu::ShaderStages::FRAGMENT),
                ],
            });
        let deferred_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("deferred_pbr_layout"),
            bind_group_layouts: &[&deferred_pbr_bgl, &deferred_pbr_vol_bgl],
            push_constant_ranges: &[],
        });
        let deferred_pbr_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("deferred_pbr_pipeline"),
                layout: Some(&deferred_layout),
                vertex: wgpu::VertexState {
                    module: &deferred_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &deferred_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: VirtualTargets::SCENE_HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        // ─── Pass 4b: Multi-Tier Indirect GI (Sky SH + Surfel Clipmap + World 3D RC) & Hi-Z SSR ─
        let gi_ssr_src = compose_gi_ssr_wgsl(include_str!("../shaders/gi_ssr_composite.wgsl"));
        let gi_ssr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_ssr_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(gi_ssr_src.into()),
        });
        let gi_ssr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi_ssr_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                storage_entry(3, wgpu::ShaderStages::FRAGMENT, true),
                tex_unfilterable_entry(4),
                tex_unfilterable_entry(5),
                tex_unfilterable_entry(6),
                tex_unfilterable_entry(7),
                tex_unfilterable_entry(8),
                tex_uint_entry(9),
                tex_uint_entry(10),
                tex_unfilterable_entry(11),
                tex_3d_filterable_entry(12, wgpu::ShaderStages::FRAGMENT),
                sampler_filter_entry(13, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(14),
                tex_3d_filterable_entry(15, wgpu::ShaderStages::FRAGMENT),
                storage_entry(16, wgpu::ShaderStages::FRAGMENT, true),
                storage_entry(17, wgpu::ShaderStages::FRAGMENT, true),
                uniform_entry(18, wgpu::ShaderStages::FRAGMENT),
                tex_3d_filterable_entry(19, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let gi_ssr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gi_ssr_layout"),
            bind_group_layouts: &[&gi_ssr_bgl],
            push_constant_ranges: &[],
        });
        let gi_ssr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gi_ssr_composite_pipeline"),
            layout: Some(&gi_ssr_layout),
            vertex: wgpu::VertexState {
                module: &gi_ssr_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &gi_ssr_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: VirtualTargets::SCENE_HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let wrc_targets = WorldRcTargets::new(device, queue);
        let world_rc = create_world_rc_pipelines(device, &wrc_targets);

        // ─── Phase 4A: UE 5.9 32^3 3D Color Grading + Tonemap LUT Baker (Dirty-Cached) ─
        let combine_lut_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("combine_lut_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/combine_lut.wgsl").into()),
        });
        let combine_lut_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("combine_lut_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_tex_3d_write_entry(1, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let combine_lut_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("combine_lut_layout"),
            bind_group_layouts: &[&combine_lut_bgl],
            push_constant_ranges: &[],
        });
        let combine_lut_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("combine_lut_pipeline"),
                layout: Some(&combine_lut_layout),
                module: &combine_lut_shader,
                entry_point: Some("cs_combine_lut"),
                compilation_options: Default::default(),
                cache: None,
            });

        // ─── Phase 4B: 64-Bin Log2 Histogram & EV100 Eye Adaptation Pipelines ────
        let eye_adapt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eye_adaptation_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/eye_adaptation.wgsl").into()),
        });
        let hist_clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hist_clear_bgl"),
            entries: &[storage_entry(2, wgpu::ShaderStages::COMPUTE, false)],
        });
        let hist_clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hist_clear_layout"),
            bind_group_layouts: &[&hist_clear_bgl],
            push_constant_ranges: &[],
        });
        let hist_clear_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hist_clear_pipeline"),
                layout: Some(&hist_clear_layout),
                module: &eye_adapt_shader,
                entry_point: Some("cs_histogram_clear"),
                compilation_options: Default::default(),
                cache: None,
            });

        let hist_build_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hist_build_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let hist_build_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hist_build_layout"),
            bind_group_layouts: &[&hist_build_bgl],
            push_constant_ranges: &[],
        });
        let hist_build_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hist_build_pipeline"),
                layout: Some(&hist_build_layout),
                module: &eye_adapt_shader,
                entry_point: Some("cs_histogram_build"),
                compilation_options: Default::default(),
                cache: None,
            });

        let eye_adapt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eye_adapt_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let eye_adapt_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eye_adapt_layout"),
            bind_group_layouts: &[&eye_adapt_bgl],
            push_constant_ranges: &[],
        });
        let eye_adapt_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("eye_adapt_pipeline"),
                layout: Some(&eye_adapt_layout),
                module: &eye_adapt_shader,
                entry_point: Some("cs_eye_adaptation"),
                compilation_options: Default::default(),
                cache: None,
            });

        // ─── Phase 4C: UE 5.9-Style GPU FFT Convolution Bloom Compute Pipelines ──
        let bloom_fft = BloomFftPipelines::new(device);

        // ─── Phase 4D: Virtual-Res Pixel Stylization (`StylizedHdrToPixel`) ─
        let pixel_stylize_src = compose_wgsl(include_str!("../shaders/pixel_stylize.wgsl"));
        let pixel_stylize_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pixel_stylize_wgsl"),
            source: wgpu::ShaderSource::Wgsl(pixel_stylize_src.into()),
        });
        let pixel_stylize_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pixel_stylize_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                    uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                    uniform_entry(3, wgpu::ShaderStages::FRAGMENT),
                    storage_entry(4, wgpu::ShaderStages::FRAGMENT, true),
                    storage_entry(5, wgpu::ShaderStages::FRAGMENT, true),
                    tex_unfilterable_entry(6),
                    tex_unfilterable_entry(7),
                    tex_unfilterable_entry(8),
                    tex_unfilterable_entry(9),
                    tex_uint_entry(10),
                    tex_uint_entry(11),
                    tex_unfilterable_entry(12),
                    tex_3d_filterable_entry(13, wgpu::ShaderStages::FRAGMENT),
                    sampler_filter_entry(14, wgpu::ShaderStages::FRAGMENT),
                    tex_2d_filterable_entry(15, wgpu::ShaderStages::FRAGMENT),
                ],
            });
        let pixel_stylize_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pixel_stylize_layout"),
                bind_group_layouts: &[&pixel_stylize_bgl],
                push_constant_ranges: &[],
            });
        let make_resolve_pipe_entry = |label: &str,
                                       layout: &wgpu::PipelineLayout,
                                       shader: &wgpu::ShaderModule,
                                       format: wgpu::TextureFormat,
                                       fs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let make_resolve_pipe = |label: &str,
                                 layout: &wgpu::PipelineLayout,
                                 shader: &wgpu::ShaderModule,
                                 format: wgpu::TextureFormat| {
            make_resolve_pipe_entry(label, layout, shader, format, "fs_main")
        };
        let pixel_stylize_pipeline = make_resolve_pipe(
            "pixel_stylize_pipeline",
            &pixel_stylize_layout,
            &pixel_stylize_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        // ─── Phase 4D-B: 3DGS-Native Painterly Impasto Pipelines (4 Passes) ────
        let painterly_tensor_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("painterly_tensor_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/painterly_tensor.wgsl").into()),
        });
        let painterly_tensor_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("painterly_tensor_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let painterly_tensor_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("painterly_tensor_layout"),
                bind_group_layouts: &[&painterly_tensor_bgl],
                push_constant_ranges: &[],
            });
        let painterly_tensor_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("painterly_tensor_pipeline"),
                layout: Some(&painterly_tensor_layout),
                module: &painterly_tensor_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let painterly_bg_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("painterly_bg_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/painterly_bg.wgsl").into()),
        });
        let painterly_bg_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("painterly_bg_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                storage_entry(2, wgpu::ShaderStages::FRAGMENT, true),
                tex_unfilterable_entry(3),
                tex_unfilterable_entry(4),
                tex_unfilterable_entry(5),
                tex_unfilterable_entry(6),
            ],
        });
        let painterly_bg_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("painterly_bg_layout"),
                bind_group_layouts: &[&painterly_bg_bgl],
                push_constant_ranges: &[],
            });
        let painterly_bg_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("painterly_bg_pipeline"),
                layout: Some(&painterly_bg_layout),
                vertex: wgpu::VertexState {
                    module: &painterly_bg_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &painterly_bg_shader,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::SCENE_HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::SCENE_HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        let painterly_splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("painterly_splat_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/painterly_splat.wgsl").into()),
        });
        let vs_fs = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let vs_tex_unfilt = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let painterly_splat_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("painterly_splat_bgl"),
                entries: &[
                    uniform_entry(0, vs_fs),
                    uniform_entry(1, vs_fs),
                    uniform_entry(2, vs_fs),
                    storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(4, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(5, wgpu::ShaderStages::VERTEX, true),
                    vs_tex_unfilt(6),
                    vs_tex_unfilt(7),
                    vs_tex_unfilt(8),
                    vs_tex_unfilt(9),
                    tex_unfilterable_entry(10),
                ],
            });
        let painterly_splat_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("painterly_splat_layout"),
                bind_group_layouts: &[&painterly_splat_bgl],
                push_constant_ranges: &[],
            });
        let painterly_splat_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("painterly_splat_pipeline"),
                layout: Some(&painterly_splat_layout),
                vertex: wgpu::VertexState {
                    module: &painterly_splat_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &painterly_splat_shader,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::SCENE_HDR_FORMAT,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::SCENE_HDR_FORMAT,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        let painterly_resolve_src = compose_wgsl(include_str!("../shaders/painterly_resolve.wgsl"));
        let painterly_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("painterly_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(painterly_resolve_src.into()),
        });
        let painterly_resolve_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("painterly_resolve_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                    uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                    tex_unfilterable_entry(3),
                    tex_unfilterable_entry(4),
                    tex_unfilterable_entry(5),
                    tex_unfilterable_entry(6),
                    tex_uint_entry(7),
                    tex_unfilterable_entry(8),
                ],
            });
        let painterly_resolve_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("painterly_resolve_layout"),
                bind_group_layouts: &[&painterly_resolve_bgl],
                push_constant_ranges: &[],
            });
        let painterly_resolve_pipeline = make_resolve_pipe(
            "painterly_resolve_pipeline",
            &painterly_resolve_layout,
            &painterly_resolve_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        let painterly_hist_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("painterly_history_blend_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/painterly_history_blend.wgsl").into(),
            ),
        });
        let painterly_history_blend_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("painterly_history_blend_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    tex_unfilterable_entry(1),
                    tex_unfilterable_entry(2),
                    tex_2d_filterable_entry(3, wgpu::ShaderStages::FRAGMENT),
                    tex_2d_filterable_entry(4, wgpu::ShaderStages::FRAGMENT),
                    tex_unfilterable_entry(5),
                    sampler_filter_entry(6, wgpu::ShaderStages::FRAGMENT),
                ],
            });
        let painterly_hist_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("painterly_history_blend_layout"),
                bind_group_layouts: &[&painterly_history_blend_bgl],
                push_constant_ranges: &[],
            });
        let painterly_history_blend_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("painterly_history_blend_pipeline"),
                layout: Some(&painterly_hist_layout),
                vertex: wgpu::VertexState {
                    module: &painterly_hist_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &painterly_hist_shader,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::SCENE_HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: VirtualTargets::SCENE_HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        // 3DGS-Native Screen-Space Glyph / ASCII stylization pipeline
        let glyph_ascii_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glyph_ascii_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glyph_ascii.wgsl").into()),
        });
        let glyph_ascii_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glyph_ascii_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(1),
                tex_unfilterable_entry(2),
                tex_unfilterable_entry(3),
                tex_2d_filterable_entry(4, wgpu::ShaderStages::FRAGMENT),
                sampler_filter_entry(5, wgpu::ShaderStages::FRAGMENT),
                storage_entry(6, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });
        let glyph_ascii_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("glyph_ascii_layout"),
            bind_group_layouts: &[&glyph_ascii_bgl],
            push_constant_ranges: &[],
        });
        let glyph_ascii_pipeline = make_resolve_pipe(
            "glyph_ascii_pipeline",
            &glyph_ascii_layout,
            &glyph_ascii_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        // M3 Temporal AA & FSR 1.0/2-Style Spatial/Temporal Upscaling + RCAS pipelines
        let taa_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/taa_resolve.wgsl").into()),
        });
        let fsr2_temporal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fsr2_temporal_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fsr2_temporal.wgsl").into()),
        });
        let temporal_upscale_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("temporal_upscale_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    tex_2d_filterable_entry(1, wgpu::ShaderStages::FRAGMENT),
                    tex_2d_filterable_entry(2, wgpu::ShaderStages::FRAGMENT),
                    tex_unfilterable_entry(3),
                    tex_unfilterable_entry(4),
                    sampler_filter_entry(5, wgpu::ShaderStages::FRAGMENT),
                ],
            });
        let temporal_upscale_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("temporal_upscale_layout"),
                bind_group_layouts: &[&temporal_upscale_bgl],
                push_constant_ranges: &[],
            });
        let taa_resolve_pipeline = make_resolve_pipe(
            "taa_resolve_pipeline",
            &temporal_upscale_layout,
            &taa_resolve_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );
        let fsr2_temporal_pipeline = make_resolve_pipe(
            "fsr2_temporal_pipeline",
            &temporal_upscale_layout,
            &fsr2_temporal_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        let fsr_easu_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fsr_easu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fsr_easu.wgsl").into()),
        });
        let fsr_easu_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fsr_easu_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_2d_filterable_entry(1, wgpu::ShaderStages::FRAGMENT),
                sampler_filter_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let fsr_easu_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fsr_easu_layout"),
            bind_group_layouts: &[&fsr_easu_bgl],
            push_constant_ranges: &[],
        });
        let fsr_easu_pipeline = make_resolve_pipe(
            "fsr_easu_pipeline",
            &fsr_easu_layout,
            &fsr_easu_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        let fsr_rcas_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fsr_rcas_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fsr_rcas.wgsl").into()),
        });
        let fsr_rcas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fsr_rcas_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(1),
            ],
        });
        let fsr_rcas_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fsr_rcas_layout"),
            bind_group_layouts: &[&fsr_rcas_bgl],
            push_constant_ranges: &[],
        });
        let fsr_rcas_pipeline = make_resolve_pipe(
            "fsr_rcas_pipeline",
            &fsr_rcas_layout,
            &fsr_rcas_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        // M4 3-Pass Depth of Field (CoC -> 24-Tap Separated Near/Far Bokeh Gather -> Combine)
        let dof_coc_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dof_coc_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/dof_coc.wgsl").into()),
        });
        let dof_coc_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dof_coc_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(1),
                tex_unfilterable_entry(2),
            ],
        });
        let dof_coc_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dof_coc_layout"),
            bind_group_layouts: &[&dof_coc_bgl],
            push_constant_ranges: &[],
        });
        let dof_coc_pipeline = make_resolve_pipe(
            "dof_coc_pipeline",
            &dof_coc_layout,
            &dof_coc_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        let dof_gather_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dof_gather_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/dof_gather.wgsl").into()),
        });
        let dof_gather_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dof_gather_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_2d_filterable_entry(1, wgpu::ShaderStages::FRAGMENT),
                sampler_filter_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let dof_gather_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dof_gather_layout"),
            bind_group_layouts: &[&dof_gather_bgl],
            push_constant_ranges: &[],
        });
        let dof_gather_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dof_gather_pipeline"),
            layout: Some(&dof_gather_layout),
            vertex: wgpu::VertexState {
                module: &dof_gather_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &dof_gather_shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::SCENE_HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::SCENE_HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let dof_combine_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dof_combine_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/dof_combine.wgsl").into()),
        });
        let dof_combine_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dof_combine_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(1),
                tex_unfilterable_entry(2),
                tex_2d_filterable_entry(3, wgpu::ShaderStages::FRAGMENT),
                tex_2d_filterable_entry(4, wgpu::ShaderStages::FRAGMENT),
                sampler_filter_entry(5, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let dof_combine_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dof_combine_layout"),
            bind_group_layouts: &[&dof_combine_bgl],
            push_constant_ranges: &[],
        });
        let dof_combine_pipeline = make_resolve_pipe(
            "dof_combine_pipeline",
            &dof_combine_layout,
            &dof_combine_shader,
            VirtualTargets::SCENE_HDR_FORMAT,
        );

        // ─── Phase 4E: Output-Res Final Composite (Pixel / Painterly + Bloom + LUT + LensFX + OETF) ─
        let final_comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("final_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/final_composite.wgsl").into()),
        });
        let final_composite_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("final_composite_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    tex_unfilterable_entry(1),
                    tex_2d_filterable_entry(2, wgpu::ShaderStages::FRAGMENT),
                    tex_3d_filterable_entry(3, wgpu::ShaderStages::FRAGMENT),
                    sampler_filter_entry(4, wgpu::ShaderStages::FRAGMENT),
                    tex_unfilterable_entry(5),
                    tex_uint_entry(6),
                ],
            });
        let final_composite_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("final_composite_layout"),
                bind_group_layouts: &[&final_composite_bgl],
                push_constant_ranges: &[],
            });
        let final_composite_pipeline = make_resolve_pipe(
            "final_composite_output_pipeline",
            &final_composite_layout,
            &final_comp_shader,
            output_format,
        );
        let export_final_composite_pipeline = make_resolve_pipe(
            "final_composite_export_pipeline",
            &final_composite_layout,
            &final_comp_shader,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );

        // Pass 5b: G-Buffer DebugView Resolve (does NOT read `scene_hdr`, enabling automatic RenderGraph culling!)
        let debug_src = compose_wgsl(include_str!("../shaders/debug_resolve.wgsl"));
        let debug_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("debug_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(debug_src.into()),
        });
        let debug_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("debug_resolve_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(2), // gbuf_albedo
                tex_unfilterable_entry(3), // gbuf_normal
                tex_unfilterable_entry(4), // gbuf_depth
                tex_uint_entry(5),         // gbuf_pbr
                tex_uint_entry(6),         // gbuf_mat_kind
            ],
        });
        let debug_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("debug_resolve_layout"),
            bind_group_layouts: &[&debug_resolve_bgl],
            push_constant_ranges: &[],
        });
        let debug_fs_entry = if output_format.is_srgb() {
            "fs_main_srgb"
        } else {
            "fs_main_linear"
        };
        let debug_resolve_pipeline = make_resolve_pipe_entry(
            "debug_resolve_output_pipeline",
            &debug_layout,
            &debug_shader,
            output_format,
            debug_fs_entry,
        );
        let export_debug_resolve_pipeline = make_resolve_pipe_entry(
            "debug_resolve_export_pipeline",
            &debug_layout,
            &debug_shader,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "fs_main_srgb",
        );

        // Pass 5c: Unified Lighting/AO/GI/Exposure/Split-Screen/Quad-Overview DebugView Resolve
        let lighting_debug_src =
            compose_wgsl(include_str!("../shaders/lighting_debug_resolve.wgsl"));
        let lighting_debug_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lighting_debug_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(lighting_debug_src.into()),
        });
        let lighting_debug_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("lighting_debug_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::FRAGMENT), // style
                    uniform_entry(1, wgpu::ShaderStages::FRAGMENT), // light_u
                    tex_unfilterable_entry(2),                      // gbuf_albedo
                    tex_unfilterable_entry(3),                      // gbuf_normal
                    tex_uint_entry(4),                              // gbuf_pbr
                    tex_unfilterable_entry(5),                      // src_tex
                    tex_unfilterable_entry(6),                      // final_tex
                    tex_unfilterable_entry(7),                      // aux_direct_tex
                    tex_unfilterable_entry(8),                      // aux_ao_tex
                ],
            });
        let lighting_debug_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("lighting_debug_layout"),
                bind_group_layouts: &[&lighting_debug_bgl],
                push_constant_ranges: &[],
            });
        let lighting_debug_pipeline = make_resolve_pipe_entry(
            "lighting_debug_output_pipeline",
            &lighting_debug_layout,
            &lighting_debug_shader,
            output_format,
            debug_fs_entry,
        );
        let export_lighting_debug_pipeline = make_resolve_pipe_entry(
            "lighting_debug_export_pipeline",
            &lighting_debug_layout,
            &lighting_debug_shader,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "fs_main_srgb",
        );

        // ─── Phase 2 Smolder Volume Pipelines (Segment Culling + Adaptive Raymarch) ─
        let vol_cull_src = compose_volume_wgsl(include_str!("../shaders/volume_cull_segments.wgsl"));
        let vol_cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume_cull_segments_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_cull_src.into()),
        });
        let vol_cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vol_cull_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let vol_cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vol_cull_layout"),
            bind_group_layouts: &[&vol_cull_bgl],
            push_constant_ranges: &[],
        });
        let vol_cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vol_cull_segments_pipeline"),
            layout: Some(&vol_cull_layout),
            module: &vol_cull_shader,
            entry_point: Some("cs_cull_segments"),
            compilation_options: Default::default(),
            cache: None,
        });

        let vol_rm_src = compose_volume_wgsl(include_str!("../shaders/volume_raymarch.wgsl"));
        let vol_rm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume_raymarch_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_rm_src.into()),
        });
        let vol_raymarch_bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vol_raymarch_bgl0"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                uniform_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(5, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(6, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(7, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(8, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(9, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let vol_raymarch_bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vol_raymarch_bgl1"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                tex_3d_filterable_entry(2, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                sampler_filter_entry(4, wgpu::ShaderStages::COMPUTE),
                tex_2d_filterable_entry(5, wgpu::ShaderStages::COMPUTE),
                tex_2d_filterable_entry(6, wgpu::ShaderStages::COMPUTE),
                tex_3d_filterable_entry(7, wgpu::ShaderStages::COMPUTE),
                tex_3d_filterable_entry(8, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let vol_raymarch_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_raymarch_layout"),
                bind_group_layouts: &[&vol_raymarch_bgl0, &vol_raymarch_bgl1],
                push_constant_ranges: &[],
            });
        let vol_raymarch_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("vol_raymarch_pipeline"),
                layout: Some(&vol_raymarch_layout),
                module: &vol_rm_shader,
                entry_point: Some("cs_volume_raymarch"),
                compilation_options: Default::default(),
                cache: None,
            });

        let vol_shadow_src = compose_volume_wgsl(include_str!("../shaders/volume_shadow_gen.wgsl"));
        let vol_shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume_shadow_gen_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_shadow_src.into()),
        });
        let vol_shadow_gen_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_shadow_gen_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                    storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                    storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                    tex_3d_filterable_entry(4, wgpu::ShaderStages::COMPUTE),
                    sampler_filter_entry(5, wgpu::ShaderStages::COMPUTE),
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let vol_shadow_gen_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_shadow_gen_layout"),
                bind_group_layouts: &[&vol_shadow_gen_bgl],
                push_constant_ranges: &[],
            });
        let vol_shadow_gen_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("vol_shadow_gen_pipeline"),
                layout: Some(&vol_shadow_gen_layout),
                module: &vol_shadow_shader,
                entry_point: Some("cs_volume_shadow_gen"),
                compilation_options: Default::default(),
                cache: None,
            });

        // ─── Phase 4: Global 80x45x64 Froxel Volumetric Fog Pipelines ────────────
        let volfog_inject_src = compose_volume_wgsl(include_str!("../shaders/volfog_inject.wgsl"));
        let volfog_inject_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volfog_inject_wgsl"),
            source: wgpu::ShaderSource::Wgsl(volfog_inject_src.into()),
        });
        let volfog_inject_bgl0 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volfog_inject_bgl0"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(2, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(3, wgpu::ShaderStages::COMPUTE),
                    storage_entry(4, wgpu::ShaderStages::COMPUTE, true),
                    storage_entry(5, wgpu::ShaderStages::COMPUTE, true),
                    storage_entry(6, wgpu::ShaderStages::COMPUTE, true),
                    storage_entry(7, wgpu::ShaderStages::COMPUTE, true),
                    uniform_entry(8, wgpu::ShaderStages::COMPUTE),
                ],
            });
        let volfog_inject_bgl1 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volfog_inject_bgl1"),
                entries: &[
                    tex_depth_entry(0, wgpu::ShaderStages::COMPUTE),
                    sampler_cmp_entry(1, wgpu::ShaderStages::COMPUTE),
                    tex_3d_filterable_entry(2, wgpu::ShaderStages::COMPUTE),
                    tex_2d_filterable_entry(3, wgpu::ShaderStages::COMPUTE),
                    tex_2d_filterable_entry(4, wgpu::ShaderStages::COMPUTE),
                    sampler_filter_entry(5, wgpu::ShaderStages::COMPUTE),
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    tex_2d_filterable_entry(7, wgpu::ShaderStages::COMPUTE),
                    tex_3d_filterable_entry(8, wgpu::ShaderStages::COMPUTE),
                    tex_3d_filterable_entry(9, wgpu::ShaderStages::COMPUTE),
                ],
            });
        let volfog_inject_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("volfog_inject_layout"),
                bind_group_layouts: &[&volfog_inject_bgl0, &volfog_inject_bgl1],
                push_constant_ranges: &[],
            });
        let volfog_inject_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("volfog_inject_pipeline"),
                layout: Some(&volfog_inject_layout),
                module: &volfog_inject_shader,
                entry_point: Some("cs_volfog_inject"),
                compilation_options: Default::default(),
                cache: None,
            });

        let volfog_integrate_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("volfog_integrate_wgsl"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../shaders/volfog_integrate.wgsl").into(),
                ),
            });
        let volfog_integrate_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volfog_integrate_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    tex_3d_filterable_entry(1, wgpu::ShaderStages::COMPUTE),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            });
        let volfog_integrate_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("volfog_integrate_layout"),
                bind_group_layouts: &[&volfog_integrate_bgl],
                push_constant_ranges: &[],
            });
        let volfog_integrate_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("volfog_integrate_pipeline"),
                layout: Some(&volfog_integrate_layout),
                module: &volfog_integrate_shader,
                entry_point: Some("cs_volfog_integrate"),
                compilation_options: Default::default(),
                cache: None,
            });

        // ─── Phase 5: Real-Time GPU 3D Fluid/Smoke Simulation & MLS-MPM Injection ──
        let vol_sim = DynamicVolumePool::new(device);
        let vol_fluid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume_fluid_sim_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/volume_fluid_sim.wgsl").into(),
            ),
        });
        let vol_fluid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vol_fluid_bgl"),
            entries: &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                tex_3d_filterable_entry(2, wgpu::ShaderStages::COMPUTE),
                tex_3d_filterable_entry(3, wgpu::ShaderStages::COMPUTE),
                sampler_filter_entry(4, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let vol_fluid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vol_fluid_layout"),
            bind_group_layouts: &[&vol_fluid_bgl],
            push_constant_ranges: &[],
        });
        let make_fluid_pipe = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&vol_fluid_layout),
                module: &vol_fluid_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let vol_fluid_clear_pipeline = make_fluid_pipe("vol_fluid_clear", "cs_fluid_clear");
        let vol_fluid_emit_pipeline = make_fluid_pipe("vol_fluid_emit", "cs_fluid_emit_forces");
        let vol_fluid_div_pipeline = make_fluid_pipe("vol_fluid_div", "cs_fluid_divergence");
        let vol_fluid_jacobi_pipeline = make_fluid_pipe("vol_fluid_jacobi", "cs_fluid_jacobi");
        let vol_fluid_advect_pipeline = make_fluid_pipe("vol_fluid_advect", "cs_fluid_project_advect");

        let vol_mpm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume_mpm_inject_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/volume_mpm_inject.wgsl").into(),
            ),
        });
        let vol_mpm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vol_mpm_bgl"),
            entries: &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                tex_3d_filterable_entry(3, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let vol_mpm_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vol_mpm_layout"),
            bind_group_layouts: &[&vol_mpm_bgl],
            push_constant_ranges: &[],
        });
        let make_mpm_pipe = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&vol_mpm_layout),
                module: &vol_mpm_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let vol_mpm_clear_pipeline = make_mpm_pipe("vol_mpm_clear", "cs_mpm_vol_clear");
        let vol_mpm_splat_pipeline = make_mpm_pipe("vol_mpm_splat", "cs_mpm_vol_splat");
        let vol_mpm_resolve_pipeline = make_mpm_pipe("vol_mpm_resolve", "cs_mpm_vol_resolve");

        // ─── Track B: Native Volumetric Gaussian Pipelines (Phase B) ────────────
        let vol_splat_shade_src =
            compose_vol_splat_shade_wgsl(include_str!("../shaders/vol_splat_shade.wgsl"));
        let vol_splat_shade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vol_splat_shade_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_splat_shade_src.into()),
        });
        let vol_splat_shade_bgl0 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_splat_shade_bgl0"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(2, wgpu::ShaderStages::COMPUTE),
                    uniform_entry(3, wgpu::ShaderStages::COMPUTE),
                    storage_entry(4, wgpu::ShaderStages::COMPUTE, false), // projected RW
                    storage_entry(5, wgpu::ShaderStages::COMPUTE, true),  // sort_vals
                    storage_entry(6, wgpu::ShaderStages::COMPUTE, true),  // draw_indirect
                    storage_entry(7, wgpu::ShaderStages::COMPUTE, true),  // materials
                    storage_entry(8, wgpu::ShaderStages::COMPUTE, true),  // lights
                    storage_entry(9, wgpu::ShaderStages::COMPUTE, true),  // cluster_counts
                    storage_entry(10, wgpu::ShaderStages::COMPUTE, true), // cluster_indices
                    storage_entry(11, wgpu::ShaderStages::COMPUTE, true), // vol_shadow_slots
                ],
            });
        let vol_splat_shade_bgl1 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_splat_shade_bgl1"),
                entries: &[
                    tex_3d_filterable_entry(0, wgpu::ShaderStages::COMPUTE),
                    tex_2d_filterable_entry(1, wgpu::ShaderStages::COMPUTE),
                    tex_2d_filterable_entry(2, wgpu::ShaderStages::COMPUTE),
                    tex_3d_filterable_entry(3, wgpu::ShaderStages::COMPUTE),
                    tex_depth_entry(4, wgpu::ShaderStages::COMPUTE),
                    sampler_filter_entry(5, wgpu::ShaderStages::COMPUTE),
                    sampler_cmp_entry(6, wgpu::ShaderStages::COMPUTE),
                ],
            });
        let vol_splat_shade_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_splat_shade_layout"),
                bind_group_layouts: &[&vol_splat_shade_bgl0, &vol_splat_shade_bgl1],
                push_constant_ranges: &[],
            });
        let vol_splat_shade_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("vol_splat_shade_pipeline"),
                layout: Some(&vol_splat_shade_layout),
                module: &vol_splat_shade_shader,
                entry_point: Some("cs_vol_splat_shade"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Track B1: Sorted Vol3DGS Analytical Beer-Lambert Rasterizer
        let vol_splat_raster_src =
            compose_vol_splat_wgsl(include_str!("../shaders/vol_splat_raster.wgsl"));
        let vol_splat_raster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vol_splat_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_splat_raster_src.into()),
        });
        let vol_splat_raster_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_splat_raster_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                    tex_unfilterable_entry(4),
                ],
            });
        let vol_splat_raster_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_splat_raster_layout"),
                bind_group_layouts: &[&vol_splat_raster_bgl],
                push_constant_ranges: &[],
            });
        let vol_splat_raster_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("vol_splat_raster_pipeline"),
                layout: Some(&vol_splat_raster_layout),
                vertex: wgpu::VertexState {
                    module: &vol_splat_raster_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &vol_splat_raster_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: VirtualTargets::SCENE_HDR_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        // Track B2: Sorting-Free Blue-Noise Stochastic Transparency (StochasticSplats ICCV 2025)
        let vol_splat_stoch_src =
            compose_vol_splat_wgsl(include_str!("../shaders/vol_splat_stochastic.wgsl"));
        let vol_splat_stoch_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vol_splat_stochastic_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_splat_stoch_src.into()),
        });
        let vol_splat_stoch_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_splat_stoch_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                    tex_unfilterable_entry(4),
                    tex_unfilterable_entry(5),
                ],
            });
        let vol_splat_stoch_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_splat_stoch_layout"),
                bind_group_layouts: &[&vol_splat_stoch_bgl],
                push_constant_ranges: &[],
            });
        let vol_splat_stoch_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("vol_splat_stoch_pipeline"),
                layout: Some(&vol_splat_stoch_layout),
                vertex: wgpu::VertexState {
                    module: &vol_splat_stoch_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &vol_splat_stoch_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: VirtualTargets::SCENE_HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        // Stochastic 1x/2x2 Resolve + Dual-Track Composite
        let vol_dual_comp_src =
            compose_vol_splat_wgsl(include_str!("../shaders/vol_dual_composite.wgsl"));
        let vol_dual_comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vol_dual_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_dual_comp_src.into()),
        });
        let cs_tex2d_unfilt = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let cs_stex2d_rgba16f = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let vol_stoch_resolve_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_stoch_resolve_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    cs_tex2d_unfilt(1),
                    cs_stex2d_rgba16f(3),
                ],
            });
        let vol_stoch_resolve_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_stoch_resolve_layout"),
                bind_group_layouts: &[&vol_stoch_resolve_bgl],
                push_constant_ranges: &[],
            });
        let vol_splat_stoch_resolve_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("vol_splat_stoch_resolve_pipeline"),
                layout: Some(&vol_stoch_resolve_layout),
                module: &vol_dual_comp_shader,
                entry_point: Some("cs_vol_splat_stoch_resolve"),
                compilation_options: Default::default(),
                cache: None,
            });
        let vol_dual_comp_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_dual_comp_bgl"),
                entries: &[
                    uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    cs_tex2d_unfilt(1),
                    cs_tex2d_unfilt(2),
                    cs_stex2d_rgba16f(3),
                    cs_stex2d_rgba16f(4),
                ],
            });
        let vol_dual_comp_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_dual_comp_layout"),
                bind_group_layouts: &[&vol_dual_comp_bgl],
                push_constant_ranges: &[],
            });
        let vol_dual_composite_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("vol_dual_composite_pipeline"),
                layout: Some(&vol_dual_comp_layout),
                module: &vol_dual_comp_shader,
                entry_point: Some("cs_vol_dual_composite"),
                compilation_options: Default::default(),
                cache: None,
            });

        // ─── Phase C: Bidirectional 4-Moment MBOIT Volumetric Gaussian Shadow Caster ─
        let vol_splat_shadow_src = {
            let body = include_str!("../shaders/vol_splat_shadow.wgsl");
            let mut s = String::with_capacity(
                PBR_COMMON_WGSL.len()
                    + SPLAT_ANIM_COMMON_WGSL.len()
                    + VOLUME_SHADOW_COMMON_WGSL.len()
                    + VOL_SPLAT_MATH_WGSL.len()
                    + body.len()
                    + 8,
            );
            s.push_str(PBR_COMMON_WGSL);
            s.push('\n');
            s.push_str(SPLAT_ANIM_COMMON_WGSL);
            s.push('\n');
            s.push_str(VOLUME_SHADOW_COMMON_WGSL);
            s.push('\n');
            s.push_str(VOL_SPLAT_MATH_WGSL);
            s.push('\n');
            s.push_str(body);
            s
        };
        let vol_splat_shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vol_splat_shadow_wgsl"),
            source: wgpu::ShaderSource::Wgsl(vol_splat_shadow_src.into()),
        });
        let vol_splat_shadow_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("vol_splat_shadow_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(
                                std::mem::size_of::<VolSplatShadowUniform>() as u64,
                            ),
                        },
                        count: None,
                    },
                    storage_entry(1, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(4, wgpu::ShaderStages::VERTEX, true),
                    storage_entry(5, wgpu::ShaderStages::VERTEX_FRAGMENT, true),
                ],
            });
        let vol_splat_shadow_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vol_splat_shadow_layout"),
                bind_group_layouts: &[&vol_splat_shadow_bgl],
                push_constant_ranges: &[],
            });
        let add_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let min_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Min,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Min,
            },
        };
        let vol_splat_shadow_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("vol_splat_shadow_pipeline"),
                layout: Some(&vol_splat_shadow_layout),
                vertex: wgpu::VertexState {
                    module: &vol_splat_shadow_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &vol_splat_shadow_shader,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(add_blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rg16Float,
                            blend: Some(add_blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rg16Float,
                            blend: Some(min_blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });


        let vol_pool = GpuVolumePool::new(device);

        let retained_materials_cap = 256u32;
        let retained_materials_buf = {
            let init = vec![MaterialGpu::default(); retained_materials_cap as usize];
            wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("renderer_retained_materials"),
                    contents: bytemuck::cast_slice(&init),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                },
            )
        };

        let cpu_sort_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cpu_sort_staging"),
            size: (RADIX_BLOCK_SIZE as u64) * 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            res: StaticPipelines {
                output_format,
                ids: StaticPhysicalIds::new(),
                cam_buf,
                style_buf,
                style_final_buf,
                palette_buf,
                lighting_buf,
                lights_buf,
                shadow_slots_buf,
                shadow_pass_buf,
                lut_buf,
                exposure_buf,
                exposure_state_buf,
                bloom_buf,
                composite_buf,
                export_composite_buf,
                painterly_buf,
                glyph_ascii_buf,
                sh_eval_buf,
                temporal_buf,
                upscaler_buf,
                dof_buf,
                vol_pass_buf,
                vol_splat_buf,
                vol_splat_shadow_buf,
                _footprint_tex: footprint_tex,
                footprint_view,
                atlas_sampler,
                _blue_noise_tex: blue_noise_tex,
                blue_noise_view,
                _paper_tex: paper_tex,
                paper_view,
                shadow_cmp_sampler,
                linear_sampler,
                _color_lut_tex: color_lut_tex,
                color_lut_view,
                _black_dummy_tex: black_dummy_tex,
                black_dummy_view,
                _white_dummy_tex: white_dummy_tex,
                white_dummy_view,
                _vol_dummy_rgba16f_tex: vol_dummy_rgba16f_tex,
                vol_dummy_rgba16f_view,
                _vol_dummy_3d_tex: vol_dummy_3d_tex,
                vol_dummy_3d_view,
                _vol_shadow_m0_tex: vol_shadow_m0_tex,
                vol_shadow_m0_view,
                _vol_shadow_m14_tex: vol_shadow_m14_tex,
                vol_shadow_m14_view,
                volfog_buf,
                _volfog_scatter_3d_tex: volfog_scatter_3d_tex,
                volfog_scatter_3d_view,
                _volfog_integrated_3d_tex: volfog_integrated_3d_tex,
                volfog_integrated_3d_view,
                vol_sim,
                project_bgl,
                project_layout_key: LayoutKey::next(),
                project_pipeline,
                project_clustered_pipeline,
                occlusion_hiz,
                cluster_culler,
                shadow_culler,
                sh_eval_bgl,
                sh_eval_layout_key: LayoutKey::next(),
                sh_eval_pipeline,
                vol_splat_fixup_bgl,
                vol_splat_fixup_layout_key: LayoutKey::next(),
                vol_splat_fixup_pipeline,
                radix_sorter,
                raster_bgl,
                raster_layout_key: LayoutKey::next(),
                raster_pipeline,
                raster_opaque_earlyz_pipeline,
                raster_translucent_depth_tested_pipeline,
                splat_depth_prepass_bgl,
                splat_depth_prepass_layout_key: LayoutKey::next(),
                splat_depth_prepass_pipeline,
                normal_ewa_accum_bgl,
                normal_ewa_accum_layout_key: LayoutKey::next(),
                normal_ewa_accum_pipeline,
                normal_ewa_resolve_bgl,
                normal_ewa_resolve_layout_key: LayoutKey::next(),
                normal_ewa_resolve_pipeline,
                normal_bilateral_bgl,
                normal_bilateral_layout_key: LayoutKey::next(),
                normal_bilateral_pipeline,
                cluster_froxel_bgl,
                cluster_froxel_layout_key: LayoutKey::next(),
                cluster_froxel_pipeline,
                splat_shadow_bgl,
                splat_shadow_layout_key: LayoutKey::next(),
                splat_shadow_pipeline,
                splat_shadow_clustered_pipeline,
                virtual_hiz_bgl,
                virtual_hiz_layout_key: LayoutKey::next(),
                virtual_hiz_base_pipeline,
                virtual_hiz_down_pipeline,
                surfel_clear_bgl,
                surfel_clear_layout_key: LayoutKey::next(),
                surfel_clear_pipeline,
                surfel_inject_bgl,
                surfel_inject_layout_key: LayoutKey::next(),
                surfel_inject_pipeline,
                surfel_resolve_bgl,
                surfel_resolve_layout_key: LayoutKey::next(),
                surfel_resolve_pipeline,
                surfel_mipgen_bgl,
                surfel_mipgen_layout_key: LayoutKey::next(),
                surfel_mipgen_pipeline,
                hybrid_ao_bgl,
                hybrid_ao_layout_key: LayoutKey::next(),
                hybrid_ao_pipeline,
                deferred_pbr_bgl,
                deferred_pbr_vol_bgl,
                deferred_pbr_layout_key: LayoutKey::next(),
                deferred_pbr_vol_layout_key: LayoutKey::next(),
                deferred_pbr_pipeline,
                gi_ssr_bgl,
                gi_ssr_layout_key: LayoutKey::next(),
                gi_ssr_pipeline,
                world_rc,
                gpu_profiler: GpuTimestampProfiler::new(device),
                combine_lut_bgl,
                combine_lut_layout_key: LayoutKey::next(),
                combine_lut_pipeline,
                hist_clear_bgl,
                hist_clear_layout_key: LayoutKey::next(),
                hist_clear_pipeline,
                hist_build_bgl,
                hist_build_layout_key: LayoutKey::next(),
                hist_build_pipeline,
                eye_adapt_bgl,
                eye_adapt_layout_key: LayoutKey::next(),
                eye_adapt_pipeline,
                bloom_fft,
                pixel_stylize_bgl,
                pixel_stylize_layout_key: LayoutKey::next(),
                pixel_stylize_pipeline,
                painterly_tensor_bgl,
                painterly_tensor_layout_key: LayoutKey::next(),
                painterly_tensor_pipeline,
                painterly_bg_bgl,
                painterly_bg_layout_key: LayoutKey::next(),
                painterly_bg_pipeline,
                painterly_splat_bgl,
                painterly_splat_layout_key: LayoutKey::next(),
                painterly_splat_pipeline,
                painterly_resolve_bgl,
                painterly_resolve_layout_key: LayoutKey::next(),
                painterly_resolve_pipeline,
                painterly_history_blend_bgl,
                painterly_history_blend_layout_key: LayoutKey::next(),
                painterly_history_blend_pipeline,
                glyph_ascii_bgl,
                glyph_ascii_layout_key: LayoutKey::next(),
                glyph_ascii_pipeline,
                temporal_upscale_bgl,
                taa_resolve_layout_key: LayoutKey::next(),
                taa_resolve_pipeline,
                fsr2_temporal_layout_key: LayoutKey::next(),
                fsr2_temporal_pipeline,
                fsr_easu_bgl,
                fsr_easu_layout_key: LayoutKey::next(),
                fsr_easu_pipeline,
                fsr_rcas_bgl,
                fsr_rcas_layout_key: LayoutKey::next(),
                fsr_rcas_pipeline,
                dof_coc_bgl,
                dof_coc_layout_key: LayoutKey::next(),
                dof_coc_pipeline,
                dof_gather_bgl,
                dof_gather_layout_key: LayoutKey::next(),
                dof_gather_pipeline,
                dof_combine_bgl,
                dof_combine_layout_key: LayoutKey::next(),
                dof_combine_pipeline,
                final_composite_bgl,
                final_composite_layout_key: LayoutKey::next(),
                final_composite_pipeline,
                export_final_composite_pipeline,
                debug_resolve_bgl,
                debug_resolve_layout_key: LayoutKey::next(),
                debug_resolve_pipeline,
                export_debug_resolve_pipeline,
                lighting_debug_bgl,
                lighting_debug_layout_key: LayoutKey::next(),
                lighting_debug_pipeline,
                export_lighting_debug_pipeline,
                vol_cull_bgl,
                vol_cull_layout_key: LayoutKey::next(),
                vol_cull_pipeline,
                vol_raymarch_bgl0,
                vol_raymarch_bgl1,
                vol_raymarch_layout0_key: LayoutKey::next(),
                vol_raymarch_layout1_key: LayoutKey::next(),
                vol_raymarch_pipeline,
                vol_shadow_gen_bgl,
                vol_shadow_gen_layout_key: LayoutKey::next(),
                vol_shadow_gen_pipeline,
                volfog_inject_bgl0,
                volfog_inject_bgl1,
                volfog_inject_layout0_key: LayoutKey::next(),
                volfog_inject_layout1_key: LayoutKey::next(),
                volfog_inject_pipeline,
                volfog_integrate_bgl,
                volfog_integrate_layout_key: LayoutKey::next(),
                volfog_integrate_pipeline,
                vol_fluid_bgl,
                vol_fluid_layout_key: LayoutKey::next(),
                vol_fluid_clear_pipeline,
                vol_fluid_emit_pipeline,
                vol_fluid_div_pipeline,
                vol_fluid_jacobi_pipeline,
                vol_fluid_advect_pipeline,
                vol_mpm_bgl,
                vol_mpm_layout_key: LayoutKey::next(),
                vol_mpm_clear_pipeline,
                vol_mpm_splat_pipeline,
                vol_mpm_resolve_pipeline,
                vol_splat_shade_bgl0,
                vol_splat_shade_bgl1,
                vol_splat_shade_layout0_key: LayoutKey::next(),
                vol_splat_shade_layout1_key: LayoutKey::next(),
                vol_splat_shade_pipeline,
                vol_splat_raster_bgl,
                vol_splat_raster_layout_key: LayoutKey::next(),
                vol_splat_raster_pipeline,
                vol_splat_stoch_bgl,
                vol_splat_stoch_layout_key: LayoutKey::next(),
                vol_splat_stoch_pipeline,
                vol_stoch_resolve_bgl,
                vol_stoch_resolve_layout_key: LayoutKey::next(),
                vol_splat_stoch_resolve_pipeline,
                vol_dual_comp_bgl,
                vol_dual_comp_layout_key: LayoutKey::next(),
                vol_dual_composite_pipeline,
                vol_splat_shadow_bgl,
                vol_splat_shadow_layout_key: LayoutKey::next(),
                vol_splat_shadow_pipeline,
            },
            virtual_w,
            virtual_h,
            rg_pool: TransientResourcePool::new(),
            bind_cache: BindGroupCache::new(),
            extracted: ExtractedTargets::default(),
            last_graph_stats: GraphStats::default(),
            last_pool_stats: TransientPoolStats::default(),
            scene_lighting: SceneLightingInput::default(),
            dir_shadow_res,
            dir_shadow_gen: 1,
            dir_shadow_tex,
            dir_shadow_view,
            dir_shadow_static_tex,
            dir_shadow_static_view,
            local_shadow_atlas_tex,
            local_shadow_atlas_view,
            local_shadow_static_tex,
            local_shadow_static_view,
            shadow_maps_never_rendered: true,
            last_shadow_signature: 0,
            last_static_shadow_ver: (0, 0),
            last_dynamic_shadow_ver: 0,
            last_had_dynamic_shadows: false,
            last_shadow_pass_ran: false,
            surfel_vol_a,
            surfel_vol_b,
            surfel_ping: false,
            prev_surfel_cascades: [[0.0; 4]; 4],
            surfel_ready: false,
            wrc_targets,
            wrc_ping: false,
            prev_wrc_bounds: [0.0; 4],
            wrc_ready: false,
            wrc_far_ping: false,
            wrc_far_ready: false,
            wrc_far_slice_cursor: 0,
            cached_far_bounds: CachedSceneFarBounds::default(),
            gi_static_frames: 0,
            gi_burst_frames: 2,
            last_gi_scene_sig: 0,
            last_gi_pool_gen: 0,
            frame_counter: 0,
            lut_never_baked: true,
            last_lut_signature: 0,
            last_lut_pass_ran: false,
            last_elapsed_time: 0.0,
            last_bloom_active: false,
            last_bloom_roi: compute_bloom_roi(virtual_w, virtual_h, init_fft_n),
            bloom_kernel_src_buf,
            bloom_kernel_src_dims,
            bloom_kernel_src_sig,
            bloom_kernel_src_gen: 1,
            bloom_kernel_freq_buf,
            bloom_kernel_freq_n: init_fft_n,
            bloom_kernel_freq_gen: 1,
            bloom_kernel_energy_buf,
            bloom_kernel_never_baked: true,
            last_bloom_kernel_sig: 0,
            last_bloom_kernel_pass_ran: false,
            scene_volumes: SceneVolumeInput::default(),
            vol_pool,
            last_volumes_active: false,
            last_pipeline_mode: StylizationPipelineMode::StylizedHdrToPixel,
            last_fog_active: false,
            vol_shadows_never_rendered: true,
            last_vol_shadow_signature: 0,
            last_vol_shadow_pass_ran: false,
            vol_sim_ping: false,
            vol_sim_needs_clear: true,
            vol_sim_step: 0,
            pending_fluid_impulses: Vec::new(),
            bound_pool_generation: 0,
            bound_padded_count: 0,
            last_splat_counts: (0, 0),
            last_debug_view: DebugView::Final,
            last_compare_mode: DebugCompareMode::Single,
            last_instance_entity_ids: Vec::new(),
            retained_materials_buf,
            retained_materials_cap,
            retained_materials_write_ver: 0,
            cpu_sort_staging_buf,
            cpu_sort_staging_cap: RADIX_BLOCK_SIZE,
            cpu_sort_staging_gen: 1,
            cpu_sorted_indices: Vec::new(),
            ui_overlay_live: crate::ui_overlay::UiOverlayRenderer::new(device, output_format),
            ui_overlay_export: crate::ui_overlay::UiOverlayRenderer::new(
                device,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            ),
            pending_ui_verts: Vec::new(),
            pending_ui_indices: Vec::new(),
            dynamic_textures: DynamicTexturePool::new(),
            scene_textured_surfaces: Vec::new(),
            pending_rtt_ui: Vec::new(),
            textured_surface_res: TexturedSurfacePassResources::new(device),
            custom_graphs: CustomRenderGraphRuntime::new(device),
            custom_graphs_persistent_dirty: false,
            painterly_history: None,
            temporal_history: None,
            temporal_frame_idx: 0,
            prev_upscaler_mode: UpscalerMode::Off,
            prev_render_dims: (virtual_w, virtual_h),
            prev_cam_eye: glam::Vec3::ZERO,
            prev_cam_forward: glam::Vec3::Z,
            prev_jitter_px: [0.0, 0.0],
            has_prev_frame: false,
            prev_view_proj: glam::Mat4::IDENTITY,
            prev_frame_time: 0.0,
            resolved_dir_cookie_slot: None,
            last_visible_estimate: 0,
        }
    }

    /// Set the 2D pixel-art retained UI quad batch composited on top of both live frames and PNG shots.
    pub fn set_ui_overlay_batch(
        &mut self,
        vertices: Vec<engine_ui::UiQuadVertex>,
        indices: Vec<u32>,
    ) {
        self.pending_ui_verts = vertices;
        self.pending_ui_indices = indices;
    }

    pub fn dynamic_textures(&self) -> &DynamicTexturePool {
        &self.dynamic_textures
    }

    pub fn dynamic_textures_mut(&mut self) -> &mut DynamicTexturePool {
        &mut self.dynamic_textures
    }

    pub fn set_scene_textured_surfaces(&mut self, items: Vec<SceneTexturedSurfaceItem>) {
        self.scene_textured_surfaces = items;
    }

    pub fn set_ui_rtt_batches(&mut self, batches: Vec<PendingRttUi>) {
        self.pending_rtt_ui = batches;
    }

    pub fn clear_transient_dynamic_textures(&mut self) {
        self.dynamic_textures.clear_transient();
        self.pending_rtt_ui.clear();
        self.scene_textured_surfaces.clear();
    }

    pub fn custom_graphs(&self) -> &CustomRenderGraphRuntime {
        &self.custom_graphs
    }

    pub fn custom_graphs_mut(&mut self) -> &mut CustomRenderGraphRuntime {
        &mut self.custom_graphs
    }

    pub fn register_custom_render_graph(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        spec: CustomRenderGraphSpec,
        shaders_by_uri: &std::collections::HashMap<String, String>,
    ) -> Result<(), String> {
        self.custom_graphs
            .register_graph(device, queue, spec, shaders_by_uri)
    }

    pub fn set_custom_graph_enabled(&mut self, name: &str, enabled: bool) -> bool {
        self.custom_graphs.set_graph_enabled(name, enabled)
    }

    pub fn set_custom_graph_param(
        &mut self,
        queue: &wgpu::Queue,
        graph_name: &str,
        buf_name: &str,
        floats: &[f32],
    ) -> Result<(), String> {
        self.custom_graphs
            .set_param_floats(queue, graph_name, buf_name, floats)
    }

    pub fn reset_custom_graphs_persistent(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.custom_graphs.reset_persistent(device, queue);
        self.custom_graphs_persistent_dirty = false;
        self.reset_painterly_history();
        self.reset_temporal_history();
    }

    pub fn reset_painterly_history(&mut self) {
        if let Some(ref mut pair) = self.painterly_history {
            pair.reset();
        }
    }

    /// Invalidate persistent temporal history (TAA / FSR 2) and motion vectors for one frame
    /// (called on scene load, Play/Stop transitions, resize, or camera cuts).
    pub fn reset_temporal_history(&mut self) {
        if let Some(ref mut pair) = self.temporal_history {
            pair.reset();
        }
        self.has_prev_frame = false;
        self.temporal_frame_idx = 0;
        self.prev_jitter_px = [0.0, 0.0];
    }

    pub fn mark_custom_graphs_persistent_dirty(&mut self) {
        self.custom_graphs_persistent_dirty = true;
    }

    pub fn clear_custom_graphs(&mut self) {
        self.custom_graphs.clear_all();
        self.custom_graphs_persistent_dirty = false;
    }

    fn encode_pending_rtt_ui(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.pending_rtt_ui.is_empty() {
            return;
        }
        for batch in &self.pending_rtt_ui {
            let _ = self.dynamic_textures.ensure_slot(
                device,
                &batch.target_slot,
                batch.width,
                batch.height,
                DynamicTextureFormat::Rgba8UnormSrgb,
            );
        }
        let mut draw_list: Vec<(
            &wgpu::TextureView,
            wgpu::TextureFormat,
            &[engine_ui::UiQuadVertex],
            &[u32],
        )> = Vec::with_capacity(self.pending_rtt_ui.len());
        for batch in &self.pending_rtt_ui {
            if let Some(entry) = self.dynamic_textures.get(&batch.target_slot) {
                draw_list.push((
                    &entry.view,
                    entry.wgpu_format,
                    &batch.vertices,
                    &batch.indices,
                ));
            }
        }
        self.ui_overlay_live
            .render_rtt_batches(device, queue, encoder, &draw_list);
    }

    /// Update live scene lights (Point, Spot, Rect, SkyLight, Directional shadow params, scene AABB)
    /// prior to `encode_frame` / `render_frame_to_rgba8`.
    pub fn set_scene_lighting(&mut self, input: SceneLightingInput) {
        if input.scene_bounds_min != self.cached_far_bounds.bounds_min
            || input.scene_bounds_max != self.cached_far_bounds.bounds_max
        {
            self.cached_far_bounds =
                CachedSceneFarBounds::from_aabb(input.scene_bounds_min, input.scene_bounds_max);
            self.wrc_far_ready = false;
            self.gi_burst_frames = self.gi_burst_frames.max(2);
            self.gi_static_frames = 0;
        }
        self.scene_lighting = input;
    }

    pub fn set_dir_cookie_slot(&mut self, slot: Option<String>) {
        self.resolved_dir_cookie_slot = slot
            .map(|s| s.trim().strip_prefix("dyn://").unwrap_or(s.trim()).to_string())
            .filter(|s| !s.is_empty());
    }

    /// Update live Smolder volumes (`VolumeComp` entities + `.cvol` sparse brick frames)
    /// prior to `encode_frame` / `render_frame_to_rgba8`.
    pub fn set_scene_volumes(&mut self, input: SceneVolumeInput) {
        self.scene_volumes = input;
    }

    pub fn last_shadow_pass_ran(&self) -> bool {
        self.last_shadow_pass_ran
    }

    pub fn last_lut_pass_ran(&self) -> bool {
        self.last_lut_pass_ran
    }

    pub fn last_vol_shadow_pass_ran(&self) -> bool {
        self.last_vol_shadow_pass_ran
    }

    /// Queue a one-shot world-space velocity impulse into any overlapping GPU 3D FluidSim volume.
    pub fn push_fluid_impulse(&mut self, position: [f32; 3], direction: [f32; 3], radius: f32, strength: f32) {
        self.pending_fluid_impulses.push(FluidForceGpu {
            pos_radius: [position[0], position[1], position[2], radius.max(0.2)],
            dir_strength: [direction[0], direction[1], direction[2], strength],
            kind_pad: [3, 0, 0, 0],
        });
    }

    /// Reset all 4 GPU 3D FluidSim / MpmInject volume slots to empty on Edit/Play rollback.
    pub fn reset_volume_sim(&mut self) {
        self.vol_sim_needs_clear = true;
        self.vol_sim_step = 0;
        self.vol_sim_ping = false;
        self.pending_fluid_impulses.clear();
    }

    pub fn virtual_size(&self) -> (u32, u32) {
        (self.virtual_w, self.virtual_h)
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.res.output_format
    }

    pub fn last_graph_stats(&self) -> &GraphStats {
        &self.last_graph_stats
    }

    pub fn gpu_timestamps_enabled(&self) -> bool {
        self.res.gpu_profiler.is_enabled()
    }

    pub fn last_gpu_pass_timings(&self) -> Vec<GpuPassTiming> {
        self.res.gpu_profiler.last_timings()
    }

    pub fn last_gpu_total_ms(&self) -> f32 {
        self.res.gpu_profiler.last_total_ms()
    }

    pub fn last_pool_stats(&self) -> TransientPoolStats {
        self.last_pool_stats
    }

    pub fn bind_cache_stats(&self) -> BindGroupCacheStats {
        self.bind_cache.stats()
    }

    pub fn extracted_targets(&self) -> &ExtractedTargets {
        &self.extracted
    }

    pub fn ensure_virtual_size(
        &mut self,
        _device: &wgpu::Device,
        win_w: u32,
        win_h: u32,
        pixel_scale: u32,
    ) {
        let vw = (win_w / pixel_scale.max(1)).max(32);
        let vh = (win_h / pixel_scale.max(1)).max(32);
        if (self.virtual_w, self.virtual_h) != (vw, vh) {
            self.reset_painterly_history();
            self.reset_temporal_history();
        }
        self.virtual_w = vw;
        self.virtual_h = vh;
    }

    /// Upload a new linear HDR convolution bloom kernel texture (e.g. Fab `.exr`/`.hdr` asset).
    /// Automatically invalidates the dirty-cached GPU frequency spectrum only when content changes.
    pub fn set_bloom_kernel(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kernel: &BloomKernelData,
    ) {
        if kernel.signature == self.bloom_kernel_src_sig
            && (kernel.width, kernel.height) == self.bloom_kernel_src_dims
        {
            return;
        }
        let byte_len = (kernel.rgba_f32.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        if self.bloom_kernel_src_buf.size() != byte_len {
            self.bloom_kernel_src_buf = wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("bloom_kernel_src_f32"),
                    contents: bytemuck::cast_slice(&kernel.rgba_f32),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                },
            );
            self.bloom_kernel_src_gen = self.bloom_kernel_src_gen.wrapping_add(1);
        } else {
            queue.write_buffer(
                &self.bloom_kernel_src_buf,
                0,
                bytemuck::cast_slice(&kernel.rgba_f32),
            );
        }
        self.bloom_kernel_src_dims = (kernel.width, kernel.height);
        self.bloom_kernel_src_sig = kernel.signature;
        self.bloom_kernel_never_baked = true;
    }

    /// True if the dirty-cached FFT Convolution Bloom kernel spectrum re-baked on the most recent frame.
    pub fn last_bloom_kernel_pass_ran(&self) -> bool {
        self.last_bloom_kernel_pass_ran
    }

    pub fn update_palette(
        &self,
        queue: &wgpu::Queue,
        palette: &PalettePreset,
        use_color_ramps: bool,
    ) {
        let u = palette.to_uniform(use_color_ramps);
        queue.write_buffer(&self.res.palette_buf, 0, bytemuck::bytes_of(&u));
    }

    fn sync_radix_sorter(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuSplatPool,
    ) {
        let sort_slots = pool.sort_slot_count();
        if self.bound_pool_generation == pool.generation
            && self.bound_padded_count == sort_slots
        {
            return;
        }
        self.res.radix_sorter.prepare(
            device,
            queue,
            &pool.sort_keys_buf,
            &pool.sort_vals_buf,
            sort_slots,
            Some(&pool.draw_indirect_buf),
        );
        self.res.radix_sorter.prepare_clustered_range(
            device,
            self.res.cluster_culler.cull_meta_buf(),
            &pool.draw_indirect_buf,
        );
        self.bound_pool_generation = pool.generation;
        self.bound_padded_count = sort_slots;
    }

    fn sync_retained_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuSplatPool,
    ) {
        let ver = pool.material_write_count();
        if ver == self.retained_materials_write_ver && !pool.materials_cpu.is_empty() {
            return;
        }
        let needed = (pool.materials_cpu.len() as u32).max(1);
        if needed > self.retained_materials_cap {
            let new_cap = needed.next_power_of_two().max(256);
            self.retained_materials_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("renderer_retained_materials"),
                size: (new_cap as u64) * std::mem::size_of::<MaterialGpu>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.retained_materials_cap = new_cap;
        }
        if !pool.materials_cpu.is_empty() {
            queue.write_buffer(
                &self.retained_materials_buf,
                0,
                bytemuck::cast_slice(&pool.materials_cpu),
            );
        }
        self.retained_materials_write_ver = ver;
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_frame_inputs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuSplatPool,
        cpu_splats_for_cpu_sort: &[SplatGpu],
        camera: &OrbitCamera,
        settings: &RenderSettings,
        elapsed_time: f32,
        upscale: u32,
    ) -> FramePrep {
        pool.flush_dirty_clusters(queue);
        self.sync_radix_sorter(device, queue, pool);
        self.sync_retained_materials(device, queue, pool);

        // Resize directional CSM texture if shadow_resolution setting changed
        let desired_shadow_res = settings.lighting.shadow_resolution.clamp(256, 2048);
        if desired_shadow_res != self.dir_shadow_res {
            let (tex, view) = create_depth_shadow_tex(
                device,
                "dir_csm_shadow_map",
                desired_shadow_res * 2,
                desired_shadow_res,
            );
            let (static_tex, static_view) = create_depth_shadow_tex(
                device,
                "dir_csm_shadow_static",
                desired_shadow_res * 2,
                desired_shadow_res,
            );
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dir_shadow_resize_clear"),
            });
            clear_depth_view(&mut enc, &view, "dir_shadow_resize_clear");
            clear_depth_view(&mut enc, &static_view, "dir_shadow_static_resize_clear");
            queue.submit(Some(enc.finish()));
            self.dir_shadow_tex = tex;
            self.dir_shadow_view = view;
            self.dir_shadow_static_tex = static_tex;
            self.dir_shadow_static_view = static_view;
            self.dir_shadow_res = desired_shadow_res;
            self.dir_shadow_gen = self.dir_shadow_gen.wrapping_add(1);
            self.shadow_maps_never_rendered = true;
        }

        // Snapshot exact 64-bit EntityIds for O(1) picking from RT5 (R32Uint instance_idx + 1)
        self.last_instance_entity_ids.clear();
        self.last_instance_entity_ids
            .extend(pool.instances_cpu.iter().map(|i| i.entity_id()));

        let (vw, vh) = self.virtual_size();
        let upscaler_mode = settings.post.upscaler_mode;
        let eff_scale = settings.post.effective_render_scale();
        let (render_w, render_h) = if eff_scale < 0.999 {
            (
                ((vw as f32) * eff_scale).round().clamp(32.0, vw as f32) as u32,
                ((vh as f32) * eff_scale).round().clamp(32.0, vh as f32) as u32,
            )
        } else {
            (vw, vh)
        };
        let jitter_px = if matches!(
            upscaler_mode,
            UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
        ) {
            halton_jitter_23(self.temporal_frame_idx)
        } else {
            [0.0, 0.0]
        };
        let cam_u = camera.build_uniform_jittered(render_w, render_h, elapsed_time, jitter_px);
        let cam_unjittered_u = camera.build_uniform(render_w, render_h, elapsed_time);
        let opaque_earlyz_active = settings.sort_mode == SortMode::GpuRadix
            && settings.pipeline_mode != StylizationPipelineMode::PainterlyImpasto;
        let cluster_cull_active = opaque_earlyz_active && pool.cluster_count > 0;
        let mut style_u = settings.to_uniform(pool.splat_count, pool.sort_slot_count());
        if opaque_earlyz_active {
            style_u.counts_debug[3] |= 2;
        }
        let mut style_final_u = style_u;
        style_final_u.counts_debug[2] = DebugView::Final as u32;
        queue.write_buffer(&self.res.cam_buf, 0, bytemuck::bytes_of(&cam_u));
        if cluster_cull_active {
            self.res.occlusion_hiz.ensure_size(device, queue, render_w, render_h);
            self.res.cluster_culler.prepare(
                device,
                queue,
                &self.res.cam_buf,
                cam_u.view_proj,
                &pool.clusters_buf,
                &pool.instances_buf,
                &pool.draw_indirect_buf,
                pool.generation,
                pool.instance_write_count(),
                pool.cluster_count,
                settings.splat_scale,
                true,
                &self.res.occlusion_hiz,
            );
        }
        let sh_eval_active = pool.sh_splat_count > 0
            && settings.sh_max_degree > 0
            && settings.sh_strength > 1e-4;
        if sh_eval_active {
            let sh_u = ShEvalUniform {
                counts: [pool.splat_count, settings.sh_max_degree.min(3) as u32, 0, 0],
                params: [settings.sh_strength.clamp(0.0, 2.0), 0.0, 0.0, 0.0],
            };
            queue.write_buffer(&self.res.sh_eval_buf, 0, bytemuck::bytes_of(&sh_u));
        }
        self.dynamic_textures.ensure_fallbacks(device, queue);
        let cur_vp = glam::Mat4::from_cols_array_2d(&cam_unjittered_u.view_proj);
        let cur_eye = camera.eye_position();
        let (cur_fwd, _, _) = camera.basis();
        let cam_cut = !self.has_prev_frame
            || (cur_eye - self.prev_cam_eye).length_squared() > 6.25
            || cur_fwd.dot(self.prev_cam_forward) < 0.85;
        let temporal_invalidate = cam_cut
            || self.prev_upscaler_mode != upscaler_mode
            || self.prev_render_dims != (render_w, render_h)
            || self
                .temporal_history
                .as_ref()
                .is_some_and(|h| h.width != vw || h.height != vh);
        if temporal_invalidate {
            if let Some(ref mut h) = self.temporal_history {
                h.reset();
            }
        }
        let history_valid_frame = self.has_prev_frame && !cam_cut;
        self.textured_surface_res.prepare(
            device,
            queue,
            self.prev_view_proj,
            cur_vp,
            history_valid_frame,
            &self.scene_textured_surfaces,
        );
        let needs_velocity = matches!(
            upscaler_mode,
            UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
        ) || (settings.pipeline_mode == StylizationPipelineMode::PainterlyImpasto
            && settings.painterly.history_enabled);
        let temporal_u = TemporalUniform {
            prev_unjittered_vp: self.prev_view_proj.to_cols_array_2d(),
            cur_unjittered_vp: cam_unjittered_u.view_proj,
            jitter_params: [
                jitter_px[0],
                jitter_px[1],
                self.prev_jitter_px[0],
                self.prev_jitter_px[1],
            ],
            flags: [
                if history_valid_frame && needs_velocity { 1 } else { 0 },
                upscaler_mode as u32,
                self.temporal_frame_idx,
                self.prev_frame_time.to_bits(),
            ],
        };
        queue.write_buffer(&self.res.temporal_buf, 0, bytemuck::bytes_of(&temporal_u));

        let temp_hist_valid = if matches!(
            upscaler_mode,
            UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
        ) {
            let needs_new = self
                .temporal_history
                .as_ref()
                .is_none_or(|h| h.width != vw || h.height != vh);
            if needs_new {
                self.temporal_history = Some(TemporalHistoryPair::create(device, vw, vh));
            }
            !temporal_invalidate && self.temporal_history.as_ref().is_some_and(|h| h.valid)
        } else {
            self.temporal_history = None;
            false
        };
        let sky_reproj = if temp_hist_valid && cur_vp.determinant().abs() > 1e-8 {
            (self.prev_view_proj * cur_vp.inverse()).to_cols_array_2d()
        } else {
            glam::Mat4::IDENTITY.to_cols_array_2d()
        };
        let upscaler_u = UpscalerUniform::from_settings(
            &settings.post,
            render_w,
            render_h,
            vw,
            vh,
            jitter_px,
            self.prev_jitter_px,
            temp_hist_valid,
            self.temporal_frame_idx,
            sky_reproj,
        );
        queue.write_buffer(&self.res.upscaler_buf, 0, bytemuck::bytes_of(&upscaler_u));
        let rcas_active = settings.post.fsr_rcas_sharpness.clamp(0.0, 1.0) > 1e-4;
        let dof_mode = settings.post.dof.mode;
        let dof_stage = settings.post.dof.stage;
        if dof_mode != DofMode::Off {
            let dof_u = DofUniform::from_settings(&settings.post, vw, vh, camera.fov_y_deg);
            queue.write_buffer(&self.res.dof_buf, 0, bytemuck::bytes_of(&dof_u));
        }
        if self.custom_graphs_persistent_dirty {
            self.custom_graphs.reset_persistent(device, queue);
            self.custom_graphs_persistent_dirty = false;
        }
        if !self.custom_graphs.is_empty() {
            let dt = (elapsed_time - self.prev_frame_time).clamp(0.0, 0.25);
            let ow = vw * upscale.max(1);
            let oh = vh * upscale.max(1);
            self.custom_graphs.write_frame_uniform(
                device,
                queue,
                cur_vp,
                self.prev_view_proj,
                elapsed_time,
                dt,
                vw,
                vh,
                ow,
                oh,
                upscale.max(1),
                self.frame_counter as u32,
            );
            for hook in [
                CustomRenderHook::AfterGeometry,
                CustomRenderHook::AfterLighting,
                CustomRenderHook::AfterStylize,
                CustomRenderHook::BeforeBloom,
                CustomRenderHook::AfterBloom,
            ] {
                self.custom_graphs.prepare_fragment_pipelines_for_hook(
                    device,
                    hook,
                    VirtualTargets::SCENE_HDR_FORMAT,
                );
            }
            self.custom_graphs.prepare_fragment_pipelines_for_hook(
                device,
                CustomRenderHook::AfterFinalComposite,
                self.res.output_format,
            );
            self.custom_graphs.prepare_fragment_pipelines_for_hook(
                device,
                CustomRenderHook::AfterFinalComposite,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            );
        }
        self.prev_view_proj = cur_vp;
        self.prev_cam_eye = cur_eye;
        self.prev_cam_forward = cur_fwd;
        self.prev_jitter_px = jitter_px;
        self.prev_upscaler_mode = upscaler_mode;
        self.prev_render_dims = (render_w, render_h);
        self.has_prev_frame = true;
        self.prev_frame_time = elapsed_time;
        queue.write_buffer(&self.res.style_buf, 0, bytemuck::bytes_of(&style_u));
        queue.write_buffer(
            &self.res.style_final_buf,
            0,
            bytemuck::bytes_of(&style_final_u),
        );
        pool.reset_draw_indirect(queue);
        self.last_splat_counts = (pool.splat_count, pool.padded_count);
        self.last_debug_view = settings.debug_view;
        let effective_compare = if settings.debug_config.compare_mode == DebugCompareMode::SplitScreen
            && settings.debug_view == DebugView::Final
        {
            DebugCompareMode::Single
        } else {
            settings.debug_config.compare_mode
        };
        self.last_compare_mode = effective_compare;
        let compare_active = effective_compare != DebugCompareMode::Single;

        // Prepare Phase 3 lighting, Texel-Snapped CSM cascades, Local Shadow Atlas jobs & Sky L2 SH
        let frame_idx = self.frame_counter;
        let mut prepared = prepare_frame_lighting(
            &self.scene_lighting,
            camera,
            settings,
            pool.splat_count,
            frame_idx,
        );
        if self.surfel_ready {
            prepared.uniform.surfel_prev_cascades = self.prev_surfel_cascades;
            prepared.uniform.surfel_meta[1] = 0;
        } else {
            prepared.uniform.surfel_prev_cascades = prepared.uniform.surfel_cascades;
            prepared.uniform.surfel_meta[1] = 1;
        }
        let max_lights = prepared.gpu_lights.len().min(MAX_LOCAL_LIGHTS + 1);
        queue.write_buffer(
            &self.res.lights_buf,
            0,
            bytemuck::cast_slice(&prepared.gpu_lights[..max_lights]),
        );
        let max_slots = prepared.shadow_slots.len().min(64);
        queue.write_buffer(
            &self.res.shadow_slots_buf,
            0,
            bytemuck::cast_slice(&prepared.shadow_slots[..max_slots]),
        );

        let (shadow_static_ranges, shadow_dynamic_ranges) = pool.shadow_partition();
        let has_dynamic_shadows = !shadow_dynamic_ranges.is_empty();
        let static_shadow_ver = (pool.generation, pool.static_shadow_ver());
        let dynamic_shadow_ver = pool.dynamic_shadow_ver();
        let needs_shadows = compare_active
            || (!settings.debug_view.is_gbuffer_only() && !settings.debug_view.is_ao_only());
        let has_shadow_jobs = !prepared.dir_jobs.is_empty() || !prepared.local_jobs.is_empty();
        let shader_anim_shadow_tick = settings.animate
            && pool.has_shader_anim_splats()
            && has_dynamic_shadows
            && (elapsed_time.to_bits() != self.last_elapsed_time.to_bits());
        let shadow_static_dirty = needs_shadows
            && has_shadow_jobs
            && (self.shadow_maps_never_rendered
                || self.last_shadow_signature != prepared.shadow_signature
                || self.last_static_shadow_ver != static_shadow_ver);
        let shadow_dynamic_dirty = needs_shadows
            && has_shadow_jobs
            && (shadow_static_dirty
                || shader_anim_shadow_tick
                || (has_dynamic_shadows && self.last_dynamic_shadow_ver != dynamic_shadow_ver)
                || (self.last_had_dynamic_shadows && !has_dynamic_shadows));
        let shadow_dirty = shadow_static_dirty || shadow_dynamic_dirty;

        if shadow_dirty {
            if shadow_static_dirty && pool.cluster_count > 0 {
                self.res.shadow_culler.prepare(
                    device,
                    &self.res.shadow_pass_buf,
                    &pool.clusters_buf,
                    &pool.instances_buf,
                    pool.generation,
                    pool.cluster_count,
                );
            }
            let mut job_idx = 0usize;
            for job in prepared.dir_jobs.iter().chain(prepared.local_jobs.iter()) {
                if job_idx >= MAX_SHADOW_JOBS {
                    break;
                }
                queue.write_buffer(
                    &self.res.shadow_pass_buf,
                    (job_idx as u64) * SHADOW_UNIFORM_STRIDE,
                    bytemuck::bytes_of(&job.uniform),
                );
                if shadow_static_dirty && pool.cluster_count > 0 {
                    let is_ortho = job.uniform.params[0] > 0.5;
                    let texel_ws = if is_ortho {
                        1.0 / job.uniform.proj_focal[0].max(1e-4)
                    } else {
                        0.0
                    };
                    self.res.shadow_culler.write_job_config(
                        queue,
                        job_idx,
                        pool.cluster_count,
                        1, // static_only
                        texel_ws,
                        is_ortho,
                    );
                }
                job_idx += 1;
            }
            if shadow_static_dirty {
                self.last_shadow_signature = prepared.shadow_signature;
                self.last_static_shadow_ver = static_shadow_ver;
                self.shadow_maps_never_rendered = false;
            }
            self.last_dynamic_shadow_ver = dynamic_shadow_ver;
            self.last_had_dynamic_shadows = has_dynamic_shadows;
        }
        self.last_shadow_pass_ran = shadow_dirty;

        let needs_surfel = compare_active
            || (!settings.debug_view.is_gbuffer_only()
                && !settings.debug_view.is_direct_only()
                && !settings.debug_view.is_volume_debug());
        let run_surfel_gi = needs_surfel
            && settings.lighting.gi_tier != GiTier::SkyShOnly
            && pool.splat_count > 0;
        let needs_wrc = compare_active
            || (!settings.debug_view.is_gbuffer_only()
                && !settings.debug_view.is_direct_only()
                && !settings.debug_view.is_ao_only()
                && !settings.debug_view.is_volume_debug());
        let run_world_rc = needs_wrc
            && settings.lighting.gi_tier == GiTier::WorldRcVctSsr
            && settings.debug_config.show_flags.world_rc
            && pool.splat_count > 0;

        // Use cached full-scene bounds for world-locked C3 & Far World RC (recomputed only when scene AABB changes).
        let far_bounds = self.cached_far_bounds;
        prepared.uniform.surfel_cascades[3] = far_bounds.c3_bounds;
        if !self.surfel_ready {
            prepared.uniform.surfel_prev_cascades[3] = far_bounds.c3_bounds;
        }

        let wrc_bounds = compute_near_rc_bounds(camera, &far_bounds, prepared.uniform.surfel_cascades);
        let wrc_world_size = wrc_bounds[3];
        let wrc_intervals = compute_world_rc_intervals(wrc_world_size, prepared.uniform.surfel_cascades);
        let far_rc_bounds = far_bounds.far_rc_bounds;

        // Deterministic GI scene signature for burst warmup & static convergence freeze
        let gi_scene_sig = {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut h = DefaultHasher::new();
            bytemuck::bytes_of(&prepared.uniform.sky_sh).hash(&mut h);
            bytemuck::bytes_of(&prepared.uniform.sky_zenith).hash(&mut h);
            bytemuck::bytes_of(&prepared.uniform.sky_horizon).hash(&mut h);
            bytemuck::bytes_of(&prepared.uniform.gi_weights).hash(&mut h);
            bytemuck::bytes_of(&prepared.uniform.gi_flags).hash(&mut h);
            bytemuck::bytes_of(&prepared.uniform.ao_gi_params).hash(&mut h);
            bytemuck::bytes_of(&prepared.uniform.rc_gi_params).hash(&mut h);
            bytemuck::bytes_of(&prepared.uniform.debug_flags).hash(&mut h);
            bytemuck::bytes_of(&style_u.sun_relight).hash(&mut h);
            bytemuck::bytes_of(&style_u.sun_color).hash(&mut h);
            prepared.shadow_signature.hash(&mut h);
            static_shadow_ver.hash(&mut h);
            dynamic_shadow_ver.hash(&mut h);
            pool.generation.hash(&mut h);
            for l in prepared.gpu_lights.iter().take(max_lights) {
                bytemuck::bytes_of(l).hash(&mut h);
            }
            h.finish()
        };

        let pool_gen_changed = self.last_gi_pool_gen != pool.generation;
        let gi_sig_changed = self.last_gi_scene_sig != gi_scene_sig;
        let mut cascade_shifted = [false; 4];
        for c in 0..4usize {
            let cur = prepared.uniform.surfel_cascades[c];
            let prv = self.prev_surfel_cascades[c];
            cascade_shifted[c] = !self.surfel_ready
                || (0..4).any(|k| (cur[k] - prv[k]).abs() > 1e-4);
        }
        let wrc_shifted = !self.wrc_ready
            || (0..4).any(|k| (wrc_bounds[k] - self.prev_wrc_bounds[k]).abs() > 1e-4);
        let any_dynamic_gi = has_dynamic_shadows
            || shader_anim_shadow_tick
            || shadow_dirty
            || gi_sig_changed
            || wrc_shifted
            || cascade_shifted.iter().any(|&s| s);

        if pool_gen_changed || !self.surfel_ready || !self.wrc_far_ready {
            self.gi_burst_frames = self.gi_burst_frames.max(2);
            self.gi_static_frames = 0;
        } else if any_dynamic_gi {
            self.gi_static_frames = 0;
        } else if run_surfel_gi || run_world_rc {
            self.gi_static_frames = self.gi_static_frames.saturating_add(1);
        }
        self.last_gi_scene_sig = gi_scene_sig;
        self.last_gi_pool_gen = pool.generation;

        // Multi-rate cascade scheduler:
        // - Warmup/Scene-change burst (2 frames): update all 4 cascades + all 16 Far RC Z-slices
        // - Static converged (>= 8 static frames): freeze Surfel & Far RC (0.00 ms, bit-exact zero shimmer)
        // - Active / moving camera / dynamic lights:
        //     C0: 1x/frame, C1: 1/2 Hz, C2: 1/4 Hz, C3 (full-scene macro): 1/8 Hz (or immediate on bounds shift)
        //     Far World RC (16^3): time-sliced 4 Z-slices/frame (1/4 Hz full refresh)
        let is_burst = self.gi_burst_frames > 0;
        let is_static_frozen = !is_burst && self.gi_static_frames >= 8 && !any_dynamic_gi;

        let surfel_update_mask: u32 = if !run_surfel_gi {
            0
        } else if is_burst {
            0b1111
        } else if is_static_frozen {
            0
        } else {
            let mut m = 1u32; // C0 every active frame
            if (frame_idx % 2 == 0) || cascade_shifted[1] {
                m |= 1u32 << 1;
            }
            if (frame_idx % 4 == 0) || cascade_shifted[2] {
                m |= 1u32 << 2;
            }
            if (frame_idx % 8 == 0) || cascade_shifted[3] {
                m |= 1u32 << 3;
            }
            m
        };

        let (far_rc_z_start, far_rc_z_count, far_rc_reset) = if !run_world_rc {
            (0u32, 0u32, 0u32)
        } else if is_burst || !self.wrc_far_ready {
            (0u32, WRC_FAR_DIM, if !self.wrc_far_ready { 1u32 } else { 0u32 })
        } else if is_static_frozen {
            (0u32, 0u32, 0u32)
        } else {
            let z_start = self.wrc_far_slice_cursor % WRC_FAR_DIM;
            let z_count = 4u32.min(WRC_FAR_DIM - z_start);
            (z_start, z_count, 0u32)
        };

        if is_burst && (run_surfel_gi || run_world_rc) {
            self.gi_burst_frames = self.gi_burst_frames.saturating_sub(1);
        }

        prepared.uniform.surfel_meta[2] = surfel_update_mask;
        prepared.uniform.surfel_meta[3] = (frame_idx as u32) & 7;
        queue.write_buffer(&self.res.lighting_buf, 0, bytemuck::bytes_of(&prepared.uniform));

        let prev_wrc_valid = if self.wrc_ready { 1u32 } else { 0u32 };
        let prev_wrc_bounds = if self.wrc_ready {
            self.prev_wrc_bounds
        } else {
            wrc_bounds
        };
        let far_rc_valid_after = self.wrc_far_ready || (run_world_rc && far_rc_z_count > 0);
        let rc_active_flag = (if run_world_rc { 1u32 } else { 0u32 })
            | (if far_rc_valid_after { 2u32 } else { 0u32 });
        for c in 0..4usize {
            let probe_dim = match c {
                0 => WRC_C0_DIM,
                1 => WRC_C1_DIM,
                2 => WRC_C2_DIM,
                _ => WRC_C3_DIM,
            };
            let oct_dim = 4u32 << c;
            let wrc_u = WorldRcUniform {
                bounds: wrc_bounds,
                prev_bounds: prev_wrc_bounds,
                intervals: wrc_intervals,
                cascade_meta: [c as u32, probe_dim, oct_dim, prev_wrc_valid],
                screen_meta: [render_w, render_h, WRC_MAX_C0_PROBES, rc_active_flag],
                far_bounds: far_rc_bounds,
                far_meta: [far_rc_z_start, far_rc_z_count, far_rc_reset, WRC_FAR_DIM],
            };
            queue.write_buffer(&self.res.world_rc.u_bufs[c], 0, bytemuck::bytes_of(&wrc_u));
        }
        let wrc_ping = self.wrc_ping;
        let wrc_far_ping = self.wrc_far_ping;
        if run_world_rc {
            self.wrc_ping = !self.wrc_ping;
            self.prev_wrc_bounds = wrc_bounds;
            self.wrc_ready = true;
            if far_rc_z_count > 0 {
                self.wrc_far_ping = !self.wrc_far_ping;
                self.wrc_far_ready = true;
                if far_rc_z_count < WRC_FAR_DIM {
                    self.wrc_far_slice_cursor = (far_rc_z_start + far_rc_z_count) % WRC_FAR_DIM;
                } else {
                    self.wrc_far_slice_cursor = 0;
                }
            }
        }
        let surfel_ping = self.surfel_ping;
        if run_surfel_gi && surfel_update_mask != 0 {
            self.surfel_ping = !self.surfel_ping;
            for c in 0..4usize {
                if (surfel_update_mask & (1u32 << c)) != 0 || !self.surfel_ready {
                    self.prev_surfel_cascades[c] = prepared.uniform.surfel_cascades[c];
                }
            }
            self.surfel_ready = true;
        }

        // Phase 4: Dirty-cached 32^3 Color LUT, Exposure, Bloom & FinalComposite uniforms
        let lut_u = CombineLutUniform::from_settings(&settings.color);
        let lut_sig = lut_u.signature();
        let lut_dirty = (compare_active
            || matches!(settings.debug_view, DebugView::Final | DebugView::Clay))
            && (self.lut_never_baked || self.last_lut_signature != lut_sig);
        if lut_dirty {
            queue.write_buffer(&self.res.lut_buf, 0, bytemuck::bytes_of(&lut_u));
            self.last_lut_signature = lut_sig;
            self.lut_never_baked = false;
        }
        self.last_lut_pass_ran = lut_dirty;

        let dt = (elapsed_time - self.last_elapsed_time).clamp(1.0 / 120.0, 0.1);
        let reset_exp = frame_idx == 0;
        self.last_elapsed_time = elapsed_time;
        let exp_u = ExposureUniform::from_settings(&settings.post, dt, reset_exp);
        queue.write_buffer(&self.res.exposure_buf, 0, bytemuck::bytes_of(&exp_u));

        let bloom_active = (settings.post.bloom_enabled
            && settings.debug_config.show_flags.bloom
            && settings.post.bloom_intensity > 1e-4)
            || settings.debug_view == DebugView::Bloom;
        self.last_bloom_active = bloom_active;

        let fft_n = settings.post.bloom_fft_size.dim();
        if self.bloom_kernel_freq_n != fft_n {
            self.bloom_kernel_freq_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bloom_kernel_freq_f32"),
                size: bloom_freq_buf_size(fft_n),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.bloom_kernel_freq_n = fft_n;
            self.bloom_kernel_freq_gen = self.bloom_kernel_freq_gen.wrapping_add(1);
            self.bloom_kernel_never_baked = true;
        }
        let (bloom_u, bloom_roi) = ConvolutionBloomUniform::from_settings(
            &settings.post,
            vw,
            vh,
            self.bloom_kernel_src_dims.0,
            self.bloom_kernel_src_dims.1,
        );
        self.last_bloom_roi = bloom_roi;
        queue.write_buffer(&self.res.bloom_buf, 0, bytemuck::bytes_of(&bloom_u));

        let kernel_sig = bloom_u.kernel_bake_signature(self.bloom_kernel_src_sig);
        let run_final_chain_for_bloom = compare_active
            || matches!(
                settings.debug_view,
                DebugView::Final | DebugView::Clay | DebugView::Bloom
            );
        let bloom_kernel_dirty = bloom_active
            && run_final_chain_for_bloom
            && (self.bloom_kernel_never_baked || self.last_bloom_kernel_sig != kernel_sig);
        if bloom_kernel_dirty {
            self.last_bloom_kernel_sig = kernel_sig;
            self.bloom_kernel_never_baked = false;
        }
        self.last_bloom_kernel_pass_ran = bloom_kernel_dirty;

        // Smolder Volume Pool sync, Phase 3 4-Moment MBOIT Shadow Slot Allocation, Phase 4 VolFog & Track B VolSplats
        let vol_changed = self.vol_pool.sync_volumes(device, queue, &self.scene_volumes);
        let vol_show_on =
            settings.debug_config.show_flags.volumetrics || settings.debug_view.is_volume_debug();
        let fog_active = settings.volumetric_fog.enabled && vol_show_on;
        let volumes_active =
            (settings.volume.enabled && vol_show_on && self.vol_pool.volume_count > 0) || fog_active;
        let vol_splats_active = settings.volume.enabled && vol_show_on && pool.has_vol_media();
        let vol_splat_blend = if settings.debug_view == DebugView::VolSplatOverdraw {
            VolSplatBlendMode::SortedAlpha
        } else {
            settings
                .volume
                .vol_splat_blend_mode
                .resolve(settings.pipeline_mode)
        };
        self.last_volumes_active = volumes_active || vol_splats_active;
        self.last_pipeline_mode = settings.pipeline_mode;
        self.last_fog_active = fog_active;

        let vol_splat_bounds = if vol_splats_active {
            pool.vol_media_world_bounds()
        } else {
            None
        };
        let vol_splats_animated =
            vol_splats_active && (pool.use_live || (style_u.counts_debug[3] & 1) != 0);
        let (vol_shadow_slots, vol_shadow_max_res, vol_shadow_sig) = if settings.volume.enabled
            && settings.volume.volumetric_shadows
            && (self.vol_pool.volume_count > 0 || vol_splat_bounds.is_some())
        {
            prepare_vol_shadow_slots(
                &self.scene_volumes.volumes,
                vol_splat_bounds,
                vol_splats_animated,
                &prepared.gpu_lights,
                prepared.uniform.gi_flags[2],
                settings,
                self.vol_pool.last_signature()
                    ^ (pool.splat_upload_count().wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ (pool.instance_write_count().wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    ^ (pool.material_write_count().wrapping_mul(0x94D0_49BB_1331_11EB)),
                elapsed_time,
            )
        } else {
            (Vec::new(), 0, 0)
        };
        let vol_shadow_slot_rects: Vec<[u32; 4]> = vol_shadow_slots
            .iter()
            .map(|sl| {
                let px = (sl.atlas_rect[0] * VOL_SHADOW_ATLAS_W as f32).round() as u32;
                let py = (sl.atlas_rect[1] * VOL_SHADOW_ATLAS_H as f32).round() as u32;
                let pw = (sl.atlas_rect[2] * VOL_SHADOW_ATLAS_W as f32).round().max(1.0) as u32;
                let ph = (sl.atlas_rect[3] * VOL_SHADOW_ATLAS_H as f32).round().max(1.0) as u32;
                [px, py, pw, ph]
            })
            .collect();
        // If user views VolumeShadows and Volumetric Gaussian shadows are active, run volume_raymarch debug resolve!
        let volumes_active = volumes_active
            || (settings.debug_view == DebugView::VolumeShadows && !vol_shadow_slots.is_empty());

        // Phase 5: Real-Time GPU 3D Fluid/Smoke Simulation & MLS-MPM Particle Volume Injection
        let mut sim_slots = [FluidSimSlotGpu::default(); MAX_SIM_SLOTS];
        let mut sim_fluid_active = false;
        let mut sim_mpm_active = false;
        let sim_in_ping = self.vol_sim_ping;
        let mut sim_after_fluid_ping = sim_in_ping;
        let mut sim_final_ping = sim_in_ping;
        let mut sim_needs_clear = false;

        if settings.volume.enabled && self.vol_pool.volume_count > 0 {
            let mut sim_forces: Vec<FluidForceGpu> = self
                .scene_volumes
                .forces
                .iter()
                .copied()
                .map(FluidForceGpu::from)
                .collect();
            sim_forces.extend(self.pending_fluid_impulses.drain(..));
            let force_count = sim_forces.len().min(crate::volume_sim::MAX_SIM_FORCES) as u32;

            for v in &self.scene_volumes.volumes {
                if v.source_kind != VOL_SOURCE_DYNAMIC_SIM {
                    continue;
                }
                let slot = (v.shape_or_sim_slot as usize).min(MAX_SIM_SLOTS - 1);
                let det = v.model.determinant();
                let inv = if det.abs() > 1e-8 {
                    v.model.inverse()
                } else {
                    glam::Mat4::IDENTITY
                };
                let mode = if v.is_mpm_inject {
                    sim_mpm_active = true;
                    SIM_SLOT_MPM_INJECT
                } else {
                    sim_fluid_active = true;
                    SIM_SLOT_FLUID
                };
                let meta_z = if v.is_mpm_inject {
                    pool.splat_count
                } else {
                    force_count
                };
                sim_slots[slot] = FluidSimSlotGpu {
                    local_to_world: v.model.to_cols_array_2d(),
                    world_to_local: inv.to_cols_array_2d(),
                    params_a: [
                        dt.clamp(1.0 / 120.0, 1.0 / 24.0),
                        v.sim_buoyancy,
                        v.sim_vorticity,
                        v.sim_dissipation,
                    ],
                    params_b: [
                        v.sim_fuel_rate,
                        v.sim_emitter_radius,
                        v.mpm_splat_radius,
                        v.mpm_inject_density,
                    ],
                    meta: [slot as u32, mode, meta_z, self.vol_sim_step],
                };
            }

            if sim_fluid_active || sim_mpm_active {
                self.res.vol_sim.upload_state(queue, &sim_slots, &sim_forces);
                sim_needs_clear = self.vol_sim_needs_clear;
                self.vol_sim_needs_clear = false;
                self.vol_sim_step = self.vol_sim_step.wrapping_add(1);
                if sim_fluid_active {
                    sim_after_fluid_ping = !sim_in_ping;
                }
                sim_final_ping = if sim_mpm_active && pool.splat_count > 0 {
                    !sim_after_fluid_ping
                } else {
                    sim_after_fluid_ping
                };
                self.vol_sim_ping = sim_final_ping;
            }
        } else {
            self.pending_fluid_impulses.clear();
        }
        let _ = SIM_SLOT_INACTIVE;

        let vol_shadow_slot_count = vol_shadow_slots.len() as u32;
        let vol_shadows_dirty = vol_shadow_slot_count > 0
            && (vol_changed
                || self.vol_shadows_never_rendered
                || self.last_vol_shadow_signature != vol_shadow_sig);
        if vol_shadows_dirty || (vol_shadow_slot_count == 0 && self.vol_pool.vol_shadow_slot_count > 0) {
            self.vol_pool.upload_shadow_slots(queue, &vol_shadow_slots);
            if vol_shadows_dirty {
                self.last_vol_shadow_signature = vol_shadow_sig;
                self.vol_shadows_never_rendered = false;
            }
        }
        if vol_shadows_dirty && vol_splats_active {
            for si in 0..(vol_shadow_slot_count as usize).min(MAX_VOL_SHADOW_SLOTS) {
                let ssu = VolSplatShadowUniform {
                    meta: [
                        si as u32,
                        pool.splat_count,
                        style_u.counts_debug[3],
                        0,
                    ],
                    params: [
                        settings.volume.vol_splat_density_scale.clamp(0.05, 16.0),
                        elapsed_time,
                        settings.splat_scale.clamp(0.2, 4.0),
                        0.0,
                    ],
                };
                queue.write_buffer(
                    &self.res.vol_splat_shadow_buf,
                    (si as u64) * SHADOW_UNIFORM_STRIDE,
                    bytemuck::bytes_of(&ssu),
                );
            }
        }
        self.last_vol_shadow_pass_ran = vol_shadows_dirty;

        let mut vol_u = if volumes_active || vol_splats_active {
            VolumePassUniform::from_settings(
                &settings.volume,
                &settings.volumetric_fog,
                settings.debug_view,
                self.vol_pool.volume_count,
                self.vol_pool.vol_shadow_slot_count,
                vw,
                vh,
                elapsed_time,
            )
        } else {
            VolumePassUniform::default()
        };
        if vol_splats_active && vol_shadow_slot_count > 0 {
            vol_u.counts[2] |= VOL_PASS_FLAG_VOL_SPLAT_SHADOWS;
        }
        queue.write_buffer(&self.res.vol_pass_buf, 0, bytemuck::bytes_of(&vol_u));

        if fog_active {
            let fov_tan_x = 0.5 * cam_u.viewport_focal[0] / cam_u.viewport_focal[2].max(1e-4);
            let fov_tan_y = 0.5 * cam_u.viewport_focal[1] / cam_u.viewport_focal[3].max(1e-4);
            let fog_u = VolFogUniform::from_settings(
                &settings.volumetric_fog,
                camera.near,
                cam_u.params[0] > 0.5,
                self.vol_pool.vol_shadow_slot_count > 0,
                settings.lighting.shadows_enabled,
                elapsed_time,
                [fov_tan_x, fov_tan_y],
            );
            queue.write_buffer(&self.res.volfog_buf, 0, bytemuck::bytes_of(&fog_u));
        }

        if settings.pipeline_mode == StylizationPipelineMode::PainterlyImpasto {
            let hist_valid = if settings.painterly.history_enabled {
                let needs_new = self
                    .painterly_history
                    .as_ref()
                    .is_none_or(|p| p.width != vw || p.height != vh);
                if needs_new {
                    self.painterly_history = Some(PainterlyHistoryPair::create(device, vw, vh));
                }
                self.painterly_history.as_ref().is_some_and(|p| p.valid)
            } else {
                self.painterly_history = None;
                false
            };
            let paint_u =
                PainterlyUniform::from_settings_with_history(&settings.painterly, hist_valid);
            queue.write_buffer(&self.res.painterly_buf, 0, bytemuck::bytes_of(&paint_u));
        } else if !settings.painterly.history_enabled {
            self.painterly_history = None;
        }
        let glyph_ascii_atlas_slot = settings.glyph_ascii.custom_atlas_slot.trim().to_string();
        if settings.pipeline_mode == StylizationPipelineMode::GlyphAscii {
            let has_custom_atlas = !glyph_ascii_atlas_slot.is_empty()
                && self.dynamic_textures.contains(&glyph_ascii_atlas_slot);
            let glyph_u = GlyphAsciiUniform::from_settings(
                &settings.glyph_ascii,
                vw,
                vh,
                has_custom_atlas,
            );
            queue.write_buffer(&self.res.glyph_ascii_buf, 0, bytemuck::bytes_of(&glyph_u));
        }

        let out_w = vw * upscale.max(1);
        let out_h = vh * upscale.max(1);
        let comp_u = FinalCompositeUniform::from_settings(
            settings,
            vw,
            vh,
            out_w,
            out_h,
            self.res.output_format,
            bloom_active,
            frame_idx,
        );
        queue.write_buffer(&self.res.composite_buf, 0, bytemuck::bytes_of(&comp_u));
        let export_comp_u = FinalCompositeUniform::from_settings(
            settings,
            vw,
            vh,
            out_w,
            out_h,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            bloom_active,
            frame_idx,
        );
        queue.write_buffer(
            &self.res.export_composite_buf,
            0,
            bytemuck::bytes_of(&export_comp_u),
        );

        self.frame_counter = self.frame_counter.wrapping_add(1);

        let cpu_draw_count = match settings.sort_mode {
            SortMode::GpuRadix => {
                self.last_visible_estimate = pool.splat_count;
                None
            }
            SortMode::CpuCounting => {
                let (op_vis, vol_vis) = cpu_counting_sort_back_to_front(
                    cpu_splats_for_cpu_sort,
                    &pool.instances_cpu,
                    &pool.materials_cpu,
                    &pool.splat_instance_ids_cpu,
                    camera,
                    render_w,
                    render_h,
                    &mut self.cpu_sorted_indices,
                );
                let visible = op_vis + vol_vis;
                if visible > 0 {
                    if visible > self.cpu_sort_staging_cap {
                        let new_cap = visible.next_power_of_two().max(RADIX_BLOCK_SIZE);
                        self.cpu_sort_staging_buf =
                            device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("cpu_sort_staging"),
                                size: (new_cap as u64) * 4,
                                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            });
                        self.cpu_sort_staging_cap = new_cap;
                        self.cpu_sort_staging_gen = self.cpu_sort_staging_gen.wrapping_add(1);
                    }
                    let slice = &self.cpu_sorted_indices[..visible as usize];
                    queue.write_buffer(
                        &self.cpu_sort_staging_buf,
                        0,
                        bytemuck::cast_slice(slice),
                    );
                }
                self.last_visible_estimate = visible;
                Some((op_vis, vol_vis))
            }
        };

        if vol_splats_active {
            let vol_splat_u = VolSplatUniform::build(
                &settings.volume,
                vol_splat_blend,
                settings.debug_view,
                cpu_draw_count,
                render_w,
                render_h,
                volumes_active,
                frame_idx,
            );
            queue.write_buffer(&self.res.vol_splat_buf, 0, bytemuck::bytes_of(&vol_splat_u));
        }

        FramePrep {
            cpu_draw_count,
            dir_jobs: prepared.dir_jobs,
            local_jobs: prepared.local_jobs,
            shadow_dirty,
            shadow_static_dirty,
            shadow_static_ranges,
            shadow_dynamic_ranges,
            run_surfel_gi,
            surfel_update_mask,
            run_world_rc,
            surfel_ping,
            wrc_ping,
            wrc_far_ping,
            far_rc_z_count,
            splat_count: pool.splat_count,
            cluster_count: pool.cluster_count,
            lut_dirty,
            bloom_active,
            bloom_kernel_dirty,
            bloom_roi,
            volumes_active,
            fog_active,
            vol_shadows_dirty,
            vol_shadow_slot_count,
            vol_shadow_max_res,
            sim_fluid_active,
            sim_mpm_active,
            sim_needs_clear,
            sim_in_ping,
            sim_after_fluid_ping,
            sim_final_ping,
            vol_splats_active,
            vol_splat_blend,
            vol_shadow_slot_rects,
            compare_mode: effective_compare,
            pipeline_mode: settings.pipeline_mode,
            normal_filter_mode: settings.normal_filter_mode,
            opaque_earlyz_active,
            cluster_cull_active,
            glyph_ascii_atlas_slot,
            dir_cookie_slot: self.resolved_dir_cookie_slot.clone().unwrap_or_else(|| {
                let raw = self.scene_lighting.dir_cookie_uri.trim();
                if let Some(slot) = raw.strip_prefix("dyn://") {
                    slot.trim().to_string()
                } else if !raw.is_empty() && !raw.contains('/') && !raw.contains('\\') && !raw.contains('.') {
                    raw.to_string()
                } else {
                    String::new()
                }
            }),
            sh_eval_active,
            render_w,
            render_h,
            upscaler_mode,
            rcas_active,
            dof_mode,
            dof_stage,
            output_w: out_w,
            output_h: out_h,
        }
    }

    /// Register Passes 1..3 (Projection -> Depth Sort -> 7-RT Virtual G-Buffer Rasterization).
    #[allow(clippy::too_many_arguments)]
    fn build_geometry_passes<'a>(
        res: &'a StaticPipelines,
        cpu_sort_staging_buf: &'a wgpu::Buffer,
        cpu_sort_staging_gen: u64,
        graph: &mut RenderGraphBuilder<'a>,
        pool: &'a GpuSplatPool,
        virtual_w: u32,
        virtual_h: u32,
        cpu_draw_count: Option<(u32, u32)>,
        sh_eval_active: bool,
        normal_filter_mode: NormalFilterMode,
        opaque_earlyz_active: bool,
        cluster_cull_active: bool,
        custom_ctx: Option<(&'a CustomRenderGraphRuntime, &'a DynamicTexturePool)>,
    ) -> (SceneGBuffer, ImportedSplatPoolBuffers) {
        let pool_gen = pool.generation;
        let ids = &res.ids;

        let imported = ImportedSplatPoolBuffers {
            active_splats: graph.import_buffer(
                "pool_active_splats",
                pool.active_splats_buf(),
                ids.pool_active_splats,
                pool_gen,
            ),
            projected: graph.import_buffer(
                "pool_projected",
                &pool.projected_buf,
                ids.pool_projected,
                pool_gen,
            ),
            sort_keys: graph.import_buffer(
                "pool_sort_keys",
                &pool.sort_keys_buf,
                ids.pool_sort_keys,
                pool_gen,
            ),
            sort_vals: graph.import_buffer(
                "pool_sort_vals",
                &pool.sort_vals_buf,
                ids.pool_sort_vals,
                pool_gen,
            ),
            opaque_vals: graph.import_buffer(
                "pool_opaque_vals",
                res.radix_sorter.opaque_vals_buf(),
                ids.pool_opaque_vals,
                res.radix_sorter.opaque_vals_generation(),
            ),
            draw_indirect: graph.import_buffer(
                "pool_draw_indirect",
                &pool.draw_indirect_buf,
                ids.pool_draw_indirect,
                pool_gen,
            ),
            instances: graph.import_buffer(
                "pool_instances",
                &pool.instances_buf,
                ids.pool_instances,
                pool_gen,
            ),
            prev_instances: graph.import_buffer(
                "pool_prev_instances",
                &pool.prev_instances_buf,
                ids.pool_prev_instances,
                pool_gen,
            ),
            splat_instance_ids: graph.import_buffer(
                "pool_splat_instance_ids",
                &pool.splat_instance_ids_buf,
                ids.pool_splat_instance_ids,
                pool_gen,
            ),
            materials: graph.import_buffer(
                "pool_materials",
                &pool.materials_buf,
                ids.pool_materials,
                pool_gen,
            ),
            sh_coeffs: graph.import_buffer(
                "pool_sh_coeffs",
                &pool.sh_coeffs_buf,
                ids.pool_sh_coeffs,
                pool_gen,
            ),
            sh_meta: graph.import_buffer(
                "pool_sh_meta",
                &pool.sh_instance_meta_buf,
                ids.pool_sh_meta,
                pool_gen,
            ),
        };
        graph.blackboard_mut().insert(imported);

        let gbuf = SceneGBuffer {
            albedo: graph.create_texture(RgTextureDesc::d2(
                "gbuf_albedo",
                virtual_w,
                virtual_h,
                VirtualTargets::GBUF_ALBEDO_FORMAT,
            )),
            normal: graph.create_texture(RgTextureDesc::d2(
                "gbuf_normal",
                virtual_w,
                virtual_h,
                VirtualTargets::GBUF_NORMAL_FORMAT,
            )),
            depth: graph.create_texture(RgTextureDesc::d2(
                "gbuf_depth",
                virtual_w,
                virtual_h,
                VirtualTargets::GBUF_DEPTH_FORMAT,
            )),
            pbr: graph.create_texture(RgTextureDesc::d2(
                "gbuf_pbr",
                virtual_w,
                virtual_h,
                VirtualTargets::GBUF_PBR_FORMAT,
            )),
            mat_kind: graph.create_texture(RgTextureDesc::d2(
                "gbuf_mat_kind",
                virtual_w,
                virtual_h,
                VirtualTargets::GBUF_MAT_KIND_FORMAT,
            )),
            instance_id: graph.create_texture(RgTextureDesc::d2(
                "gbuf_instance",
                virtual_w,
                virtual_h,
                VirtualTargets::GBUF_INSTANCE_FORMAT,
            )),
            velocity: graph.create_texture(RgTextureDesc::d2(
                "gbuf_velocity",
                virtual_w,
                virtual_h,
                VirtualTargets::GBUF_VELOCITY_FORMAT,
            )),
        };
        graph.blackboard_mut().insert(gbuf);

        // Extract G-Buffer planes needed for post-frame 1x1 GPU picking, export_png, & multi-view diagnostics
        graph.extract_texture(gbuf.albedo, ExtractionSlot::GBufAlbedo);
        graph.extract_texture(gbuf.normal, ExtractionSlot::GBufNormal);
        graph.extract_texture(gbuf.depth, ExtractionSlot::GBufDepth);
        graph.extract_texture(gbuf.pbr, ExtractionSlot::GBufPbr);
        graph.extract_texture(gbuf.mat_kind, ExtractionSlot::GBufMatKind);
        graph.extract_texture(gbuf.instance_id, ExtractionSlot::GBufInstance);

        let splat_count = pool.splat_count;
        let padded_count = pool.sort_slot_count();
        let cluster_count = pool.cluster_count;
        let splat_hw_depth = if opaque_earlyz_active && splat_count > 0 {
            Some(graph.create_texture(RgTextureDesc::d2(
                "splat_hw_depth",
                virtual_w,
                virtual_h,
                wgpu::TextureFormat::Depth32Float,
            )))
        } else {
            None
        };

        if let Some((cg, dyn_tex)) = custom_ctx {
            if cg.has_enabled_hook(CustomRenderHook::PreSplatCompute) {
                let mut slots = HookTexSlots {
                    active_splats: Some(imported.active_splats),
                    splat_count,
                    ..Default::default()
                };
                cg.inject_hook_passes(
                    graph,
                    CustomRenderHook::PreSplatCompute,
                    &mut slots,
                    &res.cam_buf,
                    res.ids.cam_buf,
                    dyn_tex,
                    virtual_w,
                    virtual_h,
                    virtual_w,
                    virtual_h,
                );
            }
        }

        // Pass 1: Compute Projection & Material Packing (or Two-Phase Cluster Frustum + Conservative Hi-Z + Depth Pre-Pass)
        if splat_count > 0 {
            graph.add_pass(
                "project_splats_pass",
                RgPassFlags::NONE,
                |pb| {
                    pb.read_buf(imported.active_splats)
                        .read_buf(imported.instances)
                        .read_buf(imported.splat_instance_ids)
                        .read_buf(imported.materials)
                        .write_buf(imported.projected)
                        .write_buf(imported.sort_keys)
                        .write_buf(imported.sort_vals)
                        .read_write_buf(imported.draw_indirect);
                    if cluster_cull_active {
                        pb.read_write_buf(imported.opaque_vals);
                        if let Some(hw_d) = splat_hw_depth {
                            pb.depth_target(hw_d).sample_tex(hw_d);
                        }
                    }
                },
                move |ctx| {
                    if cluster_cull_active {
                        let vis_cl_key = PhysicalBindingKey::buffer(
                            res.ids.cluster_vis_clusters,
                            res.cluster_culler.vis_clusters_gen,
                        );
                        let proj_keys = [
                            PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                            ctx.resources.buf_binding_key(imported.active_splats),
                            ctx.resources.buf_binding_key(imported.projected),
                            ctx.resources.buf_binding_key(imported.sort_keys),
                            ctx.resources.buf_binding_key(imported.sort_vals),
                            ctx.resources.buf_binding_key(imported.draw_indirect),
                            ctx.resources.buf_binding_key(imported.instances),
                            vis_cl_key,
                            ctx.resources.buf_binding_key(imported.materials),
                        ];
                        let proj_bg = ctx.bind_cache.get_or_create(
                            res.project_layout_key,
                            &proj_keys,
                            || {
                                make_project_bg(
                                    ctx.device,
                                    &res.project_bgl,
                                    &res.cam_buf,
                                    &res.style_buf,
                                    ctx.resources.buffer(imported.active_splats),
                                    ctx.resources.buffer(imported.projected),
                                    ctx.resources.buffer(imported.sort_keys),
                                    ctx.resources.buffer(imported.sort_vals),
                                    ctx.resources.buffer(imported.draw_indirect),
                                    ctx.resources.buffer(imported.instances),
                                    res.cluster_culler.vis_clusters_buf(),
                                    ctx.resources.buffer(imported.materials),
                                )
                            },
                        );

                        let depth_prepass_keys = [
                            PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                            ctx.resources.buf_binding_key(imported.projected),
                            ctx.resources.buf_binding_key(imported.opaque_vals),
                            PhysicalBindingKey::texture(res.ids.footprint_tex, 0),
                            PhysicalBindingKey::sampler(res.ids.atlas_sampler),
                        ];
                        let depth_prepass_bg = ctx.bind_cache.get_or_create(
                            res.splat_depth_prepass_layout_key,
                            &depth_prepass_keys,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("splat_depth_prepass_bg"),
                                    layout: &res.splat_depth_prepass_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry {
                                            binding: 0,
                                            resource: res.cam_buf.as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 1,
                                            resource: res.style_buf.as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 2,
                                            resource: ctx
                                                .resources
                                                .buffer(imported.projected)
                                                .as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 3,
                                            resource: ctx
                                                .resources
                                                .buffer(imported.opaque_vals)
                                                .as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 4,
                                            resource: wgpu::BindingResource::TextureView(
                                                &res.footprint_view,
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 5,
                                            resource: wgpu::BindingResource::Sampler(
                                                &res.atlas_sampler,
                                            ),
                                        },
                                    ],
                                })
                            },
                        );

                        // 1. Phase 1 Cluster Frustum + vis_prev Cull
                        res.cluster_culler.encode_phase1(
                            ctx.encoder,
                            cluster_count,
                            Some(&res.gpu_profiler),
                        );

                        // 2. Phase 1 Cluster-Indirect Projection
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("project_splats_p1_pass"),
                                    timestamp_writes: res
                                        .gpu_profiler
                                        .compute_writes("project_splats"),
                                });
                            cpass.set_pipeline(&res.project_clustered_pipeline);
                            cpass.set_bind_group(0, proj_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups_indirect(
                                res.cluster_culler.cull_meta_buf(),
                                0,
                            );
                        }

                        // 3. Phase 1 Opaque Stream Compaction -> opaque_vals[0..p1_op)
                        res.radix_sorter.encode_compact_opaque_clustered(
                            ctx.encoder,
                            0,
                            Some(&res.gpu_profiler),
                        );

                        // 4. Phase 1 Opaque Depth Pre-Pass (Clear 1.0)
                        if let Some(hw_d) = splat_hw_depth {
                            {
                                let mut rpass = ctx.encoder.begin_render_pass(
                                    &wgpu::RenderPassDescriptor {
                                        label: Some("splat_depth_prepass_p1"),
                                        color_attachments: &[],
                                        depth_stencil_attachment: Some(
                                            wgpu::RenderPassDepthStencilAttachment {
                                                view: ctx.resources.texture_view(hw_d),
                                                depth_ops: Some(wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(1.0),
                                                    store: wgpu::StoreOp::Store,
                                                }),
                                                stencil_ops: None,
                                            },
                                        ),
                                        timestamp_writes: res
                                            .gpu_profiler
                                            .render_writes("splat_depth_prepass"),
                                        occlusion_query_set: None,
                                    },
                                );
                                rpass.set_pipeline(&res.splat_depth_prepass_pipeline);
                                rpass.set_bind_group(0, depth_prepass_bg.as_ref(), &[]);
                                rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 32);
                            }

                            // 5. Build Current-Frame Conservative Max-Depth Hi-Z Pyramid
                            res.occlusion_hiz.encode_build(
                                ctx.device,
                                ctx.encoder,
                                ctx.resources.texture_view(hw_d),
                                Some(&res.gpu_profiler),
                            );
                        }

                        // 6. Bridge P1->P2 offsets & Phase 2 Conservative Hi-Z Cull (0 wgs when nothing disoccluded!)
                        res.cluster_culler.encode_bridge_p1_to_p2(ctx.encoder);
                        res.cluster_culler.encode_phase2(
                            ctx.encoder,
                            cluster_count,
                            Some(&res.gpu_profiler),
                        );

                        // 7. Phase 2 Cluster-Indirect Projection (newly disoccluded clusters only!)
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("project_splats_p2_pass"),
                                    timestamp_writes: res
                                        .gpu_profiler
                                        .compute_writes("project_splats_p2"),
                                });
                            cpass.set_pipeline(&res.project_clustered_pipeline);
                            cpass.set_bind_group(0, proj_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups_indirect(
                                res.cluster_culler.cull_meta_buf(),
                                16,
                            );
                        }

                        // 8. Phase 2 Opaque Stream Compaction -> appends to opaque_vals[p1_op..total_op)
                        res.radix_sorter.encode_compact_opaque_clustered(
                            ctx.encoder,
                            1,
                            Some(&res.gpu_profiler),
                        );

                        // 9. Phase 2 Opaque Depth Pre-Pass Overlay (LoadOp::Load, 0 tris on static frames!)
                        if let Some(hw_d) = splat_hw_depth {
                            let mut rpass = ctx.encoder.begin_render_pass(
                                &wgpu::RenderPassDescriptor {
                                    label: Some("splat_depth_prepass_p2"),
                                    color_attachments: &[],
                                    depth_stencil_attachment: Some(
                                        wgpu::RenderPassDepthStencilAttachment {
                                            view: ctx.resources.texture_view(hw_d),
                                            depth_ops: Some(wgpu::Operations {
                                                load: wgpu::LoadOp::Load,
                                                store: wgpu::StoreOp::Store,
                                            }),
                                            stencil_ops: None,
                                        },
                                    ),
                                    timestamp_writes: res
                                        .gpu_profiler
                                        .render_writes("splat_depth_prepass_p2"),
                                    occlusion_query_set: None,
                                },
                            );
                            rpass.set_pipeline(&res.splat_depth_prepass_pipeline);
                            rpass.set_bind_group(0, depth_prepass_bg.as_ref(), &[]);
                            rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 48);
                        }
                        return;
                    }

                    let keys = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                        ctx.resources.buf_binding_key(imported.active_splats),
                        ctx.resources.buf_binding_key(imported.projected),
                        ctx.resources.buf_binding_key(imported.sort_keys),
                        ctx.resources.buf_binding_key(imported.sort_vals),
                        ctx.resources.buf_binding_key(imported.draw_indirect),
                        ctx.resources.buf_binding_key(imported.instances),
                        ctx.resources.buf_binding_key(imported.splat_instance_ids),
                        ctx.resources.buf_binding_key(imported.materials),
                    ];
                    let bg = ctx.bind_cache.get_or_create(res.project_layout_key, &keys, || {
                        make_project_bg(
                            ctx.device,
                            &res.project_bgl,
                            &res.cam_buf,
                            &res.style_buf,
                            ctx.resources.buffer(imported.active_splats),
                            ctx.resources.buffer(imported.projected),
                            ctx.resources.buffer(imported.sort_keys),
                            ctx.resources.buffer(imported.sort_vals),
                            ctx.resources.buffer(imported.draw_indirect),
                            ctx.resources.buffer(imported.instances),
                            ctx.resources.buffer(imported.splat_instance_ids),
                            ctx.resources.buffer(imported.materials),
                        )
                    });
                    let mut cpass =
                        ctx.encoder
                            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("project_splats_pass"),
                                timestamp_writes: res.gpu_profiler.compute_writes("project_splats"),
                            });
                    cpass.set_pipeline(&res.project_pipeline);
                    cpass.set_bind_group(0, bg.as_ref(), &[]);
                    let groups = padded_count.div_ceil(RADIX_BLOCK_SIZE);
                    cpass.dispatch_workgroups(groups, 1, 1);
                },
            );

            // Pass 1A: Conditional Sideband SH1-3 Evaluation (skipped completely when SH0)
            if sh_eval_active && pool.sh_splat_count > 0 {
                graph.add_pass(
                    "sh_eval_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.read_buf(imported.active_splats)
                            .read_buf(imported.instances)
                            .read_buf(imported.splat_instance_ids)
                            .read_buf(imported.sh_meta)
                            .read_buf(imported.sh_coeffs)
                            .read_write_buf(imported.projected);
                    },
                    move |ctx| {
                        let keys = [
                            PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.sh_eval_buf, 0),
                            ctx.resources.buf_binding_key(imported.active_splats),
                            ctx.resources.buf_binding_key(imported.instances),
                            ctx.resources.buf_binding_key(imported.splat_instance_ids),
                            ctx.resources.buf_binding_key(imported.sh_meta),
                            ctx.resources.buf_binding_key(imported.sh_coeffs),
                            ctx.resources.buf_binding_key(imported.projected),
                        ];
                        let bg = ctx.bind_cache.get_or_create(res.sh_eval_layout_key, &keys, || {
                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("sh_eval_bg"),
                                layout: &res.sh_eval_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: res.sh_eval_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: ctx.resources.buffer(imported.active_splats).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(imported.instances).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: ctx.resources.buffer(imported.splat_instance_ids).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 5, resource: ctx.resources.buffer(imported.sh_meta).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 6, resource: ctx.resources.buffer(imported.sh_coeffs).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 7, resource: ctx.resources.buffer(imported.projected).as_entire_binding() },
                                ],
                            })
                        });
                        let mut cpass =
                            ctx.encoder
                                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("sh_eval_pass"),
                                    timestamp_writes: None,
                                });
                        cpass.set_pipeline(&res.sh_eval_pipeline);
                        cpass.set_bind_group(0, bg.as_ref(), &[]);
                        cpass.dispatch_workgroups(splat_count.div_ceil(256), 1, 1);
                    },
                );
            }

            // Pass 1B: 1-thread dual-draw indirect fixup (`vol.first_instance = opaque.instance_count`)
            // Only scheduled when the pool actually contains VolumetricMedia splats (zero cost otherwise!).
            if pool.has_vol_media() && cpu_draw_count.is_none() {
                graph.add_pass(
                    "vol_splat_fixup_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.read_write_buf(imported.draw_indirect);
                    },
                    move |ctx| {
                        let keys = [ctx.resources.buf_binding_key(imported.draw_indirect)];
                        let bg = ctx.bind_cache.get_or_create(
                            res.vol_splat_fixup_layout_key,
                            &keys,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("vol_splat_fixup_bg"),
                                    layout: &res.vol_splat_fixup_bgl,
                                    entries: &[wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: ctx
                                            .resources
                                            .buffer(imported.draw_indirect)
                                            .as_entire_binding(),
                                    }],
                                })
                            },
                        );
                        let mut cpass =
                            ctx.encoder
                                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("vol_splat_fixup_pass"),
                                    timestamp_writes: None,
                                });
                        cpass.set_pipeline(&res.vol_splat_fixup_pipeline);
                        cpass.set_bind_group(0, bg.as_ref(), &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    },
                );
            }

            // Pass 2: Back-to-Front Depth Sort (single 32-bit pass partitions Opaque [0..op) and VolumetricMedia [op..op+vol))
            match cpu_draw_count {
                None => {
                    graph.add_pass(
                        "radix_sort_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.read_buf(imported.draw_indirect)
                                .read_write_buf(imported.sort_keys)
                                .read_write_buf(imported.sort_vals);
                            if opaque_earlyz_active {
                                pb.read_write_buf(imported.opaque_vals);
                            }
                        },
                        move |ctx| {
                            if cluster_cull_active {
                                res.radix_sorter
                                    .encode_sort_clustered(ctx.encoder, Some(&res.gpu_profiler));
                            } else {
                                res.radix_sorter.encode_sort(
                                    ctx.encoder,
                                    padded_count,
                                    true,
                                    opaque_earlyz_active,
                                    Some(&res.gpu_profiler),
                                );
                            }
                        },
                    );
                }
                Some((op_vis, vol_vis)) if op_vis + vol_vis > 0 => {
                    let visible = op_vis + vol_vis;
                    let staging = graph.import_buffer(
                        "cpu_sort_staging",
                        cpu_sort_staging_buf,
                        ids.cpu_sort_staging,
                        cpu_sort_staging_gen,
                    );
                    graph.add_pass(
                        "cpu_sort_upload_copy",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.copy_src_buf(staging).copy_dst_buf(imported.sort_vals);
                        },
                        move |ctx| {
                            let byte_len = (visible as u64) * 4;
                            ctx.encoder.copy_buffer_to_buffer(
                                ctx.resources.buffer(staging),
                                0,
                                ctx.resources.buffer(imported.sort_vals),
                                0,
                                byte_len,
                            );
                        },
                    );
                }
                Some(_) => {}
            }
        }

        // Pass 3: 7-RT Hybrid G-Buffer Rasterization (EXACT 32B/sample)
        // + Normal Filtering Sub-pass: Screen-Space 5x5 Joint-Bilateral (default O(W*H))
        //   or legacy Object-Space EWA Accumulation/Resolve (O(N)).
        #[derive(Copy, Clone)]
        enum NormalFilterScratch {
            None,
            ScreenBilateral {
                raw_n: RgTextureId,
            },
            ObjectEwa {
                raw_n: RgTextureId,
                raw_d: RgTextureId,
                acc_n: RgTextureId,
                acc_d: RgTextureId,
            },
        }
        let normal_scratch = if splat_count > 0 {
            match normal_filter_mode {
                NormalFilterMode::ScreenBilateral => NormalFilterScratch::ScreenBilateral {
                    raw_n: graph.create_texture(RgTextureDesc::d2(
                        "gbuf_raw_normal",
                        virtual_w,
                        virtual_h,
                        VirtualTargets::GBUF_NORMAL_FORMAT,
                    )),
                },
                NormalFilterMode::ObjectEwa => NormalFilterScratch::ObjectEwa {
                    raw_n: graph.create_texture(RgTextureDesc::d2(
                        "gbuf_raw_normal",
                        virtual_w,
                        virtual_h,
                        VirtualTargets::GBUF_NORMAL_FORMAT,
                    )),
                    raw_d: graph.create_texture(RgTextureDesc::d2(
                        "gbuf_raw_depth",
                        virtual_w,
                        virtual_h,
                        VirtualTargets::GBUF_DEPTH_FORMAT,
                    )),
                    acc_n: graph.create_texture(RgTextureDesc::d2(
                        "gbuf_normal_accum",
                        virtual_w,
                        virtual_h,
                        wgpu::TextureFormat::Rgba16Float,
                    )),
                    acc_d: graph.create_texture(RgTextureDesc::d2(
                        "gbuf_depth_delta_accum",
                        virtual_w,
                        virtual_h,
                        wgpu::TextureFormat::Rg16Float,
                    )),
                },
            }
        } else {
            NormalFilterScratch::None
        };

        graph.add_pass(
            "splat_gbuffer_mrt_pass",
            RgPassFlags::NONE,
            |pb| {
                if splat_count > 0 {
                    pb.read_buf(imported.projected)
                        .read_buf(imported.sort_vals)
                        .read_buf(imported.active_splats)
                        .read_buf(imported.instances)
                        .read_buf(imported.prev_instances);
                    if opaque_earlyz_active {
                        pb.read_buf(imported.opaque_vals);
                    }
                    if cpu_draw_count.is_none() {
                        pb.indirect_buf(imported.draw_indirect);
                    }
                }
                if let Some(hw_d) = splat_hw_depth {
                    pb.depth_target(hw_d);
                }
                match normal_scratch {
                    NormalFilterScratch::None => {}
                    NormalFilterScratch::ScreenBilateral { raw_n } => {
                        pb.color_target(raw_n)
                            .sample_tex(raw_n)
                            .sample_tex(gbuf.depth)
                            .sample_tex(gbuf.instance_id);
                    }
                    NormalFilterScratch::ObjectEwa {
                        raw_n,
                        raw_d,
                        acc_n,
                        acc_d,
                    } => {
                        pb.color_target(raw_n)
                            .sample_tex(raw_n)
                            .color_target(raw_d)
                            .sample_tex(raw_d)
                            .color_target(acc_n)
                            .sample_tex(acc_n)
                            .color_target(acc_d)
                            .sample_tex(acc_d)
                            .sample_tex(gbuf.instance_id);
                    }
                }
                pb.color_target(gbuf.albedo)
                    .color_target(gbuf.normal)
                    .color_target(gbuf.depth)
                    .color_target(gbuf.pbr)
                    .color_target(gbuf.mat_kind)
                    .color_target(gbuf.instance_id)
                    .color_target(gbuf.velocity);
            },
            move |ctx| {
                let bg_sorted = if splat_count > 0 {
                    let keys = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                        ctx.resources.buf_binding_key(imported.projected),
                        ctx.resources.buf_binding_key(imported.sort_vals),
                        PhysicalBindingKey::texture(res.ids.footprint_tex, 0),
                        PhysicalBindingKey::sampler(res.ids.atlas_sampler),
                        PhysicalBindingKey::buffer(res.ids.temporal_buf, 0),
                        ctx.resources.buf_binding_key(imported.active_splats),
                        ctx.resources.buf_binding_key(imported.instances),
                        ctx.resources.buf_binding_key(imported.prev_instances),
                    ];
                    Some(ctx.bind_cache.get_or_create(res.raster_layout_key, &keys, || {
                        make_raster_bg(
                            ctx.device,
                            &res.raster_bgl,
                            &res.cam_buf,
                            &res.style_buf,
                            ctx.resources.buffer(imported.projected),
                            ctx.resources.buffer(imported.sort_vals),
                            &res.footprint_view,
                            &res.atlas_sampler,
                            &res.temporal_buf,
                            ctx.resources.buffer(imported.active_splats),
                            ctx.resources.buffer(imported.instances),
                            ctx.resources.buffer(imported.prev_instances),
                        )
                    }))
                } else {
                    None
                };

                let (mrt_normal_tex, mrt_depth_tex) = match normal_scratch {
                    NormalFilterScratch::None => (gbuf.normal, gbuf.depth),
                    NormalFilterScratch::ScreenBilateral { raw_n } => (raw_n, gbuf.depth),
                    NormalFilterScratch::ObjectEwa { raw_n, raw_d, .. } => (raw_n, raw_d),
                };

                if let (Some(hw_d), Some(bg_sorted)) = (splat_hw_depth, &bg_sorted) {
                    // ─── Phase 2 Hardware Early-Z Path (Depth Pre-Pass -> Equal Opaque MRT -> Translucent MRT) ───
                    let depth_prepass_keys = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                        ctx.resources.buf_binding_key(imported.projected),
                        ctx.resources.buf_binding_key(imported.opaque_vals),
                        PhysicalBindingKey::texture(res.ids.footprint_tex, 0),
                        PhysicalBindingKey::sampler(res.ids.atlas_sampler),
                    ];
                    let depth_prepass_bg = ctx.bind_cache.get_or_create(
                        res.splat_depth_prepass_layout_key,
                        &depth_prepass_keys,
                        || {
                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("splat_depth_prepass_bg"),
                                layout: &res.splat_depth_prepass_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: res.cam_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: res.style_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: ctx
                                            .resources
                                            .buffer(imported.projected)
                                            .as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: ctx
                                            .resources
                                            .buffer(imported.opaque_vals)
                                            .as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: wgpu::BindingResource::TextureView(
                                            &res.footprint_view,
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: wgpu::BindingResource::Sampler(
                                            &res.atlas_sampler,
                                        ),
                                    },
                                ],
                            })
                        },
                    );

                    let op_raster_keys = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                        ctx.resources.buf_binding_key(imported.projected),
                        ctx.resources.buf_binding_key(imported.opaque_vals),
                        PhysicalBindingKey::texture(res.ids.footprint_tex, 0),
                        PhysicalBindingKey::sampler(res.ids.atlas_sampler),
                        PhysicalBindingKey::buffer(res.ids.temporal_buf, 0),
                        ctx.resources.buf_binding_key(imported.active_splats),
                        ctx.resources.buf_binding_key(imported.instances),
                        ctx.resources.buf_binding_key(imported.prev_instances),
                    ];
                    let bg_opaque =
                        ctx.bind_cache
                            .get_or_create(res.raster_layout_key, &op_raster_keys, || {
                                make_raster_bg(
                                    ctx.device,
                                    &res.raster_bgl,
                                    &res.cam_buf,
                                    &res.style_buf,
                                    ctx.resources.buffer(imported.projected),
                                    ctx.resources.buffer(imported.opaque_vals),
                                    &res.footprint_view,
                                    &res.atlas_sampler,
                                    &res.temporal_buf,
                                    ctx.resources.buffer(imported.active_splats),
                                    ctx.resources.buffer(imported.instances),
                                    ctx.resources.buffer(imported.prev_instances),
                                )
                            });

                    // Pass 2A: Depth-Only Opaque Z-Pre-Pass (skipped here when already filled by Two-Phase Cluster Hi-Z!)
                    if !cluster_cull_active {
                        let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("splat_depth_prepass"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: ctx.resources.texture_view(hw_d),
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: res
                                .gpu_profiler
                                .render_writes("splat_depth_prepass"),
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&res.splat_depth_prepass_pipeline);
                        rpass.set_bind_group(0, depth_prepass_bg.as_ref(), &[]);
                        rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 32);
                    }

                    // Pass 2B: Opaque G-Buffer MRT Fill (CompareFunction::Equal, ZERO discard, blend: None!)
                    {
                        let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("splat_gbuffer_opaque_earlyz_pass"),
                            color_attachments: &[
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.albedo),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(mrt_normal_tex),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(mrt_depth_tex),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color {
                                            r: 1000.0,
                                            g: 0.0,
                                            b: 0.0,
                                            a: 0.0,
                                        }),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.pbr),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.mat_kind),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.instance_id),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.velocity),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                            ],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: ctx.resources.texture_view(hw_d),
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: res
                                .gpu_profiler
                                .render_writes("splat_gbuffer_opaque"),
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&res.raster_opaque_earlyz_pipeline);
                        rpass.set_bind_group(0, bg_opaque.as_ref(), &[]);
                        rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 32);
                    }

                    // Pass 2C: Sorted Translucent Splats (CompareFunction::LessEqual against opaque depth)
                    {
                        let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("splat_gbuffer_translucent_pass"),
                            color_attachments: &[
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.albedo),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(mrt_normal_tex),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(mrt_depth_tex),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.pbr),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.mat_kind),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.instance_id),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(gbuf.velocity),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                            ],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: ctx.resources.texture_view(hw_d),
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Discard,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: res
                                .gpu_profiler
                                .render_writes("splat_gbuffer_translucent"),
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&res.raster_translucent_depth_tested_pipeline);
                        rpass.set_bind_group(0, bg_sorted.as_ref(), &[]);
                        rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 0);
                    }
                } else {
                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("splat_gbuffer_mrt_pass"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(gbuf.albedo),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(mrt_normal_tex),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(mrt_depth_tex),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color {
                                        r: 1000.0,
                                        g: 0.0,
                                        b: 0.0,
                                        a: 0.0,
                                    }),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(gbuf.pbr),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(gbuf.mat_kind),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(gbuf.instance_id),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(gbuf.velocity),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: None,
                        timestamp_writes: res.gpu_profiler.render_writes("splat_gbuffer_mrt"),
                        occlusion_query_set: None,
                    });

                    if let Some(ref bg) = bg_sorted {
                        rpass.set_pipeline(&res.raster_pipeline);
                        rpass.set_bind_group(0, bg.as_ref(), &[]);
                        match cpu_draw_count {
                            Some((op_n, _)) => {
                                if op_n > 0 {
                                    rpass.draw(0..6, 0..op_n);
                                }
                            }
                            None => {
                                rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 0)
                            }
                        }
                    }
                }

                match normal_scratch {
                    NormalFilterScratch::None => {}
                    NormalFilterScratch::ScreenBilateral { raw_n } => {
                        let bilat_keys = [
                            ctx.resources.tex_binding_key(raw_n),
                            ctx.resources.tex_binding_key(gbuf.depth),
                            ctx.resources.tex_binding_key(gbuf.instance_id),
                        ];
                        let bilat_bg = ctx.bind_cache.get_or_create(
                            res.normal_bilateral_layout_key,
                            &bilat_keys,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("normal_bilateral_bg"),
                                    layout: &res.normal_bilateral_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry {
                                            binding: 0,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(raw_n),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 1,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(gbuf.depth),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 2,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(gbuf.instance_id),
                                            ),
                                        },
                                    ],
                                })
                            },
                        );
                        let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("normal_bilateral_pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(gbuf.normal),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: res.gpu_profiler.render_writes("normal_bilateral"),
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&res.normal_bilateral_pipeline);
                        rpass.set_bind_group(0, bilat_bg.as_ref(), &[]);
                        rpass.draw(0..3, 0..1);
                    }
                    NormalFilterScratch::ObjectEwa {
                        raw_n,
                        raw_d,
                        acc_n,
                        acc_d,
                    } => {
                        // Sub-pass 1b: Additive EWA Weighted Normal & Delta-Depth Accumulation
                        let accum_keys = [
                            PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                            ctx.resources.buf_binding_key(imported.projected),
                            ctx.resources.buf_binding_key(imported.sort_vals),
                            ctx.resources.tex_binding_key(raw_n),
                            ctx.resources.tex_binding_key(raw_d),
                            ctx.resources.tex_binding_key(gbuf.instance_id),
                        ];
                        let accum_bg = ctx.bind_cache.get_or_create(
                            res.normal_ewa_accum_layout_key,
                            &accum_keys,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("normal_ewa_accum_bg"),
                                    layout: &res.normal_ewa_accum_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry {
                                            binding: 0,
                                            resource: res.cam_buf.as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 1,
                                            resource: ctx
                                                .resources
                                                .buffer(imported.projected)
                                                .as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 2,
                                            resource: ctx
                                                .resources
                                                .buffer(imported.sort_vals)
                                                .as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 3,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(raw_n),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 4,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(raw_d),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 5,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(gbuf.instance_id),
                                            ),
                                        },
                                    ],
                                })
                            },
                        );
                        {
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("splat_normal_ewa_accum_pass"),
                                color_attachments: &[
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(acc_n),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(acc_d),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                ],
                                depth_stencil_attachment: None,
                                timestamp_writes: res.gpu_profiler.render_writes("splat_normal_ewa_accum"),
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(&res.normal_ewa_accum_pipeline);
                            if opaque_earlyz_active {
                                let accum_op_keys = [
                                    PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                    ctx.resources.buf_binding_key(imported.projected),
                                    ctx.resources.buf_binding_key(imported.opaque_vals),
                                    ctx.resources.tex_binding_key(raw_n),
                                    ctx.resources.tex_binding_key(raw_d),
                                    ctx.resources.tex_binding_key(gbuf.instance_id),
                                ];
                                let accum_op_bg = ctx.bind_cache.get_or_create(
                                    res.normal_ewa_accum_layout_key,
                                    &accum_op_keys,
                                    || {
                                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: Some("normal_ewa_accum_opaque_bg"),
                                            layout: &res.normal_ewa_accum_bgl,
                                            entries: &[
                                                wgpu::BindGroupEntry {
                                                    binding: 0,
                                                    resource: res.cam_buf.as_entire_binding(),
                                                },
                                                wgpu::BindGroupEntry {
                                                    binding: 1,
                                                    resource: ctx
                                                        .resources
                                                        .buffer(imported.projected)
                                                        .as_entire_binding(),
                                                },
                                                wgpu::BindGroupEntry {
                                                    binding: 2,
                                                    resource: ctx
                                                        .resources
                                                        .buffer(imported.opaque_vals)
                                                        .as_entire_binding(),
                                                },
                                                wgpu::BindGroupEntry {
                                                    binding: 3,
                                                    resource: wgpu::BindingResource::TextureView(
                                                        ctx.resources.texture_view(raw_n),
                                                    ),
                                                },
                                                wgpu::BindGroupEntry {
                                                    binding: 4,
                                                    resource: wgpu::BindingResource::TextureView(
                                                        ctx.resources.texture_view(raw_d),
                                                    ),
                                                },
                                                wgpu::BindGroupEntry {
                                                    binding: 5,
                                                    resource: wgpu::BindingResource::TextureView(
                                                        ctx.resources.texture_view(gbuf.instance_id),
                                                    ),
                                                },
                                            ],
                                        })
                                    },
                                );
                                rpass.set_bind_group(0, accum_op_bg.as_ref(), &[]);
                                rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 32);
                            }
                            rpass.set_bind_group(0, accum_bg.as_ref(), &[]);
                            match cpu_draw_count {
                                Some((op_n, _)) => {
                                    if op_n > 0 {
                                        rpass.draw(0..6, 0..op_n);
                                    }
                                }
                                None => {
                                    rpass.draw_indirect(ctx.resources.buffer(imported.draw_indirect), 0)
                                }
                            }
                        }

                        // Sub-pass 1c: Fullscreen EWA Normal & Depth Resolve -> gbuf.normal & gbuf.depth
                        let resolve_keys = [
                            ctx.resources.tex_binding_key(raw_n),
                            ctx.resources.tex_binding_key(raw_d),
                            ctx.resources.tex_binding_key(acc_n),
                            ctx.resources.tex_binding_key(acc_d),
                        ];
                        let resolve_bg = ctx.bind_cache.get_or_create(
                            res.normal_ewa_resolve_layout_key,
                            &resolve_keys,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("normal_ewa_resolve_bg"),
                                    layout: &res.normal_ewa_resolve_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry {
                                            binding: 0,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(raw_n),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 1,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(raw_d),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 2,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(acc_n),
                                            ),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 3,
                                            resource: wgpu::BindingResource::TextureView(
                                                ctx.resources.texture_view(acc_d),
                                            ),
                                        },
                                    ],
                                })
                            },
                        );
                        {
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("splat_normal_ewa_resolve_pass"),
                                color_attachments: &[
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(gbuf.normal),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(gbuf.depth),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                                r: 1000.0,
                                                g: 0.0,
                                                b: 0.0,
                                                a: 0.0,
                                            }),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                ],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(&res.normal_ewa_resolve_pipeline);
                            rpass.set_bind_group(0, resolve_bg.as_ref(), &[]);
                            rpass.draw(0..3, 0..1);
                        }
                    }
                }
            },
        );

        (gbuf, imported)
    }

    fn build_textured_surface_geometry_passes<'a>(
        res: &'a StaticPipelines,
        dyn_tex: &'a DynamicTexturePool,
        tex_surf: &'a TexturedSurfacePassResources,
        graph: &mut RenderGraphBuilder<'a>,
        gbuf: SceneGBuffer,
        virtual_w: u32,
        virtual_h: u32,
    ) {
        if tex_surf.prepared_draws.is_empty() {
            return;
        }
        let splat_depth_snap = graph.create_texture(RgTextureDesc::d2(
            "splat_depth_snap",
            virtual_w,
            virtual_h,
            VirtualTargets::GBUF_DEPTH_FORMAT,
        ));
        let surf_hw_depth = graph.create_texture(RgTextureDesc::d2(
            "surf_hw_depth",
            virtual_w,
            virtual_h,
            wgpu::TextureFormat::Depth32Float,
        ));

        graph.add_pass(
            "textured_surface_depth_snap",
            RgPassFlags::NONE,
            |pb| {
                pb.copy_src_tex(gbuf.depth).copy_dst_tex(splat_depth_snap);
            },
            move |ctx| {
                if let (Some(src), Some(dst)) = (
                    ctx.resources.texture(gbuf.depth),
                    ctx.resources.texture(splat_depth_snap),
                ) {
                    ctx.encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: src,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: dst,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: virtual_w,
                            height: virtual_h,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            },
        );

        graph.add_pass(
            "textured_surface_gbuffer_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.sample_tex(splat_depth_snap)
                    .color_target_blend(gbuf.albedo)
                    .color_target_blend(gbuf.normal)
                    .color_target_blend(gbuf.depth)
                    .color_target_blend(gbuf.pbr)
                    .color_target_blend(gbuf.mat_kind)
                    .color_target_blend(gbuf.instance_id)
                    .color_target_blend(gbuf.velocity)
                    .depth_target(surf_hw_depth);
            },
            move |ctx| {
                let depth_key = ctx.resources.tex_binding_key(splat_depth_snap);
                let depth_view = ctx.resources.texture_view(splat_depth_snap);
                let mut draw_bgs = Vec::with_capacity(tex_surf.prepared_draws.len());
                for d in &tex_surf.prepared_draws {
                    let bg = tex_surf.bind_group_for_draw(
                        ctx.device,
                        ctx.bind_cache,
                        &res.cam_buf,
                        res.ids.cam_buf,
                        depth_view,
                        depth_key,
                        dyn_tex,
                        d.albedo_slot.as_deref(),
                        d.emissive_slot.as_deref(),
                    );
                    draw_bgs.push(bg);
                }

                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("textured_surface_gbuffer_pass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(gbuf.albedo),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(gbuf.normal),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(gbuf.depth),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(gbuf.pbr),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(gbuf.mat_kind),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(gbuf.instance_id),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(gbuf.velocity),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: ctx.resources.texture_view(surf_hw_depth),
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_vertex_buffer(0, tex_surf.vertex_buf.slice(..));
                rpass.set_index_buffer(tex_surf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                for (d, bg) in tex_surf.prepared_draws.iter().zip(draw_bgs.iter()) {
                    let pipe = if d.double_sided {
                        &tex_surf.gbuf_pipeline_double_sided
                    } else {
                        &tex_surf.gbuf_pipeline_cull_back
                    };
                    rpass.set_pipeline(pipe);
                    rpass.set_bind_group(0, bg.as_ref(), &[d.uniform_offset]);
                    rpass.draw_indexed(
                        d.first_index..(d.first_index + d.index_count),
                        d.base_vertex,
                        0..1,
                    );
                }
            },
        );
    }

    fn build_textured_surface_emissive_pass<'a>(
        res: &'a StaticPipelines,
        dyn_tex: &'a DynamicTexturePool,
        tex_surf: &'a TexturedSurfacePassResources,
        graph: &mut RenderGraphBuilder<'a>,
        gbuf: SceneGBuffer,
        direct_hdr: RgTextureId,
    ) {
        if !tex_surf.prepared_draws.iter().any(|d| d.has_emissive) {
            return;
        }
        graph.add_pass(
            "textured_surface_emissive_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.sample_tex(gbuf.depth).color_target_blend(direct_hdr);
            },
            move |ctx| {
                let depth_key = ctx.resources.tex_binding_key(gbuf.depth);
                let depth_view = ctx.resources.texture_view(gbuf.depth);
                let mut emissive_draws = Vec::new();
                for d in &tex_surf.prepared_draws {
                    if !d.has_emissive {
                        continue;
                    }
                    let bg = tex_surf.bind_group_for_draw(
                        ctx.device,
                        ctx.bind_cache,
                        &res.cam_buf,
                        res.ids.cam_buf,
                        depth_view,
                        depth_key,
                        dyn_tex,
                        d.albedo_slot.as_deref(),
                        d.emissive_slot.as_deref(),
                    );
                    emissive_draws.push((d, bg));
                }
                if emissive_draws.is_empty() {
                    return;
                }
                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("textured_surface_emissive_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ctx.resources.texture_view(direct_hdr),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_vertex_buffer(0, tex_surf.vertex_buf.slice(..));
                rpass.set_index_buffer(tex_surf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                for (d, bg) in emissive_draws {
                    let pipe = if d.double_sided {
                        &tex_surf.emissive_pipeline_double_sided
                    } else {
                        &tex_surf.emissive_pipeline_cull_back
                    };
                    rpass.set_pipeline(pipe);
                    rpass.set_bind_group(0, bg.as_ref(), &[d.uniform_offset]);
                    rpass.draw_indexed(
                        d.first_index..(d.first_index + d.index_count),
                        d.base_vertex,
                        0..1,
                    );
                }
            },
        );
    }

    /// Register all Phase 3 Lighting, Shadow, Virtual Hi-Z, Surfel GI, Hybrid AO & GI/SSR passes.
    /// Transient passes (`cluster_froxel`, `virtual_hiz`, `hybrid_ao`, `deferred_pbr`, `gi_ssr_composite`)
    /// are ALWAYS registered so RenderGraph's automatic dead-pass culler trims unused branches per `DebugView`!
    #[allow(clippy::too_many_arguments)]
    fn build_phase3_lighting_and_gi_passes<'a>(
        res: &'a StaticPipelines,
        shadows: ShadowMapBundle<'a>,
        surfel_vol_a: &'a SurfelVolumeTex,
        surfel_vol_b: &'a SurfelVolumeTex,
        wrc_targets: &'a WorldRcTargets,
        vol_pool: &'a GpuVolumePool,
        graph: &mut RenderGraphBuilder<'a>,
        gbuf: SceneGBuffer,
        imported: Option<ImportedSplatPoolBuffers>,
        materials_buf: RgBufferId,
        prep: &FramePrep,
        virtual_w: u32,
        virtual_h: u32,
        debug_view: DebugView,
        allow_extract: bool,
        tex_surf_ctx: Option<(&'a TexturedSurfacePassResources, &'a DynamicTexturePool)>,
    ) -> Phase3LightingOutputs {
        let (dir_cookie_key, dir_cookie_view): (PhysicalBindingKey, &'a wgpu::TextureView) =
            if !prep.dir_cookie_slot.is_empty() {
                if let Some(entry) = tex_surf_ctx.and_then(|(_, d)| d.get(&prep.dir_cookie_slot)) {
                    (
                        PhysicalBindingKey::texture(entry.physical_id, entry.generation),
                        &entry.view,
                    )
                } else {
                    (
                        PhysicalBindingKey::texture(res.ids.white_dummy_tex, 0),
                        &res.white_dummy_view,
                    )
                }
            } else {
                (
                    PhysicalBindingKey::texture(res.ids.white_dummy_tex, 0),
                    &res.white_dummy_view,
                )
            };
        let dir_shadow_rg = graph.import_texture(
            "dir_csm_shadow_map",
            ExternalTexture::view_only(
                shadows.dir_view,
                res.ids.dir_shadow_tex,
                shadows.dir_res * 2,
                shadows.dir_res,
                wgpu::TextureFormat::Depth32Float,
            )
            .with_generation(shadows.dir_gen),
        );
        let local_shadow_rg = graph.import_texture(
            "local_shadow_atlas",
            ExternalTexture::view_only(
                shadows.local_view,
                res.ids.local_shadow_atlas_tex,
                SHADOW_ATLAS_SIZE,
                SHADOW_ATLAS_SIZE,
                wgpu::TextureFormat::Depth32Float,
            ),
        );

        // Select ping-pong Surfel Radiance Volume (prev -> curr when updating; active volume when reading)
        let (surfel_prev_tex, surfel_prev_pid, surfel_curr_tex, surfel_curr_pid) =
            if prep.surfel_ping {
                (
                    surfel_vol_b,
                    res.ids.surfel_vol_b,
                    surfel_vol_a,
                    res.ids.surfel_vol_a,
                )
            } else {
                (
                    surfel_vol_a,
                    res.ids.surfel_vol_a,
                    surfel_vol_b,
                    res.ids.surfel_vol_b,
                )
            };
        let (active_surfel_tex, active_surfel_pid) =
            if prep.run_surfel_gi && prep.surfel_update_mask != 0 {
                (surfel_curr_tex, surfel_curr_pid)
            } else {
                (surfel_prev_tex, surfel_prev_pid)
            };

        let surfel_active_rg = graph.import_texture(
            "surfel_radiance_vol",
            ExternalTexture::view_only(
                &active_surfel_tex.full_view,
                active_surfel_pid,
                SURFEL_ATLAS_W,
                SURFEL_ATLAS_H,
                wgpu::TextureFormat::Rgba16Float,
            ),
        );

        let (wrc_c1_sh_prev_view, wrc_c1_sh_prev_pid, wrc_c1_sh_curr_view, wrc_c1_sh_curr_pid) =
            if prep.wrc_ping {
                (
                    &wrc_targets.c1_sh_b_view,
                    wrc_targets.c1_sh_b_pid,
                    &wrc_targets.c1_sh_a_view,
                    wrc_targets.c1_sh_a_pid,
                )
            } else {
                (
                    &wrc_targets.c1_sh_a_view,
                    wrc_targets.c1_sh_a_pid,
                    &wrc_targets.c1_sh_b_view,
                    wrc_targets.c1_sh_b_pid,
                )
            };
        let (wrc_c1_sh_active_view, wrc_c1_sh_active_pid) = if prep.run_world_rc {
            (wrc_c1_sh_curr_view, wrc_c1_sh_curr_pid)
        } else {
            (wrc_c1_sh_prev_view, wrc_c1_sh_prev_pid)
        };
        let wrc_c1_sh_active_rg = graph.import_texture(
            "world_rc_c1_sh",
            ExternalTexture::view_only(
                wrc_c1_sh_active_view,
                wrc_c1_sh_active_pid,
                WRC_C1_DIM * 4,
                WRC_C1_DIM,
                wgpu::TextureFormat::Rgba16Float,
            ),
        );

        let (
            wrc_far_sh_prev_tex,
            wrc_far_sh_prev_view,
            wrc_far_sh_prev_pid,
            wrc_far_sh_curr_tex,
            wrc_far_sh_curr_view,
            wrc_far_sh_curr_pid,
        ) = if prep.wrc_far_ping {
            (
                &wrc_targets.far_sh_b_tex,
                &wrc_targets.far_sh_b_view,
                wrc_targets.far_sh_b_pid,
                &wrc_targets.far_sh_a_tex,
                &wrc_targets.far_sh_a_view,
                wrc_targets.far_sh_a_pid,
            )
        } else {
            (
                &wrc_targets.far_sh_a_tex,
                &wrc_targets.far_sh_a_view,
                wrc_targets.far_sh_a_pid,
                &wrc_targets.far_sh_b_tex,
                &wrc_targets.far_sh_b_view,
                wrc_targets.far_sh_b_pid,
            )
        };
        let (wrc_far_sh_active_view, wrc_far_sh_active_pid) =
            if prep.run_world_rc && prep.far_rc_z_count > 0 {
                (wrc_far_sh_curr_view, wrc_far_sh_curr_pid)
            } else {
                (wrc_far_sh_prev_view, wrc_far_sh_prev_pid)
            };
        let wrc_far_sh_active_rg = graph.import_texture(
            "world_rc_far_sh",
            ExternalTexture::view_only(
                wrc_far_sh_active_view,
                wrc_far_sh_active_pid,
                WRC_FAR_DIM * 4,
                WRC_FAR_DIM,
                wgpu::TextureFormat::Rgba16Float,
            ),
        );

        // ─── Pass 3A: Static-Cached + Dynamic-Overlay 3DGS Splat Shadow Maps (CSM + Local Atlas) ──
        if prep.shadow_dirty {
            if let Some(imp) = imported {
                let dir_jobs = prep.dir_jobs.clone();
                let local_jobs = prep.local_jobs.clone();
                let splat_count = prep.splat_count;
                let cluster_count = prep.cluster_count;
                let shadow_static_dirty = prep.shadow_static_dirty;
                let static_ranges = prep.shadow_static_ranges.clone();
                let dynamic_ranges = prep.shadow_dynamic_ranges.clone();
                graph.add_pass(
                    "shadow_depth_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.read_buf(imp.active_splats)
                            .read_buf(imp.instances)
                            .read_buf(imp.splat_instance_ids)
                            .read_buf(imp.materials)
                            .depth_target(dir_shadow_rg)
                            .depth_target(local_shadow_rg);
                    },
                    move |ctx| {
                        let keys = [
                            PhysicalBindingKey::buffer(res.ids.shadow_pass_buf, 0),
                            ctx.resources.buf_binding_key(imp.active_splats),
                            ctx.resources.buf_binding_key(imp.instances),
                            ctx.resources.buf_binding_key(imp.splat_instance_ids),
                            ctx.resources.buf_binding_key(imp.materials),
                            PhysicalBindingKey::texture(res.ids.footprint_tex, 0),
                            PhysicalBindingKey::sampler(res.ids.atlas_sampler),
                        ];
                        let bg = ctx.bind_cache.get_or_create(
                            res.splat_shadow_layout_key,
                            &keys,
                            || {
                                make_splat_shadow_bg(
                                    ctx.device,
                                    &res.splat_shadow_bgl,
                                    &res.shadow_pass_buf,
                                    ctx.resources.buffer(imp.active_splats),
                                    ctx.resources.buffer(imp.instances),
                                    ctx.resources.buffer(imp.splat_instance_ids),
                                    ctx.resources.buffer(imp.materials),
                                    &res.footprint_view,
                                    &res.atlas_sampler,
                                )
                            },
                        );

                        let dir_job_count = dir_jobs.len().min(MAX_SHADOW_JOBS);
                        let local_job_count = local_jobs
                            .len()
                            .min(MAX_SHADOW_JOBS.saturating_sub(dir_job_count));

                        // 1. Static Shadow Bake (GPU-Driven Cluster Frustum + Texel-Locked LOD Culling!)
                        if shadow_static_dirty && splat_count > 0 {
                            if cluster_count > 0 {
                                let cl_keys = [
                                    PhysicalBindingKey::buffer(res.ids.shadow_pass_buf, 0),
                                    ctx.resources.buf_binding_key(imp.active_splats),
                                    ctx.resources.buf_binding_key(imp.instances),
                                    PhysicalBindingKey::buffer(
                                        res.ids.shadow_vis_clusters,
                                        res.shadow_culler.vis_clusters_gen,
                                    ),
                                    ctx.resources.buf_binding_key(imp.materials),
                                    PhysicalBindingKey::texture(res.ids.footprint_tex, 0),
                                    PhysicalBindingKey::sampler(res.ids.atlas_sampler),
                                ];
                                let bg_clustered = ctx.bind_cache.get_or_create(
                                    res.splat_shadow_layout_key,
                                    &cl_keys,
                                    || {
                                        make_splat_shadow_bg(
                                            ctx.device,
                                            &res.splat_shadow_bgl,
                                            &res.shadow_pass_buf,
                                            ctx.resources.buffer(imp.active_splats),
                                            ctx.resources.buffer(imp.instances),
                                            res.shadow_culler.vis_clusters_buf(),
                                            ctx.resources.buffer(imp.materials),
                                            &res.footprint_view,
                                            &res.atlas_sampler,
                                        )
                                    },
                                );
                                for (j_i, job) in dir_jobs.iter().take(dir_job_count).enumerate() {
                                    res.shadow_culler.encode_cull_job(
                                        ctx.encoder,
                                        j_i,
                                        cluster_count,
                                    );
                                    let mut rpass = ctx.encoder.begin_render_pass(
                                        &wgpu::RenderPassDescriptor {
                                            label: Some("dir_csm_shadow_static_clustered_pass"),
                                            color_attachments: &[],
                                            depth_stencil_attachment: Some(
                                                wgpu::RenderPassDepthStencilAttachment {
                                                    view: shadows.dir_static_view,
                                                    depth_ops: Some(wgpu::Operations {
                                                        load: if j_i == 0 {
                                                            wgpu::LoadOp::Clear(1.0)
                                                        } else {
                                                            wgpu::LoadOp::Load
                                                        },
                                                        store: wgpu::StoreOp::Store,
                                                    }),
                                                    stencil_ops: None,
                                                },
                                            ),
                                            timestamp_writes: res
                                                .gpu_profiler
                                                .render_writes("dir_csm_shadow_static"),
                                            occlusion_query_set: None,
                                        },
                                    );
                                    rpass.set_pipeline(&res.splat_shadow_clustered_pipeline);
                                    rpass.set_viewport(
                                        job.viewport[0],
                                        job.viewport[1],
                                        job.viewport[2],
                                        job.viewport[3],
                                        0.0,
                                        1.0,
                                    );
                                    rpass.set_scissor_rect(
                                        job.viewport[0] as u32,
                                        job.viewport[1] as u32,
                                        job.viewport[2] as u32,
                                        job.viewport[3] as u32,
                                    );
                                    rpass.set_bind_group(
                                        0,
                                        bg_clustered.as_ref(),
                                        &[(j_i as u32) * (SHADOW_UNIFORM_STRIDE as u32)],
                                    );
                                    rpass.draw_indirect(res.shadow_culler.draw_indirect_buf(), 0);
                                }
                                for (l_i, job) in
                                    local_jobs.iter().take(local_job_count).enumerate()
                                {
                                    let job_idx = dir_job_count + l_i;
                                    res.shadow_culler.encode_cull_job(
                                        ctx.encoder,
                                        job_idx,
                                        cluster_count,
                                    );
                                    let mut rpass = ctx.encoder.begin_render_pass(
                                        &wgpu::RenderPassDescriptor {
                                            label: Some("local_atlas_shadow_static_clustered_pass"),
                                            color_attachments: &[],
                                            depth_stencil_attachment: Some(
                                                wgpu::RenderPassDepthStencilAttachment {
                                                    view: shadows.local_static_view,
                                                    depth_ops: Some(wgpu::Operations {
                                                        load: if l_i == 0 {
                                                            wgpu::LoadOp::Clear(1.0)
                                                        } else {
                                                            wgpu::LoadOp::Load
                                                        },
                                                        store: wgpu::StoreOp::Store,
                                                    }),
                                                    stencil_ops: None,
                                                },
                                            ),
                                            timestamp_writes: res
                                                .gpu_profiler
                                                .render_writes("local_atlas_shadow_static"),
                                            occlusion_query_set: None,
                                        },
                                    );
                                    rpass.set_pipeline(&res.splat_shadow_clustered_pipeline);
                                    rpass.set_viewport(
                                        job.viewport[0],
                                        job.viewport[1],
                                        job.viewport[2],
                                        job.viewport[3],
                                        0.0,
                                        1.0,
                                    );
                                    rpass.set_scissor_rect(
                                        job.viewport[0] as u32,
                                        job.viewport[1] as u32,
                                        job.viewport[2] as u32,
                                        job.viewport[3] as u32,
                                    );
                                    rpass.set_bind_group(
                                        0,
                                        bg_clustered.as_ref(),
                                        &[(job_idx as u32) * (SHADOW_UNIFORM_STRIDE as u32)],
                                    );
                                    rpass.draw_indirect(res.shadow_culler.draw_indirect_buf(), 0);
                                }
                            } else {
                                if dir_job_count > 0 {
                                    let mut rpass = ctx.encoder.begin_render_pass(
                                        &wgpu::RenderPassDescriptor {
                                            label: Some("dir_csm_shadow_static_pass"),
                                            color_attachments: &[],
                                            depth_stencil_attachment: Some(
                                                wgpu::RenderPassDepthStencilAttachment {
                                                    view: shadows.dir_static_view,
                                                    depth_ops: Some(wgpu::Operations {
                                                        load: wgpu::LoadOp::Clear(1.0),
                                                        store: wgpu::StoreOp::Store,
                                                    }),
                                                    stencil_ops: None,
                                                },
                                            ),
                                            timestamp_writes: res
                                                .gpu_profiler
                                                .render_writes("dir_csm_shadow_static"),
                                            occlusion_query_set: None,
                                        },
                                    );
                                    rpass.set_pipeline(&res.splat_shadow_pipeline);
                                    for (j_i, job) in
                                        dir_jobs.iter().take(dir_job_count).enumerate()
                                    {
                                        rpass.set_viewport(
                                            job.viewport[0],
                                            job.viewport[1],
                                            job.viewport[2],
                                            job.viewport[3],
                                            0.0,
                                            1.0,
                                        );
                                        rpass.set_scissor_rect(
                                            job.viewport[0] as u32,
                                            job.viewport[1] as u32,
                                            job.viewport[2] as u32,
                                            job.viewport[3] as u32,
                                        );
                                        rpass.set_bind_group(
                                            0,
                                            bg.as_ref(),
                                            &[(j_i as u32) * (SHADOW_UNIFORM_STRIDE as u32)],
                                        );
                                        for r in &static_ranges {
                                            rpass.draw(0..6, r.clone());
                                        }
                                    }
                                }

                                if local_job_count > 0 {
                                    let mut rpass = ctx.encoder.begin_render_pass(
                                        &wgpu::RenderPassDescriptor {
                                            label: Some("local_atlas_shadow_static_pass"),
                                            color_attachments: &[],
                                            depth_stencil_attachment: Some(
                                                wgpu::RenderPassDepthStencilAttachment {
                                                    view: shadows.local_static_view,
                                                    depth_ops: Some(wgpu::Operations {
                                                        load: wgpu::LoadOp::Clear(1.0),
                                                        store: wgpu::StoreOp::Store,
                                                    }),
                                                    stencil_ops: None,
                                                },
                                            ),
                                            timestamp_writes: res
                                                .gpu_profiler
                                                .render_writes("local_atlas_shadow_static"),
                                            occlusion_query_set: None,
                                        },
                                    );
                                    rpass.set_pipeline(&res.splat_shadow_pipeline);
                                    for (l_i, job) in
                                        local_jobs.iter().take(local_job_count).enumerate()
                                    {
                                        let job_idx = (dir_job_count + l_i) as u32;
                                        rpass.set_viewport(
                                            job.viewport[0],
                                            job.viewport[1],
                                            job.viewport[2],
                                            job.viewport[3],
                                            0.0,
                                            1.0,
                                        );
                                        rpass.set_scissor_rect(
                                            job.viewport[0] as u32,
                                            job.viewport[1] as u32,
                                            job.viewport[2] as u32,
                                            job.viewport[3] as u32,
                                        );
                                        rpass.set_bind_group(
                                            0,
                                            bg.as_ref(),
                                            &[job_idx * (SHADOW_UNIFORM_STRIDE as u32)],
                                        );
                                        for r in &static_ranges {
                                            rpass.draw(0..6, r.clone());
                                        }
                                    }
                                }
                            }
                        }

                        // 2. Hardware GPU depth blit: Static Cache -> Active Shadow Map (~0.08 ms)
                        if dir_job_count > 0 {
                            ctx.encoder.copy_texture_to_texture(
                                shadows.dir_static_tex.as_image_copy(),
                                shadows.dir_tex.as_image_copy(),
                                wgpu::Extent3d {
                                    width: shadows.dir_res * 2,
                                    height: shadows.dir_res,
                                    depth_or_array_layers: 1,
                                },
                            );
                        }
                        if local_job_count > 0 {
                            ctx.encoder.copy_texture_to_texture(
                                shadows.local_static_tex.as_image_copy(),
                                shadows.local_tex.as_image_copy(),
                                wgpu::Extent3d {
                                    width: SHADOW_ATLAS_SIZE,
                                    height: SHADOW_ATLAS_SIZE,
                                    depth_or_array_layers: 1,
                                },
                            );
                        }

                        // 3. Dynamic Shadow Overlay (`LoadOp::Load` preserves cached static depth!)
                        if !dynamic_ranges.is_empty() && splat_count > 0 {
                            if dir_job_count > 0 {
                                let mut rpass = ctx.encoder.begin_render_pass(
                                    &wgpu::RenderPassDescriptor {
                                        label: Some("dir_csm_shadow_dynamic_pass"),
                                        color_attachments: &[],
                                        depth_stencil_attachment: Some(
                                            wgpu::RenderPassDepthStencilAttachment {
                                                view: ctx.resources.texture_view(dir_shadow_rg),
                                                depth_ops: Some(wgpu::Operations {
                                                    load: wgpu::LoadOp::Load,
                                                    store: wgpu::StoreOp::Store,
                                                }),
                                                stencil_ops: None,
                                            },
                                        ),
                                        timestamp_writes: res
                                            .gpu_profiler
                                            .render_writes("dir_csm_shadow_dynamic"),
                                        occlusion_query_set: None,
                                    },
                                );
                                rpass.set_pipeline(&res.splat_shadow_pipeline);
                                for (j_i, job) in dir_jobs.iter().take(dir_job_count).enumerate() {
                                    rpass.set_viewport(
                                        job.viewport[0],
                                        job.viewport[1],
                                        job.viewport[2],
                                        job.viewport[3],
                                        0.0,
                                        1.0,
                                    );
                                    rpass.set_scissor_rect(
                                        job.viewport[0] as u32,
                                        job.viewport[1] as u32,
                                        job.viewport[2] as u32,
                                        job.viewport[3] as u32,
                                    );
                                    rpass.set_bind_group(
                                        0,
                                        bg.as_ref(),
                                        &[(j_i as u32) * (SHADOW_UNIFORM_STRIDE as u32)],
                                    );
                                    for r in &dynamic_ranges {
                                        rpass.draw(0..6, r.clone());
                                    }
                                }
                            }

                            if local_job_count > 0 {
                                let mut rpass = ctx.encoder.begin_render_pass(
                                    &wgpu::RenderPassDescriptor {
                                        label: Some("local_atlas_shadow_dynamic_pass"),
                                        color_attachments: &[],
                                        depth_stencil_attachment: Some(
                                            wgpu::RenderPassDepthStencilAttachment {
                                                view: ctx.resources.texture_view(local_shadow_rg),
                                                depth_ops: Some(wgpu::Operations {
                                                    load: wgpu::LoadOp::Load,
                                                    store: wgpu::StoreOp::Store,
                                                }),
                                                stencil_ops: None,
                                            },
                                        ),
                                        timestamp_writes: res
                                            .gpu_profiler
                                            .render_writes("local_atlas_shadow_dynamic"),
                                        occlusion_query_set: None,
                                    },
                                );
                                rpass.set_pipeline(&res.splat_shadow_pipeline);
                                for (l_i, job) in
                                    local_jobs.iter().take(local_job_count).enumerate()
                                {
                                    let job_idx = (dir_job_count + l_i) as u32;
                                    rpass.set_viewport(
                                        job.viewport[0],
                                        job.viewport[1],
                                        job.viewport[2],
                                        job.viewport[3],
                                        0.0,
                                        1.0,
                                    );
                                    rpass.set_scissor_rect(
                                        job.viewport[0] as u32,
                                        job.viewport[1] as u32,
                                        job.viewport[2] as u32,
                                        job.viewport[3] as u32,
                                    );
                                    rpass.set_bind_group(
                                        0,
                                        bg.as_ref(),
                                        &[job_idx * (SHADOW_UNIFORM_STRIDE as u32)],
                                    );
                                    for r in &dynamic_ranges {
                                        rpass.draw(0..6, r.clone());
                                    }
                                }
                            }
                        }
                    },
                );
            }
        }

        // ─── Pass 3B: M1 3DGS Anisotropic Clipmap Surfel Volume (4x32^3x6 = 96x64x128 x 4 mips) ─
        if prep.run_surfel_gi {
            if let Some(imp) = imported {
                let surfel_accum = graph.create_buffer(RgBufferDesc::new(
                    "surfel_accum_atomic",
                    (SURFEL_TOTAL_DIRECTED_VOXELS as u64) * 16,
                ));
                let splat_count = prep.splat_count;
                let update_mask = prep.surfel_update_mask;
                graph.add_pass(
                    "surfel_gi_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.read_buf(imp.active_splats)
                            .read_buf(imp.instances)
                            .read_buf(imp.splat_instance_ids)
                            .read_buf(imp.materials)
                            .sample_tex(dir_shadow_rg)
                            .read_write_buf(surfel_accum)
                            .storage_tex_write(surfel_active_rg);
                    },
                    move |ctx| {
                        // Static convergence freeze: zero GPU compute/DMA cost while keeping RG topology identical
                        if update_mask == 0 {
                            return;
                        }

                        // Preserve skipped cascades (all 4 mips) verbatim via hardware DMA before writing active ones
                        if update_mask != ((1u32 << SURFEL_CASCADES) - 1u32) {
                            for c in 0..SURFEL_CASCADES {
                                if (update_mask & (1u32 << c)) == 0 {
                                    for m in 0..SURFEL_GRID_MIPS {
                                        let w = (SURFEL_ATLAS_W >> m).max(1);
                                        let h = (SURFEL_ATLAS_H >> m).max(1);
                                        let d = (SURFEL_GRID_DIM >> m).max(1);
                                        let z_off = (c as u32) * d;
                                        ctx.encoder.copy_texture_to_texture(
                                            wgpu::TexelCopyTextureInfo {
                                                texture: &surfel_prev_tex.tex,
                                                mip_level: m,
                                                origin: wgpu::Origin3d { x: 0, y: 0, z: z_off },
                                                aspect: wgpu::TextureAspect::All,
                                            },
                                            wgpu::TexelCopyTextureInfo {
                                                texture: &surfel_curr_tex.tex,
                                                mip_level: m,
                                                origin: wgpu::Origin3d { x: 0, y: 0, z: z_off },
                                                aspect: wgpu::TextureAspect::All,
                                            },
                                            wgpu::Extent3d {
                                                width: w,
                                                height: h,
                                                depth_or_array_layers: d,
                                            },
                                        );
                                    }
                                }
                            }
                        }

                        // 1. Clear atomic accumulation grid
                        let clear_keys = [ctx.resources.buf_binding_key(surfel_accum)];
                        let clear_bg = ctx.bind_cache.get_or_create(
                            res.surfel_clear_layout_key,
                            &clear_keys,
                            || {
                                make_surfel_clear_bg(
                                    ctx.device,
                                    &res.surfel_clear_bgl,
                                    ctx.resources.buffer(surfel_accum),
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("surfel_gi_clear"),
                                    timestamp_writes: res.gpu_profiler.compute_writes("surfel_gi_clear"),
                                });
                            cpass.set_pipeline(&res.surfel_clear_pipeline);
                            cpass.set_bind_group(0, clear_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(
                                (SURFEL_TOTAL_DIRECTED_VOXELS * 4).div_ceil(64),
                                1,
                                1,
                            );
                        }

                        // 2. Stream active splats (including live MPM!) into 4-cascade 32^3 grid with direct sun + prev multi-bounce
                        if splat_count > 0 {
                            let inject_keys = [
                                PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                                ctx.resources.buf_binding_key(imp.active_splats),
                                ctx.resources.buf_binding_key(imp.instances),
                                ctx.resources.buf_binding_key(imp.splat_instance_ids),
                                ctx.resources.buf_binding_key(imp.materials),
                                ctx.resources.buf_binding_key(surfel_accum),
                                ctx.resources.tex_binding_key(dir_shadow_rg),
                                PhysicalBindingKey::sampler(res.ids.shadow_cmp_sampler),
                                PhysicalBindingKey::texture(surfel_prev_pid, 0),
                                PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                PhysicalBindingKey::buffer(res.ids.lights_buf, 0),
                                PhysicalBindingKey::texture(wrc_c1_sh_prev_pid, 0),
                                PhysicalBindingKey::buffer(res.world_rc.u_pids[0], 0),
                                PhysicalBindingKey::texture(wrc_far_sh_prev_pid, 0),
                            ];
                            let inject_bg = ctx.bind_cache.get_or_create(
                                res.surfel_inject_layout_key,
                                &inject_keys,
                                || {
                                    make_surfel_inject_bg(
                                        ctx.device,
                                        &res.surfel_inject_bgl,
                                        &res.style_buf,
                                        &res.lighting_buf,
                                        ctx.resources.buffer(imp.active_splats),
                                        ctx.resources.buffer(imp.instances),
                                        ctx.resources.buffer(imp.splat_instance_ids),
                                        ctx.resources.buffer(imp.materials),
                                        ctx.resources.buffer(surfel_accum),
                                        ctx.resources.texture_view(dir_shadow_rg),
                                        &res.shadow_cmp_sampler,
                                        &surfel_prev_tex.full_view,
                                        &res.linear_sampler,
                                        &res.lights_buf,
                                        wrc_c1_sh_prev_view,
                                        &res.world_rc.u_bufs[0],
                                        wrc_far_sh_prev_view,
                                    )
                                },
                            );
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("surfel_gi_inject"),
                                    timestamp_writes: res.gpu_profiler.compute_writes("surfel_gi_inject"),
                                });
                            let surfel_stride = (splat_count / 262_144).max(1);
                            let injected_count = splat_count.div_ceil(surfel_stride);
                            cpass.set_pipeline(&res.surfel_inject_pipeline);
                            cpass.set_bind_group(0, inject_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(injected_count.div_ceil(256), 1, 1);
                        }

                        // 3. Resolve atomic sums into mip 0 of `surfel_curr` with cascade reprojection
                        let res_keys = [
                            PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                            ctx.resources.buf_binding_key(surfel_accum),
                            PhysicalBindingKey::texture(surfel_prev_pid, 0),
                            PhysicalBindingKey::sampler(res.ids.linear_sampler),
                            PhysicalBindingKey::texture(surfel_curr_pid, 100),
                        ];
                        let resolve_bg = ctx.bind_cache.get_or_create(
                            res.surfel_resolve_layout_key,
                            &res_keys,
                            || {
                                make_surfel_resolve_bg(
                                    ctx.device,
                                    &res.surfel_resolve_bgl,
                                    &res.lighting_buf,
                                    ctx.resources.buffer(surfel_accum),
                                    &surfel_prev_tex.full_view,
                                    &res.linear_sampler,
                                    &surfel_curr_tex.mip_views[0],
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("surfel_gi_resolve"),
                                    timestamp_writes: res.gpu_profiler.compute_writes("surfel_gi_resolve"),
                                });
                            cpass.set_pipeline(&res.surfel_resolve_pipeline);
                            cpass.set_bind_group(0, resolve_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(
                                SURFEL_ATLAS_W / 4,
                                SURFEL_ATLAS_H / 4,
                                SURFEL_ATLAS_D / 4,
                            );
                        }

                        // 4. Downsample directional mips (96x64x128 -> 48x32x64 -> 24x16x32 -> 12x8x16)
                        for m in 1..(SURFEL_GRID_MIPS as usize) {
                            let dim_x = (SURFEL_ATLAS_W >> m).max(1);
                            let dim_y = (SURFEL_ATLAS_H >> m).max(1);
                            let dim_z = (SURFEL_ATLAS_D >> m).max(1);
                            let mip_keys = [
                                PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                                PhysicalBindingKey::texture(surfel_curr_pid, 100 + (m as u64 - 1)),
                                PhysicalBindingKey::texture(surfel_curr_pid, 100 + (m as u64)),
                            ];
                            let mip_bg = ctx.bind_cache.get_or_create(
                                res.surfel_mipgen_layout_key,
                                &mip_keys,
                                || {
                                    make_surfel_mipgen_bg(
                                        ctx.device,
                                        &res.surfel_mipgen_bgl,
                                        &res.lighting_buf,
                                        &surfel_curr_tex.mip_views[m - 1],
                                        &surfel_curr_tex.mip_views[m],
                                    )
                                },
                            );
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("surfel_gi_mipgen"),
                                    timestamp_writes: res.gpu_profiler.compute_writes("surfel_gi_mipgen"),
                                });
                            cpass.set_pipeline(&res.surfel_mipgen_pipeline);
                            cpass.set_bind_group(0, mip_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(
                                dim_x.div_ceil(4),
                                dim_y.div_ceil(4),
                                dim_z.div_ceil(4),
                            );
                        }
                    },
                );
            }
        }

        // ─── Pass 3C: A3 3D Clustered Froxel Light Culling (16x9x16, Ortho+Persp) ──
        let cluster_counts = graph.create_buffer(RgBufferDesc::new(
            "cluster_light_counts",
            (CLUSTER_TOTAL as u64) * 4,
        ));
        let cluster_indices = graph.create_buffer(RgBufferDesc::new(
            "cluster_light_indices",
            (CLUSTER_TOTAL as u64) * (MAX_LIGHTS_PER_CLUSTER as u64) * 4,
        ));
        graph.add_pass(
            "cluster_froxel_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.write_buf(cluster_counts).write_buf(cluster_indices);
            },
            move |ctx| {
                let keys = [
                    PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                    PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                    PhysicalBindingKey::buffer(res.ids.lights_buf, 0),
                    ctx.resources.buf_binding_key(cluster_counts),
                    ctx.resources.buf_binding_key(cluster_indices),
                ];
                let bg = ctx.bind_cache.get_or_create(
                    res.cluster_froxel_layout_key,
                    &keys,
                    || {
                        make_cluster_froxel_bg(
                            ctx.device,
                            &res.cluster_froxel_bgl,
                            &res.cam_buf,
                            &res.lighting_buf,
                            &res.lights_buf,
                            ctx.resources.buffer(cluster_counts),
                            ctx.resources.buffer(cluster_indices),
                        )
                    },
                );
                let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cluster_froxel_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&res.cluster_froxel_pipeline);
                cpass.set_bind_group(0, bg.as_ref(), &[]);
                cpass.dispatch_workgroups(CLUSTER_TOTAL.div_ceil(64), 1, 1);
            },
        );

        // ─── Pass 3D: Virtual Hi-Z Min/Max Linear-Depth Pyramid (4 mips Rg32Float) ─
        let hiz_mips = (virtual_w.min(virtual_h).ilog2() + 1).clamp(1, 4);
        let hiz_depth = graph.create_texture(
            RgTextureDesc::d2(
                "virtual_hiz_depth",
                virtual_w,
                virtual_h,
                wgpu::TextureFormat::Rg32Float,
            )
            .with_mips(hiz_mips)
            .with_usage(
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ),
        );
        graph.add_pass(
            "virtual_hiz_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.sample_tex(gbuf.depth).color_target(hiz_depth);
            },
            move |ctx| {
                let hiz_tex = ctx
                    .resources
                    .texture(hiz_depth)
                    .expect("Transient virtual_hiz_depth must have backing wgpu::Texture");
                let (hiz_pid, _) = ctx.resources.texture_physical_id(hiz_depth);
                let mip_views: Vec<wgpu::TextureView> = (0..hiz_mips)
                    .map(|m| {
                        hiz_tex.create_view(&wgpu::TextureViewDescriptor {
                            label: Some("virtual_hiz_mip"),
                            base_mip_level: m,
                            mip_level_count: Some(1),
                            ..Default::default()
                        })
                    })
                    .collect();

                // Mip 0: copy gbuf_depth -> (d, d)
                let base_keys = [ctx.resources.tex_binding_key(gbuf.depth)];
                let base_bg = ctx.bind_cache.get_or_create(
                    res.virtual_hiz_layout_key,
                    &base_keys,
                    || {
                        make_single_tex_bg(
                            ctx.device,
                            &res.virtual_hiz_bgl,
                            ctx.resources.texture_view(gbuf.depth),
                            "hiz_base_bg",
                        )
                    },
                );
                {
                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("virtual_hiz_mip0"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &mip_views[0],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rpass.set_pipeline(&res.virtual_hiz_base_pipeline);
                    rpass.set_bind_group(0, base_bg.as_ref(), &[]);
                    rpass.draw(0..3, 0..1);
                }

                // Mips 1..hiz_mips: 2x2 min/max reduction
                for m in 1..(hiz_mips as usize) {
                    let down_keys = [PhysicalBindingKey::texture(hiz_pid, (m as u64) + 10)];
                    let down_bg = ctx.bind_cache.get_or_create(
                        res.virtual_hiz_layout_key,
                        &down_keys,
                        || {
                            make_single_tex_bg(
                                ctx.device,
                                &res.virtual_hiz_bgl,
                                &mip_views[m - 1],
                                "hiz_down_bg",
                            )
                        },
                    );
                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("virtual_hiz_down"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &mip_views[m],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rpass.set_pipeline(&res.virtual_hiz_down_pipeline);
                    rpass.set_bind_group(0, down_bg.as_ref(), &[]);
                    rpass.draw(0..3, 0..1);
                }
            },
        );

        let compare_active = prep.compare_mode != DebugCompareMode::Single;
        let use_final_style_for_main = compare_active;
        let main_style_id = if use_final_style_for_main {
            res.ids.style_final_buf
        } else {
            res.ids.style_buf
        };
        let main_style_buf = if use_final_style_for_main {
            &res.style_final_buf
        } else {
            &res.style_buf
        };

        // ─── Pass 3E: C3 Hybrid AO (World-Space Surfel Voxel AO + Short-Radius Virtual GTAO) ─
        let ao_bent = graph.create_texture(RgTextureDesc::d2(
            "hybrid_ao_bent",
            virtual_w,
            virtual_h,
            VirtualTargets::SCENE_HDR_FORMAT,
        ));
        if allow_extract && (compare_active || debug_view.is_ao_only()) {
            graph.extract_texture(ao_bent, EXTRACTION_AO_BENT);
        }
        graph.add_pass(
            "hybrid_ao_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.sample_tex(gbuf.albedo)
                    .sample_tex(gbuf.normal)
                    .sample_tex(gbuf.depth)
                    .sample_tex(gbuf.mat_kind)
                    .sample_tex(hiz_depth)
                    .sample_tex(surfel_active_rg)
                    .color_target(ao_bent);
            },
            move |ctx| {
                let keys = [
                    PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                    PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                    ctx.resources.tex_binding_key(gbuf.albedo),
                    ctx.resources.tex_binding_key(gbuf.normal),
                    ctx.resources.tex_binding_key(gbuf.depth),
                    ctx.resources.tex_binding_key(gbuf.mat_kind),
                    ctx.resources.tex_binding_key(hiz_depth),
                    ctx.resources.tex_binding_key(surfel_active_rg),
                    PhysicalBindingKey::sampler(res.ids.linear_sampler),
                    PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                ];
                let bg = ctx.bind_cache.get_or_create(
                    res.hybrid_ao_layout_key,
                    &keys,
                    || {
                        make_hybrid_ao_bg(
                            ctx.device,
                            &res.hybrid_ao_bgl,
                            &res.cam_buf,
                            &res.lighting_buf,
                            ctx.resources.texture_view(gbuf.albedo),
                            ctx.resources.texture_view(gbuf.normal),
                            ctx.resources.texture_view(gbuf.depth),
                            ctx.resources.texture_view(gbuf.mat_kind),
                            ctx.resources.texture_view(hiz_depth),
                            ctx.resources.texture_view(surfel_active_rg),
                            &res.linear_sampler,
                            &res.blue_noise_view,
                        )
                    },
                );
                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("hybrid_ao_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ctx.resources.texture_view(ao_bent),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: res.gpu_profiler.render_writes("hybrid_ao"),
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&res.hybrid_ao_pipeline);
                rpass.set_bind_group(0, bg.as_ref(), &[]);
                rpass.draw(0..3, 0..1);
            },
        );

        // ─── Pass 4A: Deferred UE 5.9 Direct PBR + Froxel Local Lights + B3 Shadows ─
        let direct_hdr = graph.create_texture(RgTextureDesc::d2(
            "direct_hdr",
            virtual_w,
            virtual_h,
            VirtualTargets::SCENE_HDR_FORMAT,
        ));
        if allow_extract && (compare_active || debug_view.is_direct_only()) {
            graph.extract_texture(direct_hdr, EXTRACTION_DIRECT_HDR);
        }
        // ─── Pass 3F: Phase 5 Real-Time GPU 3D Fluid/Smoke Sim & MLS-MPM Particle Injection ─
        let sim_scalar_final_rg = if prep.sim_fluid_active || prep.sim_mpm_active {
            let vel_a_rg = graph.import_texture(
                "smolder_sim_vel_a",
                ExternalTexture::view_only(
                    &res.vol_sim.vel_a_view,
                    res.ids.vol_sim_vel_a,
                    SIM_GRID_DIM,
                    SIM_GRID_DIM,
                    wgpu::TextureFormat::Rgba16Float,
                ),
            );
            let vel_b_rg = graph.import_texture(
                "smolder_sim_vel_b",
                ExternalTexture::view_only(
                    &res.vol_sim.vel_b_view,
                    res.ids.vol_sim_vel_b,
                    SIM_GRID_DIM,
                    SIM_GRID_DIM,
                    wgpu::TextureFormat::Rgba16Float,
                ),
            );
            let scalar_a_rg = graph.import_texture(
                "smolder_sim_scalar_a",
                ExternalTexture::view_only(
                    &res.vol_sim.scalar_a_view,
                    res.ids.vol_sim_scalar_a,
                    SIM_GRID_DIM,
                    SIM_GRID_DIM,
                    wgpu::TextureFormat::Rgba16Float,
                ),
            );
            let scalar_b_rg = graph.import_texture(
                "smolder_sim_scalar_b",
                ExternalTexture::view_only(
                    &res.vol_sim.scalar_b_view,
                    res.ids.vol_sim_scalar_b,
                    SIM_GRID_DIM,
                    SIM_GRID_DIM,
                    wgpu::TextureFormat::Rgba16Float,
                ),
            );

            let (vel_in_rg, vel_out_rg, sc_in_rg, sc_out_rg) = if prep.sim_in_ping {
                (vel_b_rg, vel_a_rg, scalar_b_rg, scalar_a_rg)
            } else {
                (vel_a_rg, vel_b_rg, scalar_a_rg, scalar_b_rg)
            };

            if prep.sim_fluid_active {
                let needs_clear = prep.sim_needs_clear;
                graph.add_pass(
                    "volume_fluid_sim_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.storage_tex_write(vel_in_rg)
                            .storage_tex_write(vel_out_rg)
                            .storage_tex_write(sc_in_rg)
                            .storage_tex_write(sc_out_rg);
                    },
                    move |ctx| {
                        let mut make_bg = |vin: RgTextureId, sin: RgTextureId, vout: RgTextureId, sout: RgTextureId| {
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.vol_sim_slots_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.vol_sim_forces_buf, 0),
                                ctx.resources.tex_binding_key(vin),
                                ctx.resources.tex_binding_key(sin),
                                PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                ctx.resources.tex_binding_key(vout),
                                ctx.resources.tex_binding_key(sout),
                            ];
                            ctx.bind_cache.get_or_create(res.vol_fluid_layout_key, &keys, || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("vol_fluid_bg"),
                                    layout: &res.vol_fluid_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: res.vol_sim.slots_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: res.vol_sim.forces_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vin)) },
                                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(sin)) },
                                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vout)) },
                                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(sout)) },
                                    ],
                                })
                            })
                        };
                        let bg_fwd = make_bg(vel_in_rg, sc_in_rg, vel_out_rg, sc_out_rg);
                        let bg_rev = make_bg(vel_out_rg, sc_out_rg, vel_in_rg, sc_in_rg);
                        let bg_jac_to_out = make_bg(vel_in_rg, sc_in_rg, vel_out_rg, sc_out_rg);
                        let bg_jac_to_in = make_bg(vel_in_rg, sc_out_rg, vel_out_rg, sc_in_rg);
                        let wg_x = SIM_GRID_DIM / 4;
                        let wg_y = SIM_GRID_DIM / 4;
                        let wg_z = SIM_ATLAS_DEPTH / 4;

                        if needs_clear {
                            let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("vol_fluid_clear_in"),
                                timestamp_writes: None,
                            });
                            cp.set_pipeline(&res.vol_fluid_clear_pipeline);
                            cp.set_bind_group(0, bg_rev.as_ref(), &[]);
                            cp.dispatch_workgroups(wg_x, wg_y, wg_z);
                        }
                        // Stage 1: Emit + Buoyancy + Fuel + ForceFields + Vorticity
                        {
                            let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("vol_fluid_emit_forces"),
                                timestamp_writes: None,
                            });
                            cp.set_pipeline(&res.vol_fluid_emit_pipeline);
                            cp.set_bind_group(0, bg_fwd.as_ref(), &[]);
                            cp.dispatch_workgroups(wg_x, wg_y, wg_z);
                        }
                        // Stage 2: Divergence
                        {
                            let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("vol_fluid_divergence"),
                                timestamp_writes: None,
                            });
                            cp.set_pipeline(&res.vol_fluid_div_pipeline);
                            cp.set_bind_group(0, bg_rev.as_ref(), &[]);
                            cp.dispatch_workgroups(wg_x, wg_y, wg_z);
                        }
                        // Stage 3: 4 Jacobi Pressure Projection Iterations
                        for _ in 0..2 {
                            {
                                let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("vol_fluid_jacobi_a"),
                                    timestamp_writes: None,
                                });
                                cp.set_pipeline(&res.vol_fluid_jacobi_pipeline);
                                cp.set_bind_group(0, bg_jac_to_out.as_ref(), &[]);
                                cp.dispatch_workgroups(wg_x, wg_y, wg_z);
                            }
                            {
                                let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("vol_fluid_jacobi_b"),
                                    timestamp_writes: None,
                                });
                                cp.set_pipeline(&res.vol_fluid_jacobi_pipeline);
                                cp.set_bind_group(0, bg_jac_to_in.as_ref(), &[]);
                                cp.dispatch_workgroups(wg_x, wg_y, wg_z);
                            }
                        }
                        // Stage 4: Pressure Projection + Semi-Lagrangian Advection -> (vel_out, sc_out)
                        {
                            let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("vol_fluid_project_advect"),
                                timestamp_writes: None,
                            });
                            cp.set_pipeline(&res.vol_fluid_advect_pipeline);
                            cp.set_bind_group(0, bg_fwd.as_ref(), &[]);
                            cp.dispatch_workgroups(wg_x, wg_y, wg_z);
                        }
                    },
                );
            }

            if prep.sim_mpm_active && prep.splat_count > 0 {
                if let Some(imp) = imported {
                    let (mpm_sc_in, mpm_sc_out) = if prep.sim_after_fluid_ping {
                        (scalar_b_rg, scalar_a_rg)
                    } else {
                        (scalar_a_rg, scalar_b_rg)
                    };
                    let splat_count = prep.splat_count;
                    let clear_first = !prep.sim_fluid_active && prep.sim_needs_clear;
                    graph.add_pass(
                        "volume_mpm_inject_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.read_buf(imp.active_splats)
                                .sample_tex(mpm_sc_in)
                                .storage_tex_write(mpm_sc_out);
                            if clear_first {
                                pb.storage_tex_write(vel_out_rg);
                            }
                        },
                        move |ctx| {
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.vol_sim_slots_buf, 0),
                                ctx.resources.buf_binding_key(imp.active_splats),
                                PhysicalBindingKey::buffer(res.ids.vol_sim_mpm_accum_buf, 0),
                                ctx.resources.tex_binding_key(mpm_sc_in),
                                ctx.resources.tex_binding_key(mpm_sc_out),
                            ];
                            let bg = ctx.bind_cache.get_or_create(res.vol_mpm_layout_key, &keys, || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("vol_mpm_bg"),
                                    layout: &res.vol_mpm_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: res.vol_sim.slots_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: ctx.resources.buffer(imp.active_splats).as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: res.vol_sim.mpm_accum_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(mpm_sc_in)) },
                                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(mpm_sc_out)) },
                                    ],
                                })
                            });
                            {
                                let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("vol_mpm_clear"),
                                    timestamp_writes: None,
                                });
                                cp.set_pipeline(&res.vol_mpm_clear_pipeline);
                                cp.set_bind_group(0, bg.as_ref(), &[]);
                                cp.dispatch_workgroups((SIM_GRID_DIM * SIM_GRID_DIM * SIM_ATLAS_DEPTH).div_ceil(64), 1, 1);
                            }
                            {
                                let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("vol_mpm_splat"),
                                    timestamp_writes: None,
                                });
                                cp.set_pipeline(&res.vol_mpm_splat_pipeline);
                                cp.set_bind_group(0, bg.as_ref(), &[]);
                                cp.dispatch_workgroups(splat_count.div_ceil(256), 1, 1);
                            }
                            {
                                let mut cp = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("vol_mpm_resolve"),
                                    timestamp_writes: None,
                                });
                                cp.set_pipeline(&res.vol_mpm_resolve_pipeline);
                                cp.set_bind_group(0, bg.as_ref(), &[]);
                                cp.dispatch_workgroups(SIM_GRID_DIM / 4, SIM_GRID_DIM / 4, SIM_ATLAS_DEPTH / 4);
                            }
                        },
                    );
                }
            }

            Some(if prep.sim_final_ping { scalar_b_rg } else { scalar_a_rg })
        } else {
            None
        };

        // ─── Pass 3G: Phase 3 Smolder 4-Moment MBOIT Volumetric Shadow Map Atlas (Dirty-Cached) ─
        let vol_gen = vol_pool.generation;
        let vol_shadow_slots_rg = graph.import_buffer(
            "smolder_vol_shadow_slots_buf",
            &vol_pool.vol_shadow_slots_buf,
            res.ids.vol_shadow_slots_buf,
            vol_gen,
        );
        let vol_shadow_m0_rg = graph.import_texture(
            "smolder_vol_shadow_m0_atlas",
            ExternalTexture::view_only(
                &res.vol_shadow_m0_view,
                res.ids.vol_shadow_m0_tex,
                VOL_SHADOW_ATLAS_W,
                VOL_SHADOW_ATLAS_H,
                wgpu::TextureFormat::Rgba16Float,
            ),
        );
        let vol_shadow_m14_rg = graph.import_texture(
            "smolder_vol_shadow_m14_atlas",
            ExternalTexture::view_only(
                &res.vol_shadow_m14_view,
                res.ids.vol_shadow_m14_tex,
                VOL_SHADOW_ATLAS_W,
                VOL_SHADOW_ATLAS_H,
                wgpu::TextureFormat::Rgba16Float,
            ),
        );
        let (volumes_rg_opt, sparse_rg_opt) = if prep.volumes_active || prep.vol_shadows_dirty {
            (
                Some(graph.import_buffer(
                    "smolder_volumes_buf",
                    &vol_pool.volumes_buf,
                    res.ids.vol_volumes_buf,
                    vol_gen,
                )),
                Some(graph.import_buffer(
                    "smolder_sparse_u32_buf",
                    &vol_pool.sparse_u32_buf,
                    res.ids.vol_sparse_buf,
                    vol_gen,
                )),
            )
        } else {
            (None, None)
        };

        if prep.vol_shadows_dirty && prep.vol_shadow_slot_count > 0 {
            let volumes_rg = volumes_rg_opt.expect("volumes_rg imported when vol_shadows_dirty");
            let sparse_rg = sparse_rg_opt.expect("sparse_rg imported when vol_shadows_dirty");
            let slot_count = prep.vol_shadow_slot_count;
            let wg_xy = prep.vol_shadow_max_res.div_ceil(8).max(1);

            // Phase C: Optional Bidirectional Track B Volumetric Gaussian MBOIT Moment Rasterization!
            // Completely culled when `!prep.vol_splats_active` (zero cost on pure Smolder scenes!).
            let splat_shadow_rts = if prep.vol_splats_active && prep.splat_count > 0 {
                if let Some(imp) = imported {
                    let s_m14 = graph.create_texture(
                        RgTextureDesc::d2(
                            "vol_splat_shadow_m14",
                            VOL_SHADOW_ATLAS_W,
                            VOL_SHADOW_ATLAS_H,
                            wgpu::TextureFormat::Rgba16Float,
                        )
                        .with_usage(
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                        ),
                    );
                    let s_b0 = graph.create_texture(
                        RgTextureDesc::d2(
                            "vol_splat_shadow_b0",
                            VOL_SHADOW_ATLAS_W,
                            VOL_SHADOW_ATLAS_H,
                            wgpu::TextureFormat::Rg16Float,
                        )
                        .with_usage(
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                        ),
                    );
                    let s_zb = graph.create_texture(
                        RgTextureDesc::d2(
                            "vol_splat_shadow_zb",
                            VOL_SHADOW_ATLAS_W,
                            VOL_SHADOW_ATLAS_H,
                            wgpu::TextureFormat::Rg16Float,
                        )
                        .with_usage(
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                        ),
                    );
                    let rects = prep.vol_shadow_slot_rects.clone();
                    let splat_n = prep.splat_count;
                    graph.add_pass(
                        "vol_splat_shadow_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.read_buf(imp.active_splats)
                                .read_buf(imp.instances)
                                .read_buf(imp.splat_instance_ids)
                                .read_buf(materials_buf)
                                .read_buf(vol_shadow_slots_rg)
                                .color_target(s_m14)
                                .color_target(s_b0)
                                .color_target(s_zb);
                        },
                        move |ctx| {
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.vol_splat_shadow_buf, 0),
                                ctx.resources.buf_binding_key(imp.active_splats),
                                ctx.resources.buf_binding_key(imp.instances),
                                ctx.resources.buf_binding_key(imp.splat_instance_ids),
                                ctx.resources.buf_binding_key(materials_buf),
                                ctx.resources.buf_binding_key(vol_shadow_slots_rg),
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.vol_splat_shadow_layout_key,
                                &keys,
                                || {
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("vol_splat_shadow_bg"),
                                        layout: &res.vol_splat_shadow_bgl,
                                        entries: &[
                                            wgpu::BindGroupEntry {
                                                binding: 0,
                                                resource: wgpu::BindingResource::Buffer(
                                                    wgpu::BufferBinding {
                                                        buffer: &res.vol_splat_shadow_buf,
                                                        offset: 0,
                                                        size: std::num::NonZeroU64::new(
                                                            std::mem::size_of::<VolSplatShadowUniform>() as u64,
                                                        ),
                                                    },
                                                ),
                                            },
                                            wgpu::BindGroupEntry { binding: 1, resource: ctx.resources.buffer(imp.active_splats).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 2, resource: ctx.resources.buffer(imp.instances).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(imp.splat_instance_ids).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 4, resource: ctx.resources.buffer(materials_buf).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 5, resource: ctx.resources.buffer(vol_shadow_slots_rg).as_entire_binding() },
                                        ],
                                    })
                                },
                            );
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("vol_splat_shadow_pass"),
                                color_attachments: &[
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(s_m14),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(s_b0),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(s_zb),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            // Clear (min_z=1.0, 1-max_z=1.0) for hardware BlendOp::Min!
                                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                                r: 1.0,
                                                g: 1.0,
                                                b: 1.0,
                                                a: 1.0,
                                            }),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                ],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(&res.vol_splat_shadow_pipeline);
                            for (si, r) in rects.iter().enumerate().take(MAX_VOL_SHADOW_SLOTS) {
                                let dyn_off = (si as u32) * (SHADOW_UNIFORM_STRIDE as u32);
                                rpass.set_viewport(
                                    r[0] as f32,
                                    r[1] as f32,
                                    r[2] as f32,
                                    r[3] as f32,
                                    0.0,
                                    1.0,
                                );
                                rpass.set_scissor_rect(r[0], r[1], r[2], r[3]);
                                rpass.set_bind_group(0, bg.as_ref(), &[dyn_off]);
                                rpass.draw(0..6, 0..splat_n);
                            }
                        },
                    );
                    Some((s_m14, s_b0, s_zb))
                } else {
                    None
                }
            } else {
                None
            };

            graph.add_pass(
                "volume_shadow_gen_pass",
                RgPassFlags::NONE,
                |pb| {
                    pb.read_buf(volumes_rg)
                        .read_buf(sparse_rg)
                        .read_buf(vol_shadow_slots_rg)
                        .storage_tex_write(vol_shadow_m0_rg)
                        .storage_tex_write(vol_shadow_m14_rg);
                    if let Some(sim_rg) = sim_scalar_final_rg {
                        pb.sample_tex(sim_rg);
                    }
                    if let Some((s_m14, s_b0, s_zb)) = splat_shadow_rts {
                        pb.sample_tex(s_m14).sample_tex(s_b0).sample_tex(s_zb);
                    }
                },
                move |ctx| {
                    let sim_key = sim_scalar_final_rg
                        .map(|id| ctx.resources.tex_binding_key(id))
                        .unwrap_or_else(|| PhysicalBindingKey::texture(res.ids.vol_dummy_3d, 0));
                    let (sm14_key, sb0_key, szb_key) = match splat_shadow_rts {
                        Some((a, b, c)) => (
                            ctx.resources.tex_binding_key(a),
                            ctx.resources.tex_binding_key(b),
                            ctx.resources.tex_binding_key(c),
                        ),
                        None => (
                            PhysicalBindingKey::texture(res.ids.vol_dummy_rgba16f, 0),
                            PhysicalBindingKey::texture(res.ids.vol_dummy_rgba16f, 0),
                            PhysicalBindingKey::texture(res.ids.vol_dummy_rgba16f, 0),
                        ),
                    };
                    let keys = [
                        PhysicalBindingKey::buffer(res.ids.vol_pass_buf, 0),
                        ctx.resources.buf_binding_key(volumes_rg),
                        ctx.resources.buf_binding_key(sparse_rg),
                        ctx.resources.buf_binding_key(vol_shadow_slots_rg),
                        sim_key,
                        PhysicalBindingKey::sampler(res.ids.linear_sampler),
                        ctx.resources.tex_binding_key(vol_shadow_m0_rg),
                        ctx.resources.tex_binding_key(vol_shadow_m14_rg),
                        sm14_key,
                        sb0_key,
                        szb_key,
                    ];
                    let bg = ctx.bind_cache.get_or_create(
                        res.vol_shadow_gen_layout_key,
                        &keys,
                        || {
                            let sim_view = sim_scalar_final_rg
                                .map(|id| ctx.resources.texture_view(id))
                                .unwrap_or(&res.vol_dummy_3d_view);
                            let (sm14_v, sb0_v, szb_v) = match splat_shadow_rts {
                                Some((a, b, c)) => (
                                    ctx.resources.texture_view(a),
                                    ctx.resources.texture_view(b),
                                    ctx.resources.texture_view(c),
                                ),
                                None => (
                                    &res.vol_dummy_rgba16f_view,
                                    &res.vol_dummy_rgba16f_view,
                                    &res.vol_dummy_rgba16f_view,
                                ),
                            };
                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("vol_shadow_gen_bg"),
                                layout: &res.vol_shadow_gen_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: res.vol_pass_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: ctx.resources.buffer(volumes_rg).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: ctx.resources.buffer(sparse_rg).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(vol_shadow_slots_rg).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(sim_view) },
                                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m0_rg)) },
                                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m14_rg)) },
                                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(sm14_v) },
                                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(sb0_v) },
                                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(szb_v) },
                                ],
                            })
                        },
                    );
                    let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("volume_shadow_gen_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&res.vol_shadow_gen_pipeline);
                    cpass.set_bind_group(0, bg.as_ref(), &[]);
                    cpass.dispatch_workgroups(wg_xy, wg_xy, slot_count);
                },
            );
        }

        graph.add_pass(
            "deferred_pbr_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.read_buf(materials_buf)
                    .read_buf(cluster_counts)
                    .read_buf(cluster_indices)
                    .read_buf(vol_shadow_slots_rg)
                    .sample_tex(gbuf.albedo)
                    .sample_tex(gbuf.normal)
                    .sample_tex(gbuf.depth)
                    .sample_tex(gbuf.pbr)
                    .sample_tex(gbuf.mat_kind)
                    .sample_tex(dir_shadow_rg)
                    .sample_tex(local_shadow_rg)
                    .sample_tex(surfel_active_rg)
                    .sample_tex(vol_shadow_m0_rg)
                    .sample_tex(vol_shadow_m14_rg)
                    .color_target(direct_hdr);
            },
            move |ctx| {
                let keys = [
                    PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                    PhysicalBindingKey::buffer(main_style_id, 0),
                    PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                    ctx.resources.buf_binding_key(materials_buf),
                    PhysicalBindingKey::buffer(res.ids.lights_buf, 0),
                    PhysicalBindingKey::buffer(res.ids.shadow_slots_buf, 0),
                    ctx.resources.buf_binding_key(cluster_counts),
                    ctx.resources.buf_binding_key(cluster_indices),
                    ctx.resources.tex_binding_key(gbuf.albedo),
                    ctx.resources.tex_binding_key(gbuf.normal),
                    ctx.resources.tex_binding_key(gbuf.depth),
                    ctx.resources.tex_binding_key(gbuf.pbr),
                    ctx.resources.tex_binding_key(gbuf.mat_kind),
                    ctx.resources.tex_binding_key(dir_shadow_rg),
                    ctx.resources.tex_binding_key(local_shadow_rg),
                    PhysicalBindingKey::sampler(res.ids.shadow_cmp_sampler),
                    ctx.resources.tex_binding_key(surfel_active_rg),
                    PhysicalBindingKey::sampler(res.ids.linear_sampler),
                    PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                    dir_cookie_key,
                ];
                let bg = ctx.bind_cache.get_or_create(
                    res.deferred_pbr_layout_key,
                    &keys,
                    || {
                        make_deferred_pbr_bg(
                            ctx.device,
                            &res.deferred_pbr_bgl,
                            &res.cam_buf,
                            main_style_buf,
                            &res.lighting_buf,
                            ctx.resources.buffer(materials_buf),
                            &res.lights_buf,
                            &res.shadow_slots_buf,
                            ctx.resources.buffer(cluster_counts),
                            ctx.resources.buffer(cluster_indices),
                            ctx.resources.texture_view(gbuf.albedo),
                            ctx.resources.texture_view(gbuf.normal),
                            ctx.resources.texture_view(gbuf.depth),
                            ctx.resources.texture_view(gbuf.pbr),
                            ctx.resources.texture_view(gbuf.mat_kind),
                            ctx.resources.texture_view(dir_shadow_rg),
                            ctx.resources.texture_view(local_shadow_rg),
                            &res.shadow_cmp_sampler,
                            ctx.resources.texture_view(surfel_active_rg),
                            &res.linear_sampler,
                            &res.blue_noise_view,
                            dir_cookie_view,
                        )
                    },
                );
                let vol_keys = [
                    PhysicalBindingKey::buffer(res.ids.vol_pass_buf, 0),
                    ctx.resources.buf_binding_key(vol_shadow_slots_rg),
                    ctx.resources.tex_binding_key(vol_shadow_m0_rg),
                    ctx.resources.tex_binding_key(vol_shadow_m14_rg),
                ];
                let bg_vol = ctx.bind_cache.get_or_create(
                    res.deferred_pbr_vol_layout_key,
                    &vol_keys,
                    || {
                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("deferred_pbr_vol_bg"),
                            layout: &res.deferred_pbr_vol_bgl,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: res.vol_pass_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: ctx.resources.buffer(vol_shadow_slots_rg).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m0_rg)) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m14_rg)) },
                            ],
                        })
                    },
                );
                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("deferred_pbr_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ctx.resources.texture_view(direct_hdr),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: res.gpu_profiler.render_writes("deferred_pbr"),
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&res.deferred_pbr_pipeline);
                rpass.set_bind_group(0, bg.as_ref(), &[]);
                rpass.set_bind_group(1, bg_vol.as_ref(), &[]);
                rpass.draw(0..3, 0..1);
            },
        );

        if let Some((tex_surf, dyn_tex)) = tex_surf_ctx {
            Self::build_textured_surface_emissive_pass(
                res,
                dyn_tex,
                tex_surf,
                graph,
                gbuf,
                direct_hdr,
            );
        }

        // ─── Pass 4B: World-Space 3D Radiance Cascades (Sparse C0 + Dense C1..C3 + Far RC over Surfel VCT) ─
        if prep.run_world_rc {
            let rw = prep.render_w;
            let rh = prep.render_h;
            let far_rc_z_count = prep.far_rc_z_count;
            graph.add_pass(
                "world_rc_pass",
                RgPassFlags::NONE,
                |pb| {
                    pb.sample_tex(gbuf.depth)
                        .sample_tex(gbuf.normal)
                        .sample_tex(surfel_active_rg)
                        .storage_tex_write(wrc_c1_sh_active_rg);
                    if far_rc_z_count > 0 {
                        pb.storage_tex_write(wrc_far_sh_active_rg);
                    }
                },
                move |ctx| {
                    // 1. Clear C0 64^3 indirection & atomic counter
                    {
                        let mut cpass =
                            ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("world_rc_c0_clear"),
                                timestamp_writes: None,
                            });
                        cpass.set_pipeline(&res.world_rc.clear_pipeline);
                        cpass.set_bind_group(0, &res.world_rc.clear_bg, &[]);
                        cpass.dispatch_workgroups(
                            (WRC_C0_DIM * WRC_C0_DIM * WRC_C0_DIM).div_ceil(64),
                            1,
                            1,
                        );
                    }

                    // 2. Mark visible G-buffer C0 corner probes (lock-free 64^3 indirection)
                    {
                        let mark_keys = [
                            PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                            PhysicalBindingKey::buffer(res.world_rc.u_pids[0], 0),
                            ctx.resources.tex_binding_key(gbuf.depth),
                            ctx.resources.tex_binding_key(gbuf.normal),
                        ];
                        let mark_bg = ctx.bind_cache.get_or_create(
                            res.world_rc.mark_layout_key,
                            &mark_keys,
                            || {
                                make_wrc_mark_bg(
                                    ctx.device,
                                    &res.world_rc.mark_bgl,
                                    &res.cam_buf,
                                    &res.world_rc.u_bufs[0],
                                    ctx.resources.texture_view(gbuf.depth),
                                    ctx.resources.texture_view(gbuf.normal),
                                    &wrc_targets.c0_indirection_buf,
                                    &wrc_targets.c0_counter_buf,
                                    &wrc_targets.c0_probe_coords_buf,
                                )
                            },
                        );
                        let mut cpass =
                            ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("world_rc_c0_mark"),
                                timestamp_writes: res.gpu_profiler.compute_writes("world_rc_c0_mark"),
                            });
                        cpass.set_pipeline(&res.world_rc.mark_pipeline);
                        cpass.set_bind_group(0, mark_bg.as_ref(), &[]);
                        cpass.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
                    }

                    // 3. Prepare C0 indirect dispatch arguments
                    {
                        let mut cpass =
                            ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("world_rc_c0_prepare_indirect"),
                                timestamp_writes: None,
                            });
                        cpass.set_pipeline(&res.world_rc.prep_ind_pipeline);
                        cpass.set_bind_group(0, &res.world_rc.prep_ind_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }

                    // 4..6. Dense world cascades C3 -> C2 -> C1 (+ in-workgroup C1 Geomerics L1 SH bake)
                    for c in (1usize..=3usize).rev() {
                        let probe_dim = match c {
                            1 => WRC_C1_DIM,
                            2 => WRC_C2_DIM,
                            _ => WRC_C3_DIM,
                        };
                        let (upper_view, upper_pid, dst_view, dst_pid) = match c {
                            3 => (
                                &wrc_targets.black_dummy_3d_view,
                                wrc_targets.black_dummy_3d_pid,
                                &wrc_targets.c3_view,
                                wrc_targets.c3_pid,
                            ),
                            2 => (
                                &wrc_targets.c3_view,
                                wrc_targets.c3_pid,
                                &wrc_targets.c2_view,
                                wrc_targets.c2_pid,
                            ),
                            _ => (
                                &wrc_targets.c2_view,
                                wrc_targets.c2_pid,
                                &wrc_targets.c1_view,
                                wrc_targets.c1_pid,
                            ),
                        };
                        let dense_keys = [
                            PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                            PhysicalBindingKey::buffer(res.world_rc.u_pids[c], 0),
                            ctx.resources.tex_binding_key(surfel_active_rg),
                            PhysicalBindingKey::sampler(res.ids.linear_sampler),
                            PhysicalBindingKey::texture(upper_pid, 0),
                            PhysicalBindingKey::texture(dst_pid, 100),
                            PhysicalBindingKey::texture(wrc_c1_sh_active_pid, 100),
                        ];
                        let dense_bg = ctx.bind_cache.get_or_create(
                            res.world_rc.dense_layout_key,
                            &dense_keys,
                            || {
                                make_wrc_dense_bg(
                                    ctx.device,
                                    &res.world_rc.dense_bgl,
                                    &res.style_buf,
                                    &res.lighting_buf,
                                    &res.world_rc.u_bufs[c],
                                    ctx.resources.texture_view(surfel_active_rg),
                                    &res.linear_sampler,
                                    upper_view,
                                    dst_view,
                                    wrc_c1_sh_active_view,
                                )
                            },
                        );
                        let mut cpass =
                            ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("world_rc_dense_cascade"),
                                timestamp_writes: res.gpu_profiler.compute_writes(match c {
                                    3 => "world_rc_c3",
                                    2 => "world_rc_c2",
                                    _ => "world_rc_c1",
                                }),
                            });
                        cpass.set_pipeline(&res.world_rc.dense_pipeline);
                        cpass.set_bind_group(0, dense_bg.as_ref(), &[]);
                        cpass.dispatch_workgroups(16, 16, probe_dim);
                    }

                    // 7. Indirect C0 interval trace + C1 merge + Geomerics L1 SH bake
                    {
                        let c0_keys = [
                            PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                            PhysicalBindingKey::buffer(res.world_rc.u_pids[0], 0),
                            ctx.resources.tex_binding_key(surfel_active_rg),
                            PhysicalBindingKey::sampler(res.ids.linear_sampler),
                        ];
                        let c0_bg = ctx.bind_cache.get_or_create(
                            res.world_rc.c0_trace_layout_key,
                            &c0_keys,
                            || {
                                make_wrc_c0_trace_bg(
                                    ctx.device,
                                    &res.world_rc.c0_trace_bgl,
                                    &res.lighting_buf,
                                    &res.world_rc.u_bufs[0],
                                    ctx.resources.texture_view(surfel_active_rg),
                                    &res.linear_sampler,
                                    &wrc_targets.c1_view,
                                    &wrc_targets.c0_probe_coords_buf,
                                    &wrc_targets.c0_counter_buf,
                                    &wrc_targets.c0_sh_buf,
                                )
                            },
                        );
                        let mut cpass =
                            ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("world_rc_c0_trace_merge_bake"),
                                timestamp_writes: res.gpu_profiler.compute_writes("world_rc_c0_trace"),
                            });
                        cpass.set_pipeline(&res.world_rc.c0_trace_pipeline);
                        cpass.set_bind_group(0, c0_bg.as_ref(), &[]);
                        cpass.dispatch_workgroups_indirect(&wrc_targets.c0_indirect_buf, 0);
                    }

                    // 8. Low-frequency time-sliced full-scene Far World RC (16^3 x 8^2 -> Geomerics L1 SH)
                    if far_rc_z_count > 0 {
                        if far_rc_z_count < WRC_FAR_DIM {
                            ctx.encoder.copy_texture_to_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: wrc_far_sh_prev_tex,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: wrc_far_sh_curr_tex,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::Extent3d {
                                    width: WRC_FAR_DIM * 4,
                                    height: WRC_FAR_DIM,
                                    depth_or_array_layers: WRC_FAR_DIM,
                                },
                            );
                        }
                        let far_keys = [
                            PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                            PhysicalBindingKey::buffer(res.world_rc.u_pids[0], 0),
                            ctx.resources.tex_binding_key(surfel_active_rg),
                            PhysicalBindingKey::sampler(res.ids.linear_sampler),
                            PhysicalBindingKey::texture(wrc_far_sh_prev_pid, 0),
                            PhysicalBindingKey::texture(wrc_far_sh_curr_pid, 100),
                        ];
                        let far_bg = ctx.bind_cache.get_or_create(
                            res.world_rc.far_layout_key,
                            &far_keys,
                            || {
                                make_wrc_far_bg(
                                    ctx.device,
                                    &res.world_rc.far_bgl,
                                    &res.style_buf,
                                    &res.lighting_buf,
                                    &res.world_rc.u_bufs[0],
                                    ctx.resources.texture_view(surfel_active_rg),
                                    &res.linear_sampler,
                                    wrc_far_sh_prev_view,
                                    wrc_far_sh_curr_view,
                                )
                            },
                        );
                        let mut cpass =
                            ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("world_rc_far_update"),
                                timestamp_writes: res.gpu_profiler.compute_writes("world_rc_far"),
                            });
                        cpass.set_pipeline(&res.world_rc.far_pipeline);
                        cpass.set_bind_group(0, far_bg.as_ref(), &[]);
                        cpass.dispatch_workgroups(WRC_FAR_DIM, WRC_FAR_DIM, far_rc_z_count);
                    }
                },
            );
        }

        // ─── Pass 4C: Multi-Tier Indirect GI (Sky SH + Surfel Clipmap + World 3D RC) & Hi-Z SSR ─
        let scene_hdr = graph.create_texture(RgTextureDesc::d2(
            "scene_hdr",
            virtual_w,
            virtual_h,
            VirtualTargets::SCENE_HDR_FORMAT,
        ));
        let needs_scene_hdr_extract = compare_active
            || (!debug_view.is_gbuffer_only()
                && !debug_view.is_direct_only()
                && !debug_view.is_ao_only()
                && !debug_view.is_volume_debug());
        if allow_extract && !prep.volumes_active && needs_scene_hdr_extract {
            graph.extract_texture(scene_hdr, ExtractionSlot::SceneHdr);
        }
        graph.add_pass(
            "gi_ssr_composite_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.read_buf(materials_buf)
                    .sample_tex(direct_hdr)
                    .sample_tex(ao_bent)
                    .sample_tex(gbuf.albedo)
                    .sample_tex(gbuf.normal)
                    .sample_tex(gbuf.depth)
                    .sample_tex(gbuf.pbr)
                    .sample_tex(gbuf.mat_kind)
                    .sample_tex(hiz_depth)
                    .sample_tex(surfel_active_rg)
                    .sample_tex(wrc_c1_sh_active_rg)
                    .sample_tex(wrc_far_sh_active_rg)
                    .color_target(scene_hdr);
            },
            move |ctx| {
                let keys = [
                    PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                    PhysicalBindingKey::buffer(main_style_id, 0),
                    PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                    ctx.resources.buf_binding_key(materials_buf),
                    ctx.resources.tex_binding_key(direct_hdr),
                    ctx.resources.tex_binding_key(ao_bent),
                    ctx.resources.tex_binding_key(gbuf.albedo),
                    ctx.resources.tex_binding_key(gbuf.normal),
                    ctx.resources.tex_binding_key(gbuf.depth),
                    ctx.resources.tex_binding_key(gbuf.pbr),
                    ctx.resources.tex_binding_key(gbuf.mat_kind),
                    ctx.resources.tex_binding_key(hiz_depth),
                    ctx.resources.tex_binding_key(surfel_active_rg),
                    PhysicalBindingKey::sampler(res.ids.linear_sampler),
                    PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                    ctx.resources.tex_binding_key(wrc_c1_sh_active_rg),
                    PhysicalBindingKey::buffer(res.world_rc.u_pids[0], 0),
                    ctx.resources.tex_binding_key(wrc_far_sh_active_rg),
                ];
                let bg = ctx.bind_cache.get_or_create(
                    res.gi_ssr_layout_key,
                    &keys,
                    || {
                        make_gi_ssr_bg(
                            ctx.device,
                            &res.gi_ssr_bgl,
                            &res.cam_buf,
                            main_style_buf,
                            &res.lighting_buf,
                            ctx.resources.buffer(materials_buf),
                            ctx.resources.texture_view(direct_hdr),
                            ctx.resources.texture_view(ao_bent),
                            ctx.resources.texture_view(gbuf.albedo),
                            ctx.resources.texture_view(gbuf.normal),
                            ctx.resources.texture_view(gbuf.depth),
                            ctx.resources.texture_view(gbuf.pbr),
                            ctx.resources.texture_view(gbuf.mat_kind),
                            ctx.resources.texture_view(hiz_depth),
                            ctx.resources.texture_view(surfel_active_rg),
                            &res.linear_sampler,
                            &res.blue_noise_view,
                            ctx.resources.texture_view(wrc_c1_sh_active_rg),
                            &wrc_targets.c0_indirection_buf,
                            &wrc_targets.c0_sh_buf,
                            &res.world_rc.u_bufs[0],
                            ctx.resources.texture_view(wrc_far_sh_active_rg),
                        )
                    },
                );
                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("gi_ssr_composite_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ctx.resources.texture_view(scene_hdr),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: res.gpu_profiler.render_writes("gi_ssr_composite"),
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&res.gi_ssr_pipeline);
                rpass.set_bind_group(0, bg.as_ref(), &[]);
                rpass.draw(0..3, 0..1);
            },
        );

        // Optional Split-Screen diagnostic branch (runs ONLY in Split-Screen for sub-views that branch in lighting/GI shaders)
        let debug_branch_src = if prep.compare_mode == DebugCompareMode::SplitScreen
            && needs_custom_direct_branch(debug_view)
        {
            let split_direct = graph.create_texture(RgTextureDesc::d2(
                "split_debug_direct_hdr",
                virtual_w,
                virtual_h,
                VirtualTargets::SCENE_HDR_FORMAT,
            ));
            graph.add_pass(
                "deferred_pbr_split_debug_pass",
                RgPassFlags::NONE,
                |pb| {
                    pb.read_buf(materials_buf)
                        .read_buf(cluster_counts)
                        .read_buf(cluster_indices)
                        .read_buf(vol_shadow_slots_rg)
                        .sample_tex(gbuf.albedo)
                        .sample_tex(gbuf.normal)
                        .sample_tex(gbuf.depth)
                        .sample_tex(gbuf.pbr)
                        .sample_tex(gbuf.mat_kind)
                        .sample_tex(dir_shadow_rg)
                        .sample_tex(local_shadow_rg)
                        .sample_tex(surfel_active_rg)
                        .sample_tex(vol_shadow_m0_rg)
                        .sample_tex(vol_shadow_m14_rg)
                        .color_target(split_direct);
                },
                move |ctx| {
                    let keys = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                        ctx.resources.buf_binding_key(materials_buf),
                        PhysicalBindingKey::buffer(res.ids.lights_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.shadow_slots_buf, 0),
                        ctx.resources.buf_binding_key(cluster_counts),
                        ctx.resources.buf_binding_key(cluster_indices),
                        ctx.resources.tex_binding_key(gbuf.albedo),
                        ctx.resources.tex_binding_key(gbuf.normal),
                        ctx.resources.tex_binding_key(gbuf.depth),
                        ctx.resources.tex_binding_key(gbuf.pbr),
                        ctx.resources.tex_binding_key(gbuf.mat_kind),
                        ctx.resources.tex_binding_key(dir_shadow_rg),
                        ctx.resources.tex_binding_key(local_shadow_rg),
                        PhysicalBindingKey::sampler(res.ids.shadow_cmp_sampler),
                        ctx.resources.tex_binding_key(surfel_active_rg),
                        PhysicalBindingKey::sampler(res.ids.linear_sampler),
                        PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                        dir_cookie_key,
                    ];
                    let bg = ctx.bind_cache.get_or_create(
                        res.deferred_pbr_layout_key,
                        &keys,
                        || {
                            make_deferred_pbr_bg(
                                ctx.device,
                                &res.deferred_pbr_bgl,
                                &res.cam_buf,
                                &res.style_buf,
                                &res.lighting_buf,
                                ctx.resources.buffer(materials_buf),
                                &res.lights_buf,
                                &res.shadow_slots_buf,
                                ctx.resources.buffer(cluster_counts),
                                ctx.resources.buffer(cluster_indices),
                                ctx.resources.texture_view(gbuf.albedo),
                                ctx.resources.texture_view(gbuf.normal),
                                ctx.resources.texture_view(gbuf.depth),
                                ctx.resources.texture_view(gbuf.pbr),
                                ctx.resources.texture_view(gbuf.mat_kind),
                                ctx.resources.texture_view(dir_shadow_rg),
                                ctx.resources.texture_view(local_shadow_rg),
                                &res.shadow_cmp_sampler,
                                ctx.resources.texture_view(surfel_active_rg),
                                &res.linear_sampler,
                                &res.blue_noise_view,
                                dir_cookie_view,
                            )
                        },
                    );
                    let vol_keys = [
                        PhysicalBindingKey::buffer(res.ids.vol_pass_buf, 0),
                        ctx.resources.buf_binding_key(vol_shadow_slots_rg),
                        ctx.resources.tex_binding_key(vol_shadow_m0_rg),
                        ctx.resources.tex_binding_key(vol_shadow_m14_rg),
                    ];
                    let bg_vol = ctx.bind_cache.get_or_create(
                        res.deferred_pbr_vol_layout_key,
                        &vol_keys,
                        || {
                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("deferred_pbr_vol_bg"),
                                layout: &res.deferred_pbr_vol_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: res.vol_pass_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: ctx.resources.buffer(vol_shadow_slots_rg).as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m0_rg)) },
                                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m14_rg)) },
                                ],
                            })
                        },
                    );
                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("deferred_pbr_split_debug_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(split_direct),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rpass.set_pipeline(&res.deferred_pbr_pipeline);
                    rpass.set_bind_group(0, bg.as_ref(), &[]);
                    rpass.set_bind_group(1, bg_vol.as_ref(), &[]);
                    rpass.draw(0..3, 0..1);
                },
            );
            Some(split_direct)
        } else if prep.compare_mode == DebugCompareMode::SplitScreen
            && needs_custom_gi_branch(debug_view)
        {
            let split_gi = graph.create_texture(RgTextureDesc::d2(
                "split_debug_gi_hdr",
                virtual_w,
                virtual_h,
                VirtualTargets::SCENE_HDR_FORMAT,
            ));
            graph.add_pass(
                "gi_ssr_split_debug_pass",
                RgPassFlags::NONE,
                |pb| {
                    pb.read_buf(materials_buf)
                        .sample_tex(direct_hdr)
                        .sample_tex(ao_bent)
                        .sample_tex(gbuf.albedo)
                        .sample_tex(gbuf.normal)
                        .sample_tex(gbuf.depth)
                        .sample_tex(gbuf.pbr)
                        .sample_tex(gbuf.mat_kind)
                        .sample_tex(hiz_depth)
                        .sample_tex(surfel_active_rg)
                        .sample_tex(wrc_c1_sh_active_rg)
                        .sample_tex(wrc_far_sh_active_rg)
                        .color_target(split_gi);
                },
                move |ctx| {
                    let keys = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                        ctx.resources.buf_binding_key(materials_buf),
                        ctx.resources.tex_binding_key(direct_hdr),
                        ctx.resources.tex_binding_key(ao_bent),
                        ctx.resources.tex_binding_key(gbuf.albedo),
                        ctx.resources.tex_binding_key(gbuf.normal),
                        ctx.resources.tex_binding_key(gbuf.depth),
                        ctx.resources.tex_binding_key(gbuf.pbr),
                        ctx.resources.tex_binding_key(gbuf.mat_kind),
                        ctx.resources.tex_binding_key(hiz_depth),
                        ctx.resources.tex_binding_key(surfel_active_rg),
                        PhysicalBindingKey::sampler(res.ids.linear_sampler),
                        PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                        ctx.resources.tex_binding_key(wrc_c1_sh_active_rg),
                        PhysicalBindingKey::buffer(res.world_rc.u_pids[0], 0),
                        ctx.resources.tex_binding_key(wrc_far_sh_active_rg),
                    ];
                    let bg = ctx.bind_cache.get_or_create(
                        res.gi_ssr_layout_key,
                        &keys,
                        || {
                            make_gi_ssr_bg(
                                ctx.device,
                                &res.gi_ssr_bgl,
                                &res.cam_buf,
                                &res.style_buf,
                                &res.lighting_buf,
                                ctx.resources.buffer(materials_buf),
                                ctx.resources.texture_view(direct_hdr),
                                ctx.resources.texture_view(ao_bent),
                                ctx.resources.texture_view(gbuf.albedo),
                                ctx.resources.texture_view(gbuf.normal),
                                ctx.resources.texture_view(gbuf.depth),
                                ctx.resources.texture_view(gbuf.pbr),
                                ctx.resources.texture_view(gbuf.mat_kind),
                                ctx.resources.texture_view(hiz_depth),
                                ctx.resources.texture_view(surfel_active_rg),
                                &res.linear_sampler,
                                &res.blue_noise_view,
                                ctx.resources.texture_view(wrc_c1_sh_active_rg),
                                &wrc_targets.c0_indirection_buf,
                                &wrc_targets.c0_sh_buf,
                                &res.world_rc.u_bufs[0],
                                ctx.resources.texture_view(wrc_far_sh_active_rg),
                            )
                        },
                    );
                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("gi_ssr_split_debug_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(split_gi),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rpass.set_pipeline(&res.gi_ssr_pipeline);
                    rpass.set_bind_group(0, bg.as_ref(), &[]);
                    rpass.draw(0..3, 0..1);
                },
            );
            Some(split_gi)
        } else {
            None
        };

        // ─── Pass 4C/4D: Smolder Volume Segment Culling + Phase 4 Froxel VolFog + Adaptive Raymarch ─
        let (final_scene_hdr, vol_debug_out, volfog_integrated_rg) =
            if prep.volumes_active {
            let volfog_integrated_rg = if prep.fog_active {
                let volfog_scatter_rg = graph.import_texture(
                    "volfog_scatter_3d",
                    ExternalTexture::view_only(
                        &res.volfog_scatter_3d_view,
                        res.ids.volfog_scatter_3d,
                        VOLFOG_W,
                        VOLFOG_H,
                        wgpu::TextureFormat::Rgba16Float,
                    ),
                );
                let volfog_integ_rg = graph.import_texture(
                    "volfog_integrated_3d",
                    ExternalTexture::view_only(
                        &res.volfog_integrated_3d_view,
                        res.ids.volfog_integrated_3d,
                        VOLFOG_W,
                        VOLFOG_H,
                        wgpu::TextureFormat::Rgba16Float,
                    ),
                );
                // Pass 4C-FogA: 80x45x64 Froxel Fog Density + Direct/VolShadow/SurfelGI Injection
                graph.add_pass(
                    "volfog_inject_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.read_buf(cluster_counts)
                            .read_buf(cluster_indices)
                            .read_buf(vol_shadow_slots_rg)
                            .sample_tex(dir_shadow_rg)
                            .sample_tex(surfel_active_rg)
                            .sample_tex(vol_shadow_m0_rg)
                            .sample_tex(vol_shadow_m14_rg)
                            .sample_tex(wrc_c1_sh_active_rg)
                            .sample_tex(wrc_far_sh_active_rg)
                            .storage_tex_write(volfog_scatter_rg);
                    },
                    move |ctx| {
                        let keys0 = [
                            PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.volfog_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.vol_pass_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.lights_buf, 0),
                            ctx.resources.buf_binding_key(cluster_counts),
                            ctx.resources.buf_binding_key(cluster_indices),
                            ctx.resources.buf_binding_key(vol_shadow_slots_rg),
                            PhysicalBindingKey::buffer(res.world_rc.u_pids[0], 0),
                        ];
                        let bg0 = ctx.bind_cache.get_or_create(
                            res.volfog_inject_layout0_key,
                            &keys0,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("volfog_inject_bg0"),
                                    layout: &res.volfog_inject_bgl0,
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: res.volfog_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: res.lighting_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 3, resource: res.vol_pass_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 4, resource: res.lights_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 5, resource: ctx.resources.buffer(cluster_counts).as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 6, resource: ctx.resources.buffer(cluster_indices).as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 7, resource: ctx.resources.buffer(vol_shadow_slots_rg).as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 8, resource: res.world_rc.u_bufs[0].as_entire_binding() },
                                    ],
                                })
                            },
                        );
                        let keys1 = [
                            ctx.resources.tex_binding_key(dir_shadow_rg),
                            PhysicalBindingKey::sampler(res.ids.shadow_cmp_sampler),
                            ctx.resources.tex_binding_key(surfel_active_rg),
                            ctx.resources.tex_binding_key(vol_shadow_m0_rg),
                            ctx.resources.tex_binding_key(vol_shadow_m14_rg),
                            PhysicalBindingKey::sampler(res.ids.linear_sampler),
                            ctx.resources.tex_binding_key(volfog_scatter_rg),
                            dir_cookie_key,
                            ctx.resources.tex_binding_key(wrc_c1_sh_active_rg),
                            ctx.resources.tex_binding_key(wrc_far_sh_active_rg),
                        ];
                        let bg1 = ctx.bind_cache.get_or_create(
                            res.volfog_inject_layout1_key,
                            &keys1,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("volfog_inject_bg1"),
                                    layout: &res.volfog_inject_bgl1,
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(dir_shadow_rg)) },
                                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&res.shadow_cmp_sampler) },
                                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(surfel_active_rg)) },
                                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m0_rg)) },
                                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m14_rg)) },
                                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(volfog_scatter_rg)) },
                                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(dir_cookie_view) },
                                        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(wrc_c1_sh_active_rg)) },
                                        wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(wrc_far_sh_active_rg)) },
                                    ],
                                })
                            },
                        );
                        let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("volfog_inject_pass"),
                            timestamp_writes: res.gpu_profiler.compute_writes("volfog_inject"),
                        });
                        cpass.set_pipeline(&res.volfog_inject_pipeline);
                        cpass.set_bind_group(0, bg0.as_ref(), &[]);
                        cpass.set_bind_group(1, bg1.as_ref(), &[]);
                        cpass.dispatch_workgroups(
                            VOLFOG_W.div_ceil(8),
                            VOLFOG_H.div_ceil(8),
                            VOLFOG_D.div_ceil(4),
                        );
                    },
                );

                // Pass 4C-FogB: Front-to-Back 64-Slice Analytical Integration
                graph.add_pass(
                    "volfog_integrate_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.sample_tex(volfog_scatter_rg)
                            .storage_tex_write(volfog_integ_rg);
                    },
                    move |ctx| {
                        let keys = [
                            PhysicalBindingKey::buffer(res.ids.volfog_buf, 0),
                            ctx.resources.tex_binding_key(volfog_scatter_rg),
                            ctx.resources.tex_binding_key(volfog_integ_rg),
                        ];
                        let bg = ctx.bind_cache.get_or_create(
                            res.volfog_integrate_layout_key,
                            &keys,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("volfog_integrate_bg"),
                                    layout: &res.volfog_integrate_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: res.volfog_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(volfog_scatter_rg)) },
                                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(volfog_integ_rg)) },
                                    ],
                                })
                            },
                        );
                        let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("volfog_integrate_pass"),
                            timestamp_writes: res.gpu_profiler.compute_writes("volfog_integrate"),
                        });
                        cpass.set_pipeline(&res.volfog_integrate_pipeline);
                        cpass.set_bind_group(0, bg.as_ref(), &[]);
                        cpass.dispatch_workgroups(VOLFOG_W.div_ceil(8), VOLFOG_H.div_ceil(8), 1);
                    },
                );
                Some(volfog_integ_rg)
            } else {
                None
            };
            let tiles_x = virtual_w.div_ceil(VOL_TILE_SIZE).max(1);
            let tiles_y = virtual_h.div_ceil(VOL_TILE_SIZE).max(1);
            let tile_count = (tiles_x * tiles_y) as u64;
            let tile_seg_buf = graph.create_buffer(RgBufferDesc::new(
                "smolder_tile_segments",
                tile_count * std::mem::size_of::<TileSegmentGpu>() as u64,
            ));

            let volumes_rg = volumes_rg_opt.expect("volumes_rg imported when volumes_active");
            let sparse_rg = sparse_rg_opt.expect("sparse_rg imported when volumes_active");

            // Pass 4C: 8x8 Workgroup Segment Culling
            graph.add_pass(
                "volume_cull_segments_pass",
                RgPassFlags::NONE,
                |pb| {
                    pb.read_buf(volumes_rg)
                        .read_buf(sparse_rg)
                        .sample_tex(gbuf.depth)
                        .write_buf(tile_seg_buf);
                },
                move |ctx| {
                    let keys = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.vol_pass_buf, 0),
                        ctx.resources.buf_binding_key(volumes_rg),
                        ctx.resources.buf_binding_key(sparse_rg),
                        ctx.resources.buf_binding_key(tile_seg_buf),
                        ctx.resources.tex_binding_key(gbuf.depth),
                    ];
                    let bg = ctx.bind_cache.get_or_create(res.vol_cull_layout_key, &keys, || {
                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("vol_cull_bg"),
                            layout: &res.vol_cull_bgl,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: res.vol_pass_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: ctx.resources.buffer(volumes_rg).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(sparse_rg).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: ctx.resources.buffer(tile_seg_buf).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                            ],
                        })
                    });
                    let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("volume_cull_segments_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&res.vol_cull_pipeline);
                    cpass.set_bind_group(0, bg.as_ref(), &[]);
                    cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
                },
            );

            // Pass 4D: 8x8 Workgroup Adaptive Sampling Groups Raymarch -> (vol_scene_hdr, vol_debug)
            let vol_scene_hdr = graph.create_texture(
                RgTextureDesc::d2(
                    "vol_scene_hdr",
                    virtual_w,
                    virtual_h,
                    VirtualTargets::SCENE_HDR_FORMAT,
                )
                .with_usage(
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
            );
            let vol_debug_tex = graph.create_texture(
                RgTextureDesc::d2(
                    "vol_debug_hdr",
                    virtual_w,
                    virtual_h,
                    VirtualTargets::SCENE_HDR_FORMAT,
                )
                .with_usage(
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
            );
            if allow_extract && needs_scene_hdr_extract {
                graph.extract_texture(vol_scene_hdr, ExtractionSlot::SceneHdr);
            }
            if allow_extract
                && matches!(
                    debug_view,
                    DebugView::VolumeSegments
                        | DebugView::VolumeShadows
                        | DebugView::VolumeAdaptiveGroups
                        | DebugView::VolumeDensity
                )
            {
                graph.extract_texture(vol_debug_tex, EXTRACTION_VOL_DEBUG);
            }

            graph.add_pass(
                "volume_raymarch_pass",
                RgPassFlags::NONE,
                |pb| {
                    pb.read_buf(volumes_rg)
                        .read_buf(tile_seg_buf)
                        .read_buf(sparse_rg)
                        .read_buf(cluster_counts)
                        .read_buf(cluster_indices)
                        .read_buf(vol_shadow_slots_rg)
                        .sample_tex(scene_hdr)
                        .sample_tex(gbuf.depth)
                        .sample_tex(surfel_active_rg)
                        .sample_tex(vol_shadow_m0_rg)
                        .sample_tex(vol_shadow_m14_rg)
                        .storage_tex_write(vol_scene_hdr)
                        .storage_tex_write(vol_debug_tex);
                    if let Some(fog_rg) = volfog_integrated_rg {
                        pb.sample_tex(fog_rg);
                    }
                    if let Some(sim_rg) = sim_scalar_final_rg {
                        pb.sample_tex(sim_rg);
                    }
                },
                move |ctx| {
                    let keys0 = [
                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.vol_pass_buf, 0),
                        PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                        ctx.resources.buf_binding_key(volumes_rg),
                        ctx.resources.buf_binding_key(tile_seg_buf),
                        ctx.resources.buf_binding_key(sparse_rg),
                        PhysicalBindingKey::buffer(res.ids.lights_buf, 0),
                        ctx.resources.buf_binding_key(cluster_counts),
                        ctx.resources.buf_binding_key(cluster_indices),
                        ctx.resources.buf_binding_key(vol_shadow_slots_rg),
                    ];
                    let bg0 = ctx.bind_cache.get_or_create(res.vol_raymarch_layout0_key, &keys0, || {
                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("vol_raymarch_bg0"),
                            layout: &res.vol_raymarch_bgl0,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: res.vol_pass_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: res.lighting_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(volumes_rg).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: ctx.resources.buffer(tile_seg_buf).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: ctx.resources.buffer(sparse_rg).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: res.lights_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: ctx.resources.buffer(cluster_counts).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 8, resource: ctx.resources.buffer(cluster_indices).as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 9, resource: ctx.resources.buffer(vol_shadow_slots_rg).as_entire_binding() },
                            ],
                        })
                    });
                    let fog_key = volfog_integrated_rg
                        .map(|id| ctx.resources.tex_binding_key(id))
                        .unwrap_or_else(|| PhysicalBindingKey::texture(res.ids.vol_dummy_3d, 0));
                    let sim_key = sim_scalar_final_rg
                        .map(|id| ctx.resources.tex_binding_key(id))
                        .unwrap_or_else(|| PhysicalBindingKey::texture(res.ids.vol_dummy_3d, 0));
                    let keys1 = [
                        ctx.resources.tex_binding_key(scene_hdr),
                        ctx.resources.tex_binding_key(gbuf.depth),
                        ctx.resources.tex_binding_key(surfel_active_rg),
                        PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                        PhysicalBindingKey::sampler(res.ids.linear_sampler),
                        ctx.resources.tex_binding_key(vol_shadow_m0_rg),
                        ctx.resources.tex_binding_key(vol_shadow_m14_rg),
                        fog_key,
                        sim_key,
                        ctx.resources.tex_binding_key(vol_scene_hdr),
                        ctx.resources.tex_binding_key(vol_debug_tex),
                    ];
                    let bg1 = ctx.bind_cache.get_or_create(res.vol_raymarch_layout1_key, &keys1, || {
                        let fog_view = volfog_integrated_rg
                            .map(|id| ctx.resources.texture_view(id))
                            .unwrap_or(&res.vol_dummy_3d_view);
                        let sim_view = sim_scalar_final_rg
                            .map(|id| ctx.resources.texture_view(id))
                            .unwrap_or(&res.vol_dummy_3d_view);
                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("vol_raymarch_bg1"),
                            layout: &res.vol_raymarch_bgl1,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(scene_hdr)) },
                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(surfel_active_rg)) },
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&res.blue_noise_view) },
                                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m0_rg)) },
                                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m14_rg)) },
                                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(fog_view) },
                                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(sim_view) },
                                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_scene_hdr)) },
                                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_debug_tex)) },
                            ],
                        })
                    });
                    let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("volume_raymarch_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&res.vol_raymarch_pipeline);
                    cpass.set_bind_group(0, bg0.as_ref(), &[]);
                    cpass.set_bind_group(1, bg1.as_ref(), &[]);
                    cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
                },
            );
            (vol_scene_hdr, Some(vol_debug_tex), volfog_integrated_rg)
        } else {
            (scene_hdr, None, None)
        };

        // ─── Track B: Native Volumetric Gaussian Pipeline (Vol3DGS + StochasticSplats + Dual-Track Fusion) ─
        let (final_scene_hdr, vol_debug_out) =
            if prep.vol_splats_active && prep.splat_count > 0 {
                if let Some(imp) = imported {
                    let splat_n = prep.splat_count;
                    let cpu_counts = prep.cpu_draw_count;
                    let blend_mode = prep.vol_splat_blend;
                    let tiles_x = virtual_w.div_ceil(8).max(1);
                    let tiles_y = virtual_h.div_ceil(8).max(1);

                    // Pass B1: Per-Splat Compute Shading (in-place update of `projected[splat_idx]`)
                    graph.add_pass(
                        "vol_splat_shade_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.read_write_buf(imp.projected)
                                .read_buf(imp.sort_vals)
                                .read_buf(imp.draw_indirect)
                                .read_buf(materials_buf)
                                .read_buf(cluster_counts)
                                .read_buf(cluster_indices)
                                .read_buf(vol_shadow_slots_rg)
                                .sample_tex(surfel_active_rg)
                                .sample_tex(vol_shadow_m0_rg)
                                .sample_tex(vol_shadow_m14_rg)
                                .sample_tex(dir_shadow_rg);
                            if let Some(fog_rg) = volfog_integrated_rg {
                                pb.sample_tex(fog_rg);
                            }
                        },
                        move |ctx| {
                            let keys0 = [
                                PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.vol_pass_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.vol_splat_buf, 0),
                                ctx.resources.buf_binding_key(imp.projected),
                                ctx.resources.buf_binding_key(imp.sort_vals),
                                ctx.resources.buf_binding_key(imp.draw_indirect),
                                ctx.resources.buf_binding_key(materials_buf),
                                PhysicalBindingKey::buffer(res.ids.lights_buf, 0),
                                ctx.resources.buf_binding_key(cluster_counts),
                                ctx.resources.buf_binding_key(cluster_indices),
                                ctx.resources.buf_binding_key(vol_shadow_slots_rg),
                            ];
                            let bg0 = ctx.bind_cache.get_or_create(
                                res.vol_splat_shade_layout0_key,
                                &keys0,
                                || {
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("vol_splat_shade_bg0"),
                                        layout: &res.vol_splat_shade_bgl0,
                                        entries: &[
                                            wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 1, resource: res.lighting_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 2, resource: res.vol_pass_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 3, resource: res.vol_splat_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 4, resource: ctx.resources.buffer(imp.projected).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 5, resource: ctx.resources.buffer(imp.sort_vals).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 6, resource: ctx.resources.buffer(imp.draw_indirect).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 7, resource: ctx.resources.buffer(materials_buf).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 8, resource: res.lights_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 9, resource: ctx.resources.buffer(cluster_counts).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 10, resource: ctx.resources.buffer(cluster_indices).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 11, resource: ctx.resources.buffer(vol_shadow_slots_rg).as_entire_binding() },
                                        ],
                                    })
                                },
                            );
                            let fog_key = volfog_integrated_rg
                                .map(|id| ctx.resources.tex_binding_key(id))
                                .unwrap_or_else(|| PhysicalBindingKey::texture(res.ids.vol_dummy_3d, 0));
                            let keys1 = [
                                ctx.resources.tex_binding_key(surfel_active_rg),
                                ctx.resources.tex_binding_key(vol_shadow_m0_rg),
                                ctx.resources.tex_binding_key(vol_shadow_m14_rg),
                                fog_key,
                                ctx.resources.tex_binding_key(dir_shadow_rg),
                                PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                PhysicalBindingKey::sampler(res.ids.shadow_cmp_sampler),
                            ];
                            let bg1 = ctx.bind_cache.get_or_create(
                                res.vol_splat_shade_layout1_key,
                                &keys1,
                                || {
                                    let fog_view = volfog_integrated_rg
                                        .map(|id| ctx.resources.texture_view(id))
                                        .unwrap_or(&res.vol_dummy_3d_view);
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("vol_splat_shade_bg1"),
                                        layout: &res.vol_splat_shade_bgl1,
                                        entries: &[
                                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(surfel_active_rg)) },
                                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m0_rg)) },
                                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_shadow_m14_rg)) },
                                            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(fog_view) },
                                            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(dir_shadow_rg)) },
                                            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&res.shadow_cmp_sampler) },
                                        ],
                                    })
                                },
                            );
                            let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("vol_splat_shade_pass"),
                                timestamp_writes: None,
                            });
                            cpass.set_pipeline(&res.vol_splat_shade_pipeline);
                            cpass.set_bind_group(0, bg0.as_ref(), &[]);
                            cpass.set_bind_group(1, bg1.as_ref(), &[]);
                            cpass.dispatch_workgroups(splat_n.div_ceil(256).max(1), 1, 1);
                        },
                    );

                    // Pass B2: Rasterize Volumetric Gaussian Splats (SortedAlpha Vol3DGS OR StochasticSplats Blue-Noise)
                    let vol_splat_hdr = if blend_mode == VolSplatBlendMode::SortedAlpha {
                        let out_hdr = graph.create_texture(
                            RgTextureDesc::d2(
                                "vol_splat_hdr",
                                virtual_w,
                                virtual_h,
                                VirtualTargets::SCENE_HDR_FORMAT,
                            )
                            .with_usage(
                                wgpu::TextureUsages::RENDER_ATTACHMENT
                                    | wgpu::TextureUsages::TEXTURE_BINDING,
                            ),
                        );
                        graph.add_pass(
                            "vol_splat_raster_pass",
                            RgPassFlags::NONE,
                            |pb| {
                                pb.read_buf(imp.projected)
                                    .read_buf(imp.sort_vals)
                                    .sample_tex(gbuf.depth)
                                    .color_target(out_hdr);
                                if cpu_counts.is_none() {
                                    pb.indirect_buf(imp.draw_indirect);
                                }
                            },
                            move |ctx| {
                                let keys = [
                                    PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                    PhysicalBindingKey::buffer(res.ids.vol_splat_buf, 0),
                                    ctx.resources.buf_binding_key(imp.projected),
                                    ctx.resources.buf_binding_key(imp.sort_vals),
                                    ctx.resources.tex_binding_key(gbuf.depth),
                                ];
                                let bg = ctx.bind_cache.get_or_create(
                                    res.vol_splat_raster_layout_key,
                                    &keys,
                                    || {
                                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: Some("vol_splat_raster_bg"),
                                            layout: &res.vol_splat_raster_bgl,
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: res.vol_splat_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 2, resource: ctx.resources.buffer(imp.projected).as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(imp.sort_vals).as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                            ],
                                        })
                                    },
                                );
                                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("vol_splat_raster_pass"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(out_hdr),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            // Clear rgb=0 (in-scatter), a=1 (transmittance T=1.0)
                                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                                r: 0.0,
                                                g: 0.0,
                                                b: 0.0,
                                                a: 1.0,
                                            }),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                                rpass.set_pipeline(&res.vol_splat_raster_pipeline);
                                rpass.set_bind_group(0, bg.as_ref(), &[]);
                                match cpu_counts {
                                    Some((op_n, vol_n)) => {
                                        if vol_n > 0 {
                                            rpass.draw(0..6, op_n..(op_n + vol_n));
                                        }
                                    }
                                    None => rpass.draw_indirect(
                                        ctx.resources.buffer(imp.draw_indirect),
                                        16,
                                    ),
                                }
                            },
                        );
                        out_hdr
                    } else {
                        let scale = if blend_mode == VolSplatBlendMode::Stochastic4Spp {
                            2u32
                        } else {
                            1u32
                        };
                        let sw = virtual_w * scale;
                        let sh = virtual_h * scale;
                        let stoch_color = graph.create_texture(
                            RgTextureDesc::d2(
                                "vol_splat_stoch_color",
                                sw,
                                sh,
                                VirtualTargets::SCENE_HDR_FORMAT,
                            )
                            .with_usage(
                                wgpu::TextureUsages::RENDER_ATTACHMENT
                                    | wgpu::TextureUsages::TEXTURE_BINDING,
                            ),
                        );
                        let stoch_depth = graph.create_texture(
                            RgTextureDesc::d2(
                                "vol_splat_stoch_depth",
                                sw,
                                sh,
                                wgpu::TextureFormat::Depth32Float,
                            )
                            .with_usage(wgpu::TextureUsages::RENDER_ATTACHMENT),
                        );
                        graph.add_pass(
                            "vol_splat_stochastic_pass",
                            RgPassFlags::NONE,
                            |pb| {
                                pb.read_buf(imp.projected)
                                    .read_buf(imp.sort_vals)
                                    .sample_tex(gbuf.depth)
                                    .color_target(stoch_color)
                                    .depth_target(stoch_depth);
                                if cpu_counts.is_none() {
                                    pb.indirect_buf(imp.draw_indirect);
                                }
                            },
                            move |ctx| {
                                let keys = [
                                    PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                    PhysicalBindingKey::buffer(res.ids.vol_splat_buf, 0),
                                    ctx.resources.buf_binding_key(imp.projected),
                                    ctx.resources.buf_binding_key(imp.sort_vals),
                                    ctx.resources.tex_binding_key(gbuf.depth),
                                    PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                                ];
                                let bg = ctx.bind_cache.get_or_create(
                                    res.vol_splat_stoch_layout_key,
                                    &keys,
                                    || {
                                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: Some("vol_splat_stoch_bg"),
                                            layout: &res.vol_splat_stoch_bgl,
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: res.vol_splat_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 2, resource: ctx.resources.buffer(imp.projected).as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(imp.sort_vals).as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&res.blue_noise_view) },
                                            ],
                                        })
                                    },
                                );
                                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("vol_splat_stochastic_pass"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(stoch_color),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                        view: ctx.resources.texture_view(stoch_depth),
                                        depth_ops: Some(wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(1.0),
                                            store: wgpu::StoreOp::Discard,
                                        }),
                                        stencil_ops: None,
                                    }),
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                                rpass.set_pipeline(&res.vol_splat_stoch_pipeline);
                                rpass.set_bind_group(0, bg.as_ref(), &[]);
                                match cpu_counts {
                                    Some((op_n, vol_n)) => {
                                        if vol_n > 0 {
                                            rpass.draw(0..6, op_n..(op_n + vol_n));
                                        }
                                    }
                                    None => rpass.draw_indirect(
                                        ctx.resources.buffer(imp.draw_indirect),
                                        16,
                                    ),
                                }
                            },
                        );

                        let resolved_hdr = graph.create_texture(
                            RgTextureDesc::d2(
                                "vol_splat_stoch_resolved",
                                virtual_w,
                                virtual_h,
                                VirtualTargets::SCENE_HDR_FORMAT,
                            )
                            .with_usage(
                                wgpu::TextureUsages::STORAGE_BINDING
                                    | wgpu::TextureUsages::TEXTURE_BINDING,
                            ),
                        );
                        graph.add_pass(
                            "vol_splat_stoch_resolve_pass",
                            RgPassFlags::NONE,
                            |pb| {
                                pb.sample_tex(stoch_color).storage_tex_write(resolved_hdr);
                            },
                            move |ctx| {
                                let keys = [
                                    PhysicalBindingKey::buffer(res.ids.vol_splat_buf, 0),
                                    ctx.resources.tex_binding_key(stoch_color),
                                    ctx.resources.tex_binding_key(resolved_hdr),
                                ];
                                let bg = ctx.bind_cache.get_or_create(
                                    res.vol_stoch_resolve_layout_key,
                                    &keys,
                                    || {
                                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: Some("vol_stoch_resolve_bg"),
                                            layout: &res.vol_stoch_resolve_bgl,
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: res.vol_splat_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(stoch_color)) },
                                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(resolved_hdr)) },
                                            ],
                                        })
                                    },
                                );
                                let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("vol_splat_stoch_resolve_pass"),
                                    timestamp_writes: None,
                                });
                                cpass.set_pipeline(&res.vol_splat_stoch_resolve_pipeline);
                                cpass.set_bind_group(0, bg.as_ref(), &[]);
                                cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
                            },
                        );
                        resolved_hdr
                    };

                    // Pass B3: Dual-Track Fusion (combines Track B `vol_splat_hdr` directly into `final_scene_hdr`)
                    let dual_scene_hdr = graph.create_texture(
                        RgTextureDesc::d2(
                            "dual_vol_scene_hdr",
                            virtual_w,
                            virtual_h,
                            VirtualTargets::SCENE_HDR_FORMAT,
                        )
                        .with_usage(
                            wgpu::TextureUsages::STORAGE_BINDING
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                        ),
                    );
                    let dual_vol_debug = graph.create_texture(
                        RgTextureDesc::d2(
                            "dual_vol_debug_hdr",
                            virtual_w,
                            virtual_h,
                            VirtualTargets::SCENE_HDR_FORMAT,
                        )
                        .with_usage(
                            wgpu::TextureUsages::STORAGE_BINDING
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                        ),
                    );
                    if allow_extract && needs_scene_hdr_extract {
                        graph.extract_texture(dual_scene_hdr, ExtractionSlot::SceneHdr);
                    }
                    if allow_extract
                        && matches!(
                            debug_view,
                            DebugView::VolSplatTransmittance | DebugView::VolSplatOverdraw
                        )
                    {
                        graph.extract_texture(dual_vol_debug, EXTRACTION_VOL_DEBUG);
                    }
                    let prev_scene = final_scene_hdr;
                    graph.add_pass(
                        "vol_dual_composite_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.sample_tex(prev_scene)
                                .sample_tex(vol_splat_hdr)
                                .storage_tex_write(dual_scene_hdr)
                                .storage_tex_write(dual_vol_debug);
                        },
                        move |ctx| {
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.vol_splat_buf, 0),
                                ctx.resources.tex_binding_key(prev_scene),
                                ctx.resources.tex_binding_key(vol_splat_hdr),
                                ctx.resources.tex_binding_key(dual_scene_hdr),
                                ctx.resources.tex_binding_key(dual_vol_debug),
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.vol_dual_comp_layout_key,
                                &keys,
                                || {
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("vol_dual_comp_bg"),
                                        layout: &res.vol_dual_comp_bgl,
                                        entries: &[
                                            wgpu::BindGroupEntry { binding: 0, resource: res.vol_splat_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(prev_scene)) },
                                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(vol_splat_hdr)) },
                                            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(dual_scene_hdr)) },
                                            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(dual_vol_debug)) },
                                        ],
                                    })
                                },
                            );
                            let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("vol_dual_composite_pass"),
                                timestamp_writes: None,
                            });
                            cpass.set_pipeline(&res.vol_dual_composite_pipeline);
                            cpass.set_bind_group(0, bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
                        },
                    );

                    let final_dbg = if matches!(
                        debug_view,
                        DebugView::VolSplatTransmittance | DebugView::VolSplatOverdraw
                    ) {
                        Some(dual_vol_debug)
                    } else {
                        vol_debug_out.or(Some(dual_vol_debug))
                    };
                    (dual_scene_hdr, final_dbg)
                } else {
                    (final_scene_hdr, vol_debug_out)
                }
            } else {
                (final_scene_hdr, vol_debug_out)
            };

        Phase3LightingOutputs {
            direct_hdr,
            ao_bent,
            scene_hdr: final_scene_hdr,
            vol_debug: vol_debug_out,
            debug_branch_src,
        }
    }

    /// 3-Pass Depth of Field (CoC -> 24-tap Separated Near/Far Bokeh Gather -> Combine).
    fn add_dof_passes<'a>(
        res: &'a StaticPipelines,
        graph: &mut RenderGraphBuilder<'a>,
        src_tex: RgTextureId,
        depth_tex: RgTextureId,
        virtual_w: u32,
        virtual_h: u32,
    ) -> RgTextureId {
        let coc_tex = graph.create_texture(
            RgTextureDesc::d2("dof_coc", virtual_w, virtual_h, VirtualTargets::SCENE_HDR_FORMAT)
                .with_usage(
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
        );
        let near_tex = graph.create_texture(
            RgTextureDesc::d2("dof_near", virtual_w, virtual_h, VirtualTargets::SCENE_HDR_FORMAT)
                .with_usage(
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
        );
        let far_tex = graph.create_texture(
            RgTextureDesc::d2("dof_far", virtual_w, virtual_h, VirtualTargets::SCENE_HDR_FORMAT)
                .with_usage(
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
        );
        let out_tex = graph.create_texture(
            RgTextureDesc::d2("dof_out", virtual_w, virtual_h, VirtualTargets::SCENE_HDR_FORMAT)
                .with_usage(
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
        );

        graph.add_pass(
            "dof_coc_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.sample_tex(src_tex)
                    .sample_tex(depth_tex)
                    .color_target(coc_tex);
            },
            move |ctx| {
                let keys = [
                    PhysicalBindingKey::buffer(res.ids.dof_buf, 0),
                    ctx.resources.tex_binding_key(src_tex),
                    ctx.resources.tex_binding_key(depth_tex),
                ];
                let bg = ctx.bind_cache.get_or_create(res.dof_coc_layout_key, &keys, || {
                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("dof_coc_bg"),
                        layout: &res.dof_coc_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: res.dof_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(src_tex)) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(depth_tex)) },
                        ],
                    })
                });
                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dof_coc_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ctx.resources.texture_view(coc_tex),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&res.dof_coc_pipeline);
                rpass.set_bind_group(0, bg.as_ref(), &[]);
                rpass.draw(0..3, 0..1);
            },
        );

        graph.add_pass(
            "dof_gather_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.sample_tex(coc_tex)
                    .color_target(near_tex)
                    .color_target(far_tex);
            },
            move |ctx| {
                let keys = [
                    PhysicalBindingKey::buffer(res.ids.dof_buf, 0),
                    ctx.resources.tex_binding_key(coc_tex),
                    PhysicalBindingKey::sampler(res.ids.linear_sampler),
                ];
                let bg = ctx.bind_cache.get_or_create(res.dof_gather_layout_key, &keys, || {
                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("dof_gather_bg"),
                        layout: &res.dof_gather_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: res.dof_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(coc_tex)) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                        ],
                    })
                });
                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dof_gather_pass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(near_tex),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: ctx.resources.texture_view(far_tex),
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&res.dof_gather_pipeline);
                rpass.set_bind_group(0, bg.as_ref(), &[]);
                rpass.draw(0..3, 0..1);
            },
        );

        graph.add_pass(
            "dof_combine_pass",
            RgPassFlags::NONE,
            |pb| {
                pb.sample_tex(src_tex)
                    .sample_tex(coc_tex)
                    .sample_tex(near_tex)
                    .sample_tex(far_tex)
                    .color_target(out_tex);
            },
            move |ctx| {
                let keys = [
                    PhysicalBindingKey::buffer(res.ids.dof_buf, 0),
                    ctx.resources.tex_binding_key(src_tex),
                    ctx.resources.tex_binding_key(coc_tex),
                    ctx.resources.tex_binding_key(near_tex),
                    ctx.resources.tex_binding_key(far_tex),
                    PhysicalBindingKey::sampler(res.ids.linear_sampler),
                ];
                let bg = ctx.bind_cache.get_or_create(res.dof_combine_layout_key, &keys, || {
                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("dof_combine_bg"),
                        layout: &res.dof_combine_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: res.dof_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(src_tex)) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(coc_tex)) },
                            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(near_tex)) },
                            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(far_tex)) },
                            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                        ],
                    })
                });
                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dof_combine_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: ctx.resources.texture_view(out_tex),
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&res.dof_combine_pipeline);
                rpass.set_bind_group(0, bg.as_ref(), &[]);
                rpass.draw(0..3, 0..1);
            },
        );

        out_tex
    }

    /// Register Pass 5 (Phase 4): Dirty-Cached `combine_lut_pass` (32^3 3D LUT) + `eye_adaptation_pass` (64-bin EV100)
    /// + `bloom_pass` (4-mip Dual-Filter Karis Bloom) + Stylization (`pixel_stylize_pass` OR 4-Pass `PainterlyImpasto`)
    /// + `final_composite_pass` (Pixel / Painterly + Bloom + LUT + LensFX + OETF + 8-bit Dither),
    /// OR Surgical Lighting DebugView Resolve, OR G-Buffer `DebugView` Resolve.
    #[allow(clippy::too_many_arguments)]
    fn build_resolve_pass<'a>(
        res: &'a StaticPipelines,
        bloom_kernel: BloomKernelGpuRefs<'a>,
        painterly_history: Option<PainterlyHistoryGpuRefs<'a>>,
        temporal_history: Option<TemporalHistoryGpuRefs<'a>>,
        graph: &mut RenderGraphBuilder<'a>,
        gbuf: SceneGBuffer,
        lighting: Phase3LightingOutputs,
        imported: Option<ImportedSplatPoolBuffers>,
        materials_buf: RgBufferId,
        output_tex: RgTextureId,
        prep: &FramePrep,
        virtual_w: u32,
        virtual_h: u32,
        debug_view: DebugView,
        use_export_pipeline: bool,
        allow_extract: bool,
        custom_ctx: Option<(&'a CustomRenderGraphRuntime, &'a DynamicTexturePool)>,
    ) {
        let compare_active = prep.compare_mode != DebugCompareMode::Single;
        let run_final_chain = compare_active
            || matches!(debug_view, DebugView::Final | DebugView::Clay | DebugView::Bloom);

        if run_final_chain {
            let mut scene_hdr = lighting.scene_hdr;
            match prep.upscaler_mode {
                UpscalerMode::Off => {}
                UpscalerMode::Taa => {
                    if let Some(th) = temporal_history {
                        let hist_read = graph.import_texture(
                            "temporal_history_read",
                            ExternalTexture::view_only(
                                th.prev_view,
                                th.prev_id,
                                th.width,
                                th.height,
                                VirtualTargets::SCENE_HDR_FORMAT,
                            )
                            .with_generation(th.tex_gen),
                        );
                        let hist_write = graph.import_texture(
                            "temporal_history_write",
                            ExternalTexture::view_only(
                                th.next_view,
                                th.next_id,
                                th.width,
                                th.height,
                                VirtualTargets::SCENE_HDR_FORMAT,
                            )
                            .with_generation(th.tex_gen),
                        );
                        let src_tex = scene_hdr;
                        graph.add_pass(
                            "taa_resolve_pass",
                            RgPassFlags::NONE,
                            |pb| {
                                pb.sample_tex(src_tex)
                                    .sample_tex(hist_read)
                                    .sample_tex(gbuf.velocity)
                                    .sample_tex(gbuf.depth)
                                    .color_target(hist_write);
                            },
                            move |ctx| {
                                let keys = [
                                    PhysicalBindingKey::buffer(res.ids.upscaler_buf, 0),
                                    ctx.resources.tex_binding_key(src_tex),
                                    ctx.resources.tex_binding_key(hist_read),
                                    ctx.resources.tex_binding_key(gbuf.velocity),
                                    ctx.resources.tex_binding_key(gbuf.depth),
                                    PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                ];
                                let bg = ctx.bind_cache.get_or_create(
                                    res.taa_resolve_layout_key,
                                    &keys,
                                    || {
                                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: Some("taa_resolve_bg"),
                                            layout: &res.temporal_upscale_bgl,
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: res.upscaler_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(src_tex)) },
                                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(hist_read)) },
                                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.velocity)) },
                                                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                            ],
                                        })
                                    },
                                );
                                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("taa_resolve_pass"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(hist_write),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                                rpass.set_pipeline(&res.taa_resolve_pipeline);
                                rpass.set_bind_group(0, bg.as_ref(), &[]);
                                rpass.draw(0..3, 0..1);
                            },
                        );
                        scene_hdr = hist_write;
                    }
                }
                UpscalerMode::Fsr1Spatial | UpscalerMode::Fsr2Temporal => {
                    let ran_temporal = if prep.upscaler_mode == UpscalerMode::Fsr2Temporal {
                        if let Some(th) = temporal_history {
                            let hist_read = graph.import_texture(
                                "temporal_history_read",
                                ExternalTexture::view_only(
                                    th.prev_view,
                                    th.prev_id,
                                    th.width,
                                    th.height,
                                    VirtualTargets::SCENE_HDR_FORMAT,
                                )
                                .with_generation(th.tex_gen),
                            );
                            let hist_write = graph.import_texture(
                                "temporal_history_write",
                                ExternalTexture::view_only(
                                    th.next_view,
                                    th.next_id,
                                    th.width,
                                    th.height,
                                    VirtualTargets::SCENE_HDR_FORMAT,
                                )
                                .with_generation(th.tex_gen),
                            );
                            let src_tex = scene_hdr;
                            graph.add_pass(
                                "fsr2_temporal_pass",
                                RgPassFlags::NONE,
                                |pb| {
                                    pb.sample_tex(src_tex)
                                        .sample_tex(hist_read)
                                        .sample_tex(gbuf.velocity)
                                        .sample_tex(gbuf.depth)
                                        .color_target(hist_write);
                                },
                                move |ctx| {
                                    let keys = [
                                        PhysicalBindingKey::buffer(res.ids.upscaler_buf, 0),
                                        ctx.resources.tex_binding_key(src_tex),
                                        ctx.resources.tex_binding_key(hist_read),
                                        ctx.resources.tex_binding_key(gbuf.velocity),
                                        ctx.resources.tex_binding_key(gbuf.depth),
                                        PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                    ];
                                    let bg = ctx.bind_cache.get_or_create(
                                        res.fsr2_temporal_layout_key,
                                        &keys,
                                        || {
                                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                                label: Some("fsr2_temporal_bg"),
                                                layout: &res.temporal_upscale_bgl,
                                                entries: &[
                                                    wgpu::BindGroupEntry { binding: 0, resource: res.upscaler_buf.as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(src_tex)) },
                                                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(hist_read)) },
                                                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.velocity)) },
                                                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                                ],
                                            })
                                        },
                                    );
                                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("fsr2_temporal_pass"),
                                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                            view: ctx.resources.texture_view(hist_write),
                                            resolve_target: None,
                                            ops: wgpu::Operations {
                                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                                store: wgpu::StoreOp::Store,
                                            },
                                        })],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                    rpass.set_pipeline(&res.fsr2_temporal_pipeline);
                                    rpass.set_bind_group(0, bg.as_ref(), &[]);
                                    rpass.draw(0..3, 0..1);
                                },
                            );
                            scene_hdr = hist_write;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !ran_temporal {
                        let easu_out = graph.create_texture(
                            RgTextureDesc::d2(
                                "fsr_easu_hdr",
                                virtual_w,
                                virtual_h,
                                VirtualTargets::SCENE_HDR_FORMAT,
                            )
                            .with_usage(
                                wgpu::TextureUsages::RENDER_ATTACHMENT
                                    | wgpu::TextureUsages::TEXTURE_BINDING,
                            ),
                        );
                        let src_tex = scene_hdr;
                        graph.add_pass(
                            "fsr_easu_pass",
                            RgPassFlags::NONE,
                            |pb| {
                                pb.sample_tex(src_tex).color_target(easu_out);
                            },
                            move |ctx| {
                                let keys = [
                                    PhysicalBindingKey::buffer(res.ids.upscaler_buf, 0),
                                    ctx.resources.tex_binding_key(src_tex),
                                    PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                ];
                                let bg = ctx.bind_cache.get_or_create(
                                    res.fsr_easu_layout_key,
                                    &keys,
                                    || {
                                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: Some("fsr_easu_bg"),
                                            layout: &res.fsr_easu_bgl,
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: res.upscaler_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(src_tex)) },
                                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                            ],
                                        })
                                    },
                                );
                                let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("fsr_easu_pass"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(easu_out),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                                rpass.set_pipeline(&res.fsr_easu_pipeline);
                                rpass.set_bind_group(0, bg.as_ref(), &[]);
                                rpass.draw(0..3, 0..1);
                            },
                        );
                        scene_hdr = easu_out;
                    }
                }
            }
            if prep.rcas_active && prep.upscaler_mode != UpscalerMode::Off {
                let rcas_out = graph.create_texture(
                    RgTextureDesc::d2(
                        "fsr_rcas_hdr",
                        virtual_w,
                        virtual_h,
                        VirtualTargets::SCENE_HDR_FORMAT,
                    )
                    .with_usage(
                        wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                    ),
                );
                let src_tex = scene_hdr;
                graph.add_pass(
                    "fsr_rcas_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.sample_tex(src_tex).color_target(rcas_out);
                    },
                    move |ctx| {
                        let keys = [
                            PhysicalBindingKey::buffer(res.ids.upscaler_buf, 0),
                            ctx.resources.tex_binding_key(src_tex),
                        ];
                        let bg = ctx.bind_cache.get_or_create(
                            res.fsr_rcas_layout_key,
                            &keys,
                            || {
                                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("fsr_rcas_bg"),
                                    layout: &res.fsr_rcas_bgl,
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: res.upscaler_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(src_tex)) },
                                    ],
                                })
                            },
                        );
                        let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("fsr_rcas_pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(rcas_out),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(&res.fsr_rcas_pipeline);
                        rpass.set_bind_group(0, bg.as_ref(), &[]);
                        rpass.draw(0..3, 0..1);
                    },
                );
                scene_hdr = rcas_out;
            }
            if prep.dof_mode != DofMode::Off && prep.dof_stage == DofStage::PreStylizeHdr {
                scene_hdr = Self::add_dof_passes(
                    res,
                    graph,
                    scene_hdr,
                    gbuf.depth,
                    virtual_w,
                    virtual_h,
                );
            }
            if let Some((cg, dyn_tex)) = custom_ctx {
                if cg.has_enabled_hook(CustomRenderHook::BeforeBloom) {
                    let mut slots = HookTexSlots {
                        scene_hdr: Some(scene_hdr),
                        gbuf_albedo: Some(gbuf.albedo),
                        gbuf_normal: Some(gbuf.normal),
                        gbuf_depth: Some(gbuf.depth),
                        gbuf_pbr: Some(gbuf.pbr),
                        gbuf_mat_kind: Some(gbuf.mat_kind),
                        gbuf_instance: Some(gbuf.instance_id),
                        ..Default::default()
                    };
                    cg.inject_hook_passes(
                        graph,
                        CustomRenderHook::BeforeBloom,
                        &mut slots,
                        &res.cam_buf,
                        res.ids.cam_buf,
                        dyn_tex,
                        virtual_w,
                        virtual_h,
                        prep.output_w,
                        prep.output_h,
                    );
                    if let Some(updated) = slots.scene_hdr {
                        scene_hdr = updated;
                    }
                }
            }
            let color_lut_rg = graph.import_texture(
                "ue5_color_grading_lut_32",
                ExternalTexture::view_only(
                    &res.color_lut_view,
                    res.ids.color_lut_tex,
                    COLOR_LUT_DIM,
                    COLOR_LUT_DIM,
                    wgpu::TextureFormat::Rgba16Float,
                ),
            );
            let exposure_state_rg = graph.import_buffer(
                "exposure_state_storage",
                &res.exposure_state_buf,
                res.ids.exposure_state_buf,
                0,
            );

            // ─── Pass 5A: Dirty-Cached 32^3 3D Color Grading + Tonemap LUT Baker ──
            if prep.lut_dirty {
                graph.add_pass(
                    "combine_lut_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.storage_tex_write(color_lut_rg);
                    },
                    move |ctx| {
                        let keys = [
                            PhysicalBindingKey::buffer(res.ids.lut_buf, 0),
                            PhysicalBindingKey::texture(res.ids.color_lut_tex, 0),
                        ];
                        let bg = ctx.bind_cache.get_or_create(
                            res.combine_lut_layout_key,
                                &keys,
                                || {
                                    make_combine_lut_bg(
                                        ctx.device,
                                        &res.combine_lut_bgl,
                                        &res.lut_buf,
                                        &res.color_lut_view,
                                    )
                                },
                            );
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("combine_lut_pass"),
                                    timestamp_writes: None,
                                });
                            cpass.set_pipeline(&res.combine_lut_pipeline);
                            cpass.set_bind_group(0, bg.as_ref(), &[]);
                            let g = COLOR_LUT_DIM / 4;
                            cpass.dispatch_workgroups(g, g, g);
                        },
                    );
                }

                // ─── Pass 5B: 64-Bin Log2 Histogram & EV100 Eye Adaptation ────────────
                let hist_bins = graph.create_buffer(RgBufferDesc::new(
                    "exposure_histogram_64",
                    (HISTOGRAM_BINS as u64) * 4,
                ));
                graph.add_pass(
                    "eye_adaptation_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.sample_tex(scene_hdr)
                            .read_write_buf(hist_bins)
                            .read_write_buf(exposure_state_rg);
                    },
                    move |ctx| {
                        let clear_keys = [ctx.resources.buf_binding_key(hist_bins)];
                        let clear_bg = ctx.bind_cache.get_or_create(
                            res.hist_clear_layout_key,
                            &clear_keys,
                            || {
                                make_hist_clear_bg(
                                    ctx.device,
                                    &res.hist_clear_bgl,
                                    ctx.resources.buffer(hist_bins),
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("hist_clear"),
                                    timestamp_writes: None,
                                });
                            cpass.set_pipeline(&res.hist_clear_pipeline);
                            cpass.set_bind_group(0, clear_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(1, 1, 1);
                        }

                        let build_keys = [
                            ctx.resources.tex_binding_key(scene_hdr),
                            ctx.resources.buf_binding_key(hist_bins),
                        ];
                        let build_bg = ctx.bind_cache.get_or_create(
                            res.hist_build_layout_key,
                            &build_keys,
                            || {
                                make_hist_build_bg(
                                    ctx.device,
                                    &res.hist_build_bgl,
                                    ctx.resources.texture_view(scene_hdr),
                                    ctx.resources.buffer(hist_bins),
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("hist_build"),
                                    timestamp_writes: None,
                                });
                            cpass.set_pipeline(&res.hist_build_pipeline);
                            cpass.set_bind_group(0, build_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(
                                virtual_w.div_ceil(8),
                                virtual_h.div_ceil(8),
                                1,
                            );
                        }

                        let adapt_keys = [
                            PhysicalBindingKey::buffer(res.ids.exposure_buf, 0),
                            ctx.resources.buf_binding_key(hist_bins),
                            ctx.resources.buf_binding_key(exposure_state_rg),
                        ];
                        let adapt_bg = ctx.bind_cache.get_or_create(
                            res.eye_adapt_layout_key,
                            &adapt_keys,
                            || {
                                make_eye_adapt_bg(
                                    ctx.device,
                                    &res.eye_adapt_bgl,
                                    &res.exposure_buf,
                                    ctx.resources.buffer(hist_bins),
                                    ctx.resources.buffer(exposure_state_rg),
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("eye_adaptation"),
                                    timestamp_writes: None,
                                });
                            cpass.set_pipeline(&res.eye_adapt_pipeline);
                            cpass.set_bind_group(0, adapt_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(1, 1, 1);
                        }
                    },
                );

                // ─── Pass 5C: UE 5.9-Style GPU FFT Convolution Bloom (auto-culled when bloom disabled!) ─
                let bloom_roi = prep.bloom_roi;
                let fft_n = bloom_roi.fft_n;
                let fft_half = fft_n / 2;
                let bloom_kernel_freq_rg = graph.import_buffer(
                    "bloom_kernel_freq_buf",
                    bloom_kernel.freq_buf,
                    res.ids.bloom_kernel_freq_buf,
                    bloom_kernel.freq_gen,
                );
                if prep.bloom_kernel_dirty {
                    graph.add_pass(
                        "bloom_kernel_bake_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.read_write_buf(bloom_kernel_freq_rg);
                        },
                        move |ctx| {
                            let tier = res.bloom_fft.tier(fft_n);

                            // K1: Resample + fftshift + Horizontal Two-for-One R2C FFT
                            let k1_keys = [
                                PhysicalBindingKey::buffer(res.ids.bloom_buf, 0),
                                PhysicalBindingKey::buffer(
                                    res.ids.bloom_kernel_src_buf,
                                    bloom_kernel.src_gen,
                                ),
                                ctx.resources.buf_binding_key(bloom_kernel_freq_rg),
                            ];
                            let k1_bg = ctx.bind_cache.get_or_create(
                                res.bloom_fft.kernel_resample_layout_key,
                                &k1_keys,
                                || {
                                    make_bloom_kernel_resample_bg(
                                        ctx.device,
                                        &res.bloom_fft.kernel_resample_bgl,
                                        &res.bloom_buf,
                                        bloom_kernel.src_buf,
                                        ctx.resources.buffer(bloom_kernel_freq_rg),
                                    )
                                },
                            );
                            {
                                let mut cpass =
                                    ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                        label: Some("bloom_kernel_resample_hfft"),
                                        timestamp_writes: None,
                                    });
                                cpass.set_pipeline(&tier.kernel_resample_hfft);
                                cpass.set_bind_group(0, k1_bg.as_ref(), &[]);
                                cpass.dispatch_workgroups(1, fft_n, 1);
                            }

                            // K2: Exact Global Luminance Energy Reduce from Horizontal DC Column
                            let k2_keys = [
                                PhysicalBindingKey::buffer(res.ids.bloom_buf, 0),
                                ctx.resources.buf_binding_key(bloom_kernel_freq_rg),
                                PhysicalBindingKey::buffer(res.ids.bloom_kernel_energy_buf, 0),
                            ];
                            let k2_bg = ctx.bind_cache.get_or_create(
                                res.bloom_fft.kernel_energy_layout_key,
                                &k2_keys,
                                || {
                                    make_bloom_kernel_energy_bg(
                                        ctx.device,
                                        &res.bloom_fft.kernel_energy_bgl,
                                        &res.bloom_buf,
                                        ctx.resources.buffer(bloom_kernel_freq_rg),
                                        bloom_kernel.energy_buf,
                                    )
                                },
                            );
                            {
                                let mut cpass =
                                    ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                        label: Some("bloom_kernel_energy_reduce"),
                                        timestamp_writes: None,
                                    });
                                cpass.set_pipeline(&tier.kernel_energy_reduce);
                                cpass.set_bind_group(0, k2_bg.as_ref(), &[]);
                                cpass.dispatch_workgroups(1, 1, 1);
                            }

                            // K3: Vertical C2C Forward FFT + Scalar Luminance Normalization
                            let k3_keys = [
                                PhysicalBindingKey::buffer(res.ids.bloom_buf, 0),
                                ctx.resources.buf_binding_key(bloom_kernel_freq_rg),
                                PhysicalBindingKey::buffer(res.ids.bloom_kernel_energy_buf, 0),
                            ];
                            let k3_bg = ctx.bind_cache.get_or_create(
                                res.bloom_fft.kernel_vfft_layout_key,
                                &k3_keys,
                                || {
                                    make_bloom_kernel_vfft_bg(
                                        ctx.device,
                                        &res.bloom_fft.kernel_vfft_bgl,
                                        &res.bloom_buf,
                                        ctx.resources.buffer(bloom_kernel_freq_rg),
                                        bloom_kernel.energy_buf,
                                    )
                                },
                            );
                            {
                                let mut cpass =
                                    ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                        label: Some("bloom_kernel_vfft_normalize"),
                                        timestamp_writes: None,
                                    });
                                cpass.set_pipeline(&tier.kernel_vfft_normalize);
                                cpass.set_bind_group(0, k3_bg.as_ref(), &[]);
                                cpass.dispatch_workgroups(fft_half, 3, 1);
                            }
                        },
                    );
                }

                let bloom_freq_buf = graph.create_buffer(RgBufferDesc::new(
                    "bloom_fft_freq_buf",
                    bloom_freq_buf_size(fft_n),
                ));
                let mut bloom_pyramid = graph.create_texture(
                    RgTextureDesc::d2(
                        "bloom_convolution_out",
                        bloom_roi.roi_w,
                        bloom_roi.roi_h,
                        VirtualTargets::SCENE_HDR_FORMAT,
                    )
                    .with_usage(
                        wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                    ),
                );
                if allow_extract && prep.bloom_active {
                    graph.extract_texture(bloom_pyramid, EXTRACTION_BLOOM);
                }
                graph.add_pass(
                    "bloom_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        pb.sample_tex(scene_hdr)
                            .read_buf(exposure_state_rg)
                            .read_buf(bloom_kernel_freq_rg)
                            .read_write_buf(bloom_freq_buf)
                            .storage_tex_write(bloom_pyramid);
                    },
                    move |ctx| {
                        let tier = res.bloom_fft.tier(fft_n);

                        // P1: Karis 4-Tap Prefilter + Threshold/Boost + Zero-Pad + Horiz R2C FFT
                        let p1_keys = [
                            PhysicalBindingKey::buffer(res.ids.bloom_buf, 0),
                            ctx.resources.buf_binding_key(exposure_state_rg),
                            ctx.resources.tex_binding_key(scene_hdr),
                            PhysicalBindingKey::sampler(res.ids.linear_sampler),
                            ctx.resources.buf_binding_key(bloom_freq_buf),
                        ];
                        let p1_bg = ctx.bind_cache.get_or_create(
                            res.bloom_fft.prefilter_layout_key,
                            &p1_keys,
                            || {
                                make_bloom_prefilter_bg(
                                    ctx.device,
                                    &res.bloom_fft.prefilter_bgl,
                                    &res.bloom_buf,
                                    ctx.resources.buffer(exposure_state_rg),
                                    ctx.resources.texture_view(scene_hdr),
                                    &res.linear_sampler,
                                    ctx.resources.buffer(bloom_freq_buf),
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("bloom_prefilter_hfft"),
                                    timestamp_writes: None,
                                });
                            cpass.set_pipeline(&tier.prefilter_hfft);
                            cpass.set_bind_group(0, p1_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(1, fft_n, 1);
                        }

                        // P2: Fused Vertical Forward FFT + Spectral Kernel Multiply + Vertical IFFT
                        let p2_keys = [
                            PhysicalBindingKey::buffer(res.ids.bloom_buf, 0),
                            ctx.resources.buf_binding_key(bloom_freq_buf),
                            ctx.resources.buf_binding_key(bloom_kernel_freq_rg),
                        ];
                        let p2_bg = ctx.bind_cache.get_or_create(
                            res.bloom_fft.convolve_layout_key,
                            &p2_keys,
                            || {
                                make_bloom_convolve_bg(
                                    ctx.device,
                                    &res.bloom_fft.convolve_bgl,
                                    &res.bloom_buf,
                                    ctx.resources.buffer(bloom_freq_buf),
                                    ctx.resources.buffer(bloom_kernel_freq_rg),
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("bloom_vfft_convolve_vifft"),
                                    timestamp_writes: None,
                                });
                            cpass.set_pipeline(&tier.vfft_convolve_vifft);
                            cpass.set_bind_group(0, p2_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(fft_half, 3, 1);
                        }

                        // P3: Horizontal Two-for-One C2R IFFT + Crop Active ROI -> bloom_out
                        let p3_keys = [
                            PhysicalBindingKey::buffer(res.ids.bloom_buf, 0),
                            ctx.resources.buf_binding_key(bloom_freq_buf),
                            ctx.resources.tex_binding_key(bloom_pyramid),
                        ];
                        let p3_bg = ctx.bind_cache.get_or_create(
                            res.bloom_fft.hifft_layout_key,
                            &p3_keys,
                            || {
                                make_bloom_hifft_bg(
                                    ctx.device,
                                    &res.bloom_fft.hifft_bgl,
                                    &res.bloom_buf,
                                    ctx.resources.buffer(bloom_freq_buf),
                                    ctx.resources.texture_view(bloom_pyramid),
                                )
                            },
                        );
                        {
                            let mut cpass =
                                ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                    label: Some("bloom_hifft_crop"),
                                    timestamp_writes: None,
                                });
                            cpass.set_pipeline(&tier.hifft_crop);
                            cpass.set_bind_group(0, p3_bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(1, bloom_roi.roi_h, 1);
                        }
                    },
                );

                // ─── Pass 5D: Stylization (`StylizedHdrToPixel` OR 4-Pass `PainterlyImpasto`) ─
                let mut stylized_virtual = graph.create_texture(RgTextureDesc::d2(
                    "stylized_virtual",
                    virtual_w,
                    virtual_h,
                    VirtualTargets::SCENE_HDR_FORMAT,
                ));
                if allow_extract {
                    graph.extract_texture(stylized_virtual, EXTRACTION_STYLIZED_VIRTUAL);
                }
                let comp_buf_id = if use_export_pipeline {
                    res.ids.export_composite_buf
                } else {
                    res.ids.composite_buf
                };

                if prep.pipeline_mode == StylizationPipelineMode::PainterlyImpasto {
                    let tiles_x = virtual_w.div_ceil(8).max(1);
                    let tiles_y = virtual_h.div_ceil(8).max(1);

                    // Pass P1: 3x3 Sobel Structure Tensor & Depth/Detail Adaptive Brush Scaling
                    let paint_tensor = graph.create_texture(
                        RgTextureDesc::d2(
                            "paint_tensor",
                            virtual_w,
                            virtual_h,
                            VirtualTargets::SCENE_HDR_FORMAT,
                        )
                        .with_usage(
                            wgpu::TextureUsages::STORAGE_BINDING
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                        ),
                    );
                    graph.add_pass(
                        "painterly_tensor_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.sample_tex(scene_hdr)
                                .sample_tex(gbuf.depth)
                                .storage_tex_write(paint_tensor);
                        },
                        move |ctx| {
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.painterly_buf, 0),
                                ctx.resources.tex_binding_key(scene_hdr),
                                ctx.resources.tex_binding_key(gbuf.depth),
                                ctx.resources.tex_binding_key(paint_tensor),
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.painterly_tensor_layout_key,
                                &keys,
                                || {
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("painterly_tensor_bg"),
                                        layout: &res.painterly_tensor_bgl,
                                        entries: &[
                                            wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 1, resource: res.painterly_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(scene_hdr)) },
                                            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(paint_tensor)) },
                                        ],
                                    })
                                },
                            );
                            let mut cpass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("painterly_tensor_pass"),
                                timestamp_writes: None,
                            });
                            cpass.set_pipeline(&res.painterly_tensor_pipeline);
                            cpass.set_bind_group(0, bg.as_ref(), &[]);
                            cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
                        },
                    );

                    // Pass P2: Procedural Background / Underpainting Wash -> (`paint_color`, `paint_height`)
                    let paint_color = graph.create_texture(RgTextureDesc::d2(
                        "paint_color",
                        virtual_w,
                        virtual_h,
                        VirtualTargets::SCENE_HDR_FORMAT,
                    ));
                    let paint_height = graph.create_texture(RgTextureDesc::d2(
                        "paint_height",
                        virtual_w,
                        virtual_h,
                        VirtualTargets::SCENE_HDR_FORMAT,
                    ));
                    graph.add_pass(
                        "painterly_bg_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.read_buf(exposure_state_rg)
                                .sample_tex(scene_hdr)
                                .sample_tex(gbuf.albedo)
                                .sample_tex(paint_tensor)
                                .color_target(paint_color)
                                .color_target(paint_height);
                        },
                        move |ctx| {
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.painterly_buf, 0),
                                ctx.resources.buf_binding_key(exposure_state_rg),
                                ctx.resources.tex_binding_key(scene_hdr),
                                ctx.resources.tex_binding_key(gbuf.albedo),
                                ctx.resources.tex_binding_key(paint_tensor),
                                PhysicalBindingKey::texture(res.ids.paper_tex, 0),
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.painterly_bg_layout_key,
                                &keys,
                                || {
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("painterly_bg_bg"),
                                        layout: &res.painterly_bg_bgl,
                                        entries: &[
                                            wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 1, resource: res.painterly_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 2, resource: ctx.resources.buffer(exposure_state_rg).as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(scene_hdr)) },
                                            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.albedo)) },
                                            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(paint_tensor)) },
                                            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&res.paper_view) },
                                        ],
                                    })
                                },
                            );
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("painterly_bg_pass"),
                                color_attachments: &[
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(paint_color),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: ctx.resources.texture_view(paint_height),
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                ],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(&res.painterly_bg_pipeline);
                            rpass.set_bind_group(0, bg.as_ref(), &[]);
                            rpass.draw(0..3, 0..1);
                        },
                    );

                    // Pass P3: 3DGS-Native Procedural Layered Impasto Brushstrokes (reuses projected + sorted_indices!)
                    if let Some(imp) = imported {
                        if prep.splat_count > 0 {
                            let cpu_counts = prep.cpu_draw_count;
                            graph.add_pass(
                                "painterly_splat_pass",
                                RgPassFlags::NONE,
                                |pb| {
                                    pb.read_buf(imp.projected)
                                        .read_buf(imp.sort_vals)
                                        .read_buf(exposure_state_rg)
                                        .sample_tex(scene_hdr)
                                        .sample_tex(gbuf.depth)
                                        .sample_tex(gbuf.albedo)
                                        .sample_tex(paint_tensor)
                                        .color_target_blend(paint_color)
                                        .color_target_blend(paint_height);
                                    if cpu_counts.is_none() {
                                        pb.indirect_buf(imp.draw_indirect);
                                    }
                                },
                                move |ctx| {
                                    let stylize_style_id = if compare_active {
                                        res.ids.style_final_buf
                                    } else {
                                        res.ids.style_buf
                                    };
                                    let stylize_style_buf = if compare_active {
                                        &res.style_final_buf
                                    } else {
                                        &res.style_buf
                                    };
                                    let keys = [
                                        PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                        PhysicalBindingKey::buffer(stylize_style_id, 0),
                                        PhysicalBindingKey::buffer(res.ids.painterly_buf, 0),
                                        ctx.resources.buf_binding_key(imp.projected),
                                        ctx.resources.buf_binding_key(imp.sort_vals),
                                        ctx.resources.buf_binding_key(exposure_state_rg),
                                        ctx.resources.tex_binding_key(scene_hdr),
                                        ctx.resources.tex_binding_key(gbuf.depth),
                                        ctx.resources.tex_binding_key(gbuf.albedo),
                                        ctx.resources.tex_binding_key(paint_tensor),
                                        PhysicalBindingKey::texture(res.ids.paper_tex, 0),
                                    ];
                                    let bg = ctx.bind_cache.get_or_create(
                                        res.painterly_splat_layout_key,
                                        &keys,
                                        || {
                                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                                label: Some("painterly_splat_bg"),
                                                layout: &res.painterly_splat_bgl,
                                                entries: &[
                                                    wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 1, resource: stylize_style_buf.as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 2, resource: res.painterly_buf.as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 3, resource: ctx.resources.buffer(imp.projected).as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 4, resource: ctx.resources.buffer(imp.sort_vals).as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 5, resource: ctx.resources.buffer(exposure_state_rg).as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(scene_hdr)) },
                                                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.albedo)) },
                                                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(paint_tensor)) },
                                                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&res.paper_view) },
                                                ],
                                            })
                                        },
                                    );
                                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("painterly_splat_pass"),
                                        color_attachments: &[
                                            Some(wgpu::RenderPassColorAttachment {
                                                view: ctx.resources.texture_view(paint_color),
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Load,
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            }),
                                            Some(wgpu::RenderPassColorAttachment {
                                                view: ctx.resources.texture_view(paint_height),
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Load,
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            }),
                                        ],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                    rpass.set_pipeline(&res.painterly_splat_pipeline);
                                    rpass.set_bind_group(0, bg.as_ref(), &[]);
                                    match cpu_counts {
                                        Some((op_n, _)) => {
                                            if op_n > 0 {
                                                rpass.draw(0..6, 0..op_n);
                                            }
                                        }
                                        None => rpass.draw_indirect(
                                            ctx.resources.buffer(imp.draw_indirect),
                                            0,
                                        ),
                                    }
                                },
                            );
                        }
                    }

                    // Pass P3.5 (optional): Cross-Frame Pigment & Height Ping-Pong Blend (only when history_enabled)
                    let (resolved_paint_color, resolved_paint_height) =
                        if let Some(h) = painterly_history {
                            let prev_color_rg = graph.import_texture(
                                "painterly_hist_prev_color",
                                ExternalTexture::view_only(
                                    h.prev_color_view,
                                    h.prev_color_id,
                                    h.width,
                                    h.height,
                                    VirtualTargets::SCENE_HDR_FORMAT,
                                )
                                .with_generation(h.tex_gen),
                            );
                            let prev_height_rg = graph.import_texture(
                                "painterly_hist_prev_height",
                                ExternalTexture::view_only(
                                    h.prev_height_view,
                                    h.prev_height_id,
                                    h.width,
                                    h.height,
                                    VirtualTargets::SCENE_HDR_FORMAT,
                                )
                                .with_generation(h.tex_gen),
                            );
                            let next_color_rg = graph.import_texture(
                                "painterly_hist_next_color",
                                ExternalTexture::view_only(
                                    h.next_color_view,
                                    h.next_color_id,
                                    h.width,
                                    h.height,
                                    VirtualTargets::SCENE_HDR_FORMAT,
                                )
                                .with_generation(h.tex_gen),
                            );
                            let next_height_rg = graph.import_texture(
                                "painterly_hist_next_height",
                                ExternalTexture::view_only(
                                    h.next_height_view,
                                    h.next_height_id,
                                    h.width,
                                    h.height,
                                    VirtualTargets::SCENE_HDR_FORMAT,
                                )
                                .with_generation(h.tex_gen),
                            );
                            graph.add_pass(
                                "painterly_history_blend_pass",
                                RgPassFlags::NONE,
                                |pb| {
                                    pb.sample_tex(paint_color)
                                        .sample_tex(paint_height)
                                        .sample_tex(prev_color_rg)
                                        .sample_tex(prev_height_rg)
                                        .sample_tex(gbuf.velocity)
                                        .color_target(next_color_rg)
                                        .color_target(next_height_rg);
                                },
                                move |ctx| {
                                    let keys = [
                                        PhysicalBindingKey::buffer(res.ids.painterly_buf, 0),
                                        ctx.resources.tex_binding_key(paint_color),
                                        ctx.resources.tex_binding_key(paint_height),
                                        ctx.resources.tex_binding_key(prev_color_rg),
                                        ctx.resources.tex_binding_key(prev_height_rg),
                                        ctx.resources.tex_binding_key(gbuf.velocity),
                                        PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                    ];
                                    let bg = ctx.bind_cache.get_or_create(
                                        res.painterly_history_blend_layout_key,
                                        &keys,
                                        || {
                                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                                label: Some("painterly_history_blend_bg"),
                                                layout: &res.painterly_history_blend_bgl,
                                                entries: &[
                                                    wgpu::BindGroupEntry { binding: 0, resource: res.painterly_buf.as_entire_binding() },
                                                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(paint_color)) },
                                                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(paint_height)) },
                                                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(prev_color_rg)) },
                                                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(prev_height_rg)) },
                                                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.velocity)) },
                                                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&res.linear_sampler) },
                                                ],
                                            })
                                        },
                                    );
                                    let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("painterly_history_blend_pass"),
                                        color_attachments: &[
                                            Some(wgpu::RenderPassColorAttachment {
                                                view: ctx.resources.texture_view(next_color_rg),
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            }),
                                            Some(wgpu::RenderPassColorAttachment {
                                                view: ctx.resources.texture_view(next_height_rg),
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            }),
                                        ],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                    rpass.set_pipeline(&res.painterly_history_blend_pipeline);
                                    rpass.set_bind_group(0, bg.as_ref(), &[]);
                                    rpass.draw(0..3, 0..1);
                                },
                            );
                            (next_color_rg, next_height_rg)
                        } else {
                            (paint_color, paint_height)
                        };

                    // Pass P4: Impasto Height-Field Relief Lighting + Paper + Handmade Ink Outlines + Gallery Frame
                    graph.add_pass(
                        "painterly_resolve_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.sample_tex(resolved_paint_color)
                                .sample_tex(resolved_paint_height)
                                .sample_tex(gbuf.depth)
                                .sample_tex(gbuf.normal)
                                .sample_tex(gbuf.mat_kind)
                                .color_target(stylized_virtual);
                        },
                        move |ctx| {
                            let stylize_style_id = if compare_active {
                                res.ids.style_final_buf
                            } else {
                                res.ids.style_buf
                            };
                            let stylize_style_buf = if compare_active {
                                &res.style_final_buf
                            } else {
                                &res.style_buf
                            };
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                PhysicalBindingKey::buffer(stylize_style_id, 0),
                                PhysicalBindingKey::buffer(res.ids.painterly_buf, 0),
                                ctx.resources.tex_binding_key(resolved_paint_color),
                                ctx.resources.tex_binding_key(resolved_paint_height),
                                ctx.resources.tex_binding_key(gbuf.depth),
                                ctx.resources.tex_binding_key(gbuf.normal),
                                ctx.resources.tex_binding_key(gbuf.mat_kind),
                                PhysicalBindingKey::texture(res.ids.paper_tex, 0),
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.painterly_resolve_layout_key,
                                &keys,
                                || {
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("painterly_resolve_bg"),
                                        layout: &res.painterly_resolve_bgl,
                                        entries: &[
                                            wgpu::BindGroupEntry { binding: 0, resource: res.cam_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 1, resource: stylize_style_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 2, resource: res.painterly_buf.as_entire_binding() },
                                            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(resolved_paint_color)) },
                                            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(resolved_paint_height)) },
                                            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.depth)) },
                                            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.normal)) },
                                            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(ctx.resources.texture_view(gbuf.mat_kind)) },
                                            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&res.paper_view) },
                                        ],
                                    })
                                },
                            );
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("painterly_resolve_pass"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(stylized_virtual),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(&res.painterly_resolve_pipeline);
                            rpass.set_bind_group(0, bg.as_ref(), &[]);
                            rpass.draw(0..3, 0..1);
                        },
                    );
                } else if prep.pipeline_mode == StylizationPipelineMode::GlyphAscii {
                    let atlas_slot = prep.glyph_ascii_atlas_slot.clone();
                    graph.add_pass(
                        "glyph_ascii_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.sample_tex(scene_hdr)
                                .sample_tex(gbuf.depth)
                                .sample_tex(gbuf.normal)
                                .read_buf(exposure_state_rg)
                                .color_target(stylized_virtual);
                        },
                        move |ctx| {
                            let (atlas_view, atlas_id, atlas_gen) = custom_ctx
                                .and_then(|(_, d)| {
                                    if atlas_slot.is_empty() {
                                        d.white_fallback()
                                    } else {
                                        d.get_view_or_white(Some(&atlas_slot))
                                    }
                                })
                                .unwrap_or((&res.paper_view, res.ids.paper_tex, 0));
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.glyph_ascii_buf, 0),
                                ctx.resources.tex_binding_key(scene_hdr),
                                ctx.resources.tex_binding_key(gbuf.depth),
                                ctx.resources.tex_binding_key(gbuf.normal),
                                PhysicalBindingKey::texture(atlas_id, atlas_gen),
                                PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                ctx.resources.buf_binding_key(exposure_state_rg),
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.glyph_ascii_layout_key,
                                &keys,
                                || {
                                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                        label: Some("glyph_ascii_bg"),
                                        layout: &res.glyph_ascii_bgl,
                                        entries: &[
                                            wgpu::BindGroupEntry {
                                                binding: 0,
                                                resource: res.glyph_ascii_buf.as_entire_binding(),
                                            },
                                            wgpu::BindGroupEntry {
                                                binding: 1,
                                                resource: wgpu::BindingResource::TextureView(
                                                    ctx.resources.texture_view(scene_hdr),
                                                ),
                                            },
                                            wgpu::BindGroupEntry {
                                                binding: 2,
                                                resource: wgpu::BindingResource::TextureView(
                                                    ctx.resources.texture_view(gbuf.depth),
                                                ),
                                            },
                                            wgpu::BindGroupEntry {
                                                binding: 3,
                                                resource: wgpu::BindingResource::TextureView(
                                                    ctx.resources.texture_view(gbuf.normal),
                                                ),
                                            },
                                            wgpu::BindGroupEntry {
                                                binding: 4,
                                                resource: wgpu::BindingResource::TextureView(
                                                    atlas_view,
                                                ),
                                            },
                                            wgpu::BindGroupEntry {
                                                binding: 5,
                                                resource: wgpu::BindingResource::Sampler(
                                                    &res.linear_sampler,
                                                ),
                                            },
                                            wgpu::BindGroupEntry {
                                                binding: 6,
                                                resource: ctx.resources.buffer(exposure_state_rg).as_entire_binding(),
                                            },
                                        ],
                                    })
                                },
                            );
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("glyph_ascii_pass"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(stylized_virtual),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(&res.glyph_ascii_pipeline);
                            rpass.set_bind_group(0, bg.as_ref(), &[]);
                            rpass.draw(0..3, 0..1);
                        },
                    );
                } else {
                    let bloom_active = prep.bloom_active;
                    graph.add_pass(
                        "pixel_stylize_pass",
                        RgPassFlags::NONE,
                        |pb| {
                            pb.read_buf(materials_buf)
                                .read_buf(exposure_state_rg)
                                .sample_tex(scene_hdr)
                                .sample_tex(gbuf.albedo)
                                .sample_tex(gbuf.normal)
                                .sample_tex(gbuf.depth)
                                .sample_tex(gbuf.pbr)
                                .sample_tex(gbuf.mat_kind)
                                .sample_tex(color_lut_rg)
                                .color_target(stylized_virtual);
                            if bloom_active {
                                pb.sample_tex(bloom_pyramid);
                            }
                        },
                        move |ctx| {
                            let comp_buf = if use_export_pipeline {
                                &res.export_composite_buf
                            } else {
                                &res.composite_buf
                            };
                            let stylize_style_id = if compare_active {
                                res.ids.style_final_buf
                            } else {
                                res.ids.style_buf
                            };
                            let stylize_style_buf = if compare_active {
                                &res.style_final_buf
                            } else {
                                &res.style_buf
                            };
                            let (bloom_key, bloom_view) = if bloom_active {
                                (
                                    ctx.resources.tex_binding_key(bloom_pyramid),
                                    ctx.resources.texture_view(bloom_pyramid),
                                )
                            } else {
                                (
                                    PhysicalBindingKey::texture(res.ids.black_dummy_tex, 0),
                                    &res.black_dummy_view,
                                )
                            };
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                                PhysicalBindingKey::buffer(stylize_style_id, 0),
                                PhysicalBindingKey::buffer(res.ids.palette_buf, 0),
                                PhysicalBindingKey::buffer(comp_buf_id, 0),
                                ctx.resources.buf_binding_key(materials_buf),
                                ctx.resources.buf_binding_key(exposure_state_rg),
                                ctx.resources.tex_binding_key(scene_hdr),
                                ctx.resources.tex_binding_key(gbuf.albedo),
                                ctx.resources.tex_binding_key(gbuf.normal),
                                ctx.resources.tex_binding_key(gbuf.depth),
                                ctx.resources.tex_binding_key(gbuf.pbr),
                                ctx.resources.tex_binding_key(gbuf.mat_kind),
                                PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                                ctx.resources.tex_binding_key(color_lut_rg),
                                PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                bloom_key,
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.pixel_stylize_layout_key,
                                &keys,
                                || {
                                    make_pixel_stylize_bg(
                                        ctx.device,
                                        &res.pixel_stylize_bgl,
                                        &res.cam_buf,
                                        stylize_style_buf,
                                        &res.palette_buf,
                                        comp_buf,
                                        ctx.resources.buffer(materials_buf),
                                        ctx.resources.buffer(exposure_state_rg),
                                        ctx.resources.texture_view(scene_hdr),
                                        ctx.resources.texture_view(gbuf.albedo),
                                        ctx.resources.texture_view(gbuf.normal),
                                        ctx.resources.texture_view(gbuf.depth),
                                        ctx.resources.texture_view(gbuf.pbr),
                                        ctx.resources.texture_view(gbuf.mat_kind),
                                        &res.blue_noise_view,
                                        ctx.resources.texture_view(color_lut_rg),
                                        &res.linear_sampler,
                                        bloom_view,
                                    )
                                },
                            );
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("pixel_stylize_pass"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(stylized_virtual),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(&res.pixel_stylize_pipeline);
                            rpass.set_bind_group(0, bg.as_ref(), &[]);
                            rpass.draw(0..3, 0..1);
                        },
                    );
                }

                if let Some((cg, dyn_tex)) = custom_ctx {
                    for hook in [CustomRenderHook::AfterStylize, CustomRenderHook::AfterBloom] {
                        if cg.has_enabled_hook(hook) {
                            let mut slots = HookTexSlots {
                                scene_hdr: Some(scene_hdr),
                                stylized_virtual: Some(stylized_virtual),
                                bloom_tex: Some(bloom_pyramid),
                                gbuf_albedo: Some(gbuf.albedo),
                                gbuf_normal: Some(gbuf.normal),
                                gbuf_depth: Some(gbuf.depth),
                                gbuf_pbr: Some(gbuf.pbr),
                                gbuf_mat_kind: Some(gbuf.mat_kind),
                                gbuf_instance: Some(gbuf.instance_id),
                                ..Default::default()
                            };
                            cg.inject_hook_passes(
                                graph,
                                hook,
                                &mut slots,
                                &res.cam_buf,
                                res.ids.cam_buf,
                                dyn_tex,
                                virtual_w,
                                virtual_h,
                                prep.output_w,
                                prep.output_h,
                            );
                            if let Some(t) = slots.stylized_virtual {
                                stylized_virtual = t;
                            }
                            if let Some(t) = slots.bloom_tex {
                                bloom_pyramid = t;
                            }
                        }
                    }
                }
                if prep.dof_mode != DofMode::Off && prep.dof_stage == DofStage::PostStylizeVirtual {
                    stylized_virtual = Self::add_dof_passes(
                        res,
                        graph,
                        stylized_virtual,
                        gbuf.depth,
                        virtual_w,
                        virtual_h,
                    );
                }

                // ─── Pass 5E: Output-Res Final Composite (Pixel / Painterly + Bloom + LUT + LensFX + OETF) ─
                let bloom_active = prep.bloom_active;
                let after_final_active = !compare_active
                    && custom_ctx
                        .is_some_and(|(cg, _)| cg.has_enabled_hook(CustomRenderHook::AfterFinalComposite));
                let final_out_fmt = if use_export_pipeline {
                    wgpu::TextureFormat::Rgba8UnormSrgb
                } else {
                    res.output_format
                };
                let final_target_tex = if compare_active || after_final_active {
                    graph.create_texture(
                        RgTextureDesc::d2("compare_final_composite", prep.output_w, prep.output_h, final_out_fmt)
                            .with_usage(
                                wgpu::TextureUsages::RENDER_ATTACHMENT
                                    | wgpu::TextureUsages::TEXTURE_BINDING,
                            ),
                    )
                } else {
                    output_tex
                };
                if compare_active || matches!(debug_view, DebugView::Final | DebugView::Clay) {
                    let pass_name = if use_export_pipeline {
                        "final_composite_export_pass"
                    } else {
                        "final_composite_pass"
                    };
                    graph.add_pass(
                        pass_name,
                        RgPassFlags::NONE,
                        |pb| {
                            pb.sample_tex(stylized_virtual)
                                .sample_tex(color_lut_rg)
                                .sample_tex(gbuf.mat_kind)
                                .color_target(final_target_tex);
                            if bloom_active {
                                pb.sample_tex(bloom_pyramid);
                            }
                        },
                        move |ctx| {
                            let comp_buf = if use_export_pipeline {
                                &res.export_composite_buf
                            } else {
                                &res.composite_buf
                            };
                            let (bloom_key, bloom_view) = if bloom_active {
                                (
                                    ctx.resources.tex_binding_key(bloom_pyramid),
                                    ctx.resources.texture_view(bloom_pyramid),
                                )
                            } else {
                                (
                                    PhysicalBindingKey::texture(res.ids.black_dummy_tex, 0),
                                    &res.black_dummy_view,
                                )
                            };
                            let keys = [
                                PhysicalBindingKey::buffer(comp_buf_id, 0),
                                ctx.resources.tex_binding_key(stylized_virtual),
                                bloom_key,
                                ctx.resources.tex_binding_key(color_lut_rg),
                                PhysicalBindingKey::sampler(res.ids.linear_sampler),
                                PhysicalBindingKey::texture(res.ids.blue_noise_tex, 0),
                                ctx.resources.tex_binding_key(gbuf.mat_kind),
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.final_composite_layout_key,
                                &keys,
                                || {
                                    make_final_composite_bg(
                                        ctx.device,
                                        &res.final_composite_bgl,
                                        comp_buf,
                                        ctx.resources.texture_view(stylized_virtual),
                                        bloom_view,
                                        ctx.resources.texture_view(color_lut_rg),
                                        &res.linear_sampler,
                                        &res.blue_noise_view,
                                        ctx.resources.texture_view(gbuf.mat_kind),
                                    )
                                },
                            );
                            let pipeline = if use_export_pipeline {
                                &res.export_final_composite_pipeline
                            } else {
                                &res.final_composite_pipeline
                            };
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some(pass_name),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(final_target_tex),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(pipeline);
                            rpass.set_bind_group(0, bg.as_ref(), &[]);
                            rpass.draw(0..3, 0..1);
                        },
                    );
                }

                // If Bloom single debug view OR Split-Screen / 2x2 Quad Overview, run lighting_debug_resolve_pass -> output_tex
                if compare_active || debug_view == DebugView::Bloom {
                    let src_tex = if prep.compare_mode == DebugCompareMode::QuadOverview {
                        lighting.scene_hdr
                    } else if debug_view == DebugView::Bloom {
                        bloom_pyramid
                    } else if let Some(branch_tex) = lighting.debug_branch_src {
                        branch_tex
                    } else if debug_view.is_direct_only() {
                        lighting.direct_hdr
                    } else if debug_view.is_ao_only() {
                        lighting.ao_bent
                    } else if debug_view.is_volume_debug() {
                        lighting.vol_debug.unwrap_or(lighting.scene_hdr)
                    } else {
                        lighting.scene_hdr
                    };
                    let final_opt = if compare_active {
                        Some(final_target_tex)
                    } else {
                        None
                    };
                    let aux_direct_opt = if compare_active {
                        Some(lighting.direct_hdr)
                    } else {
                        None
                    };
                    let aux_ao_opt = if compare_active {
                        Some(lighting.ao_bent)
                    } else {
                        None
                    };
                    let pass_name = if use_export_pipeline {
                        "lighting_debug_resolve_export_pass"
                    } else {
                        "lighting_debug_resolve_pass"
                    };
                    graph.add_pass(
                        pass_name,
                        RgPassFlags::NONE,
                        |pb| {
                            pb.sample_tex(gbuf.albedo)
                                .sample_tex(gbuf.normal)
                                .sample_tex(gbuf.pbr)
                                .sample_tex(src_tex)
                                .color_target(output_tex);
                            if let Some(ft) = final_opt {
                                pb.sample_tex(ft);
                            }
                            if let Some(ad) = aux_direct_opt {
                                pb.sample_tex(ad);
                            }
                            if let Some(ao) = aux_ao_opt {
                                pb.sample_tex(ao);
                            }
                        },
                        move |ctx| {
                            let (final_key, final_view) = if let Some(ft) = final_opt {
                                (ctx.resources.tex_binding_key(ft), ctx.resources.texture_view(ft))
                            } else {
                                (
                                    PhysicalBindingKey::texture(res.ids.black_dummy_tex, 0),
                                    &res.black_dummy_view,
                                )
                            };
                            let (ad_key, ad_view) = if let Some(ad) = aux_direct_opt {
                                (ctx.resources.tex_binding_key(ad), ctx.resources.texture_view(ad))
                            } else {
                                (
                                    PhysicalBindingKey::texture(res.ids.black_dummy_tex, 0),
                                    &res.black_dummy_view,
                                )
                            };
                            let (ao_key, ao_view) = if let Some(ao) = aux_ao_opt {
                                (ctx.resources.tex_binding_key(ao), ctx.resources.texture_view(ao))
                            } else {
                                (
                                    PhysicalBindingKey::texture(res.ids.black_dummy_tex, 0),
                                    &res.black_dummy_view,
                                )
                            };
                            let keys = [
                                PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                                PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                                ctx.resources.tex_binding_key(gbuf.albedo),
                                ctx.resources.tex_binding_key(gbuf.normal),
                                ctx.resources.tex_binding_key(gbuf.pbr),
                                ctx.resources.tex_binding_key(src_tex),
                                final_key,
                                ad_key,
                                ao_key,
                            ];
                            let bg = ctx.bind_cache.get_or_create(
                                res.lighting_debug_layout_key,
                                &keys,
                                || {
                                    make_lighting_debug_bg(
                                        ctx.device,
                                        &res.lighting_debug_bgl,
                                        &res.style_buf,
                                        &res.lighting_buf,
                                        ctx.resources.texture_view(gbuf.albedo),
                                        ctx.resources.texture_view(gbuf.normal),
                                        ctx.resources.texture_view(gbuf.pbr),
                                        ctx.resources.texture_view(src_tex),
                                        final_view,
                                        ad_view,
                                        ao_view,
                                    )
                                },
                            );
                            let pipeline = if use_export_pipeline {
                                &res.export_lighting_debug_pipeline
                            } else {
                                &res.lighting_debug_pipeline
                            };
                            let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some(pass_name),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: ctx.resources.texture_view(output_tex),
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                            });
                            rpass.set_pipeline(pipeline);
                            rpass.set_bind_group(0, bg.as_ref(), &[]);
                            rpass.draw(0..3, 0..1);
                        },
                    );
                }
            } else if debug_view.is_gbuffer_only() {
                let pass_name = if use_export_pipeline {
                    "debug_resolve_export_pass"
                } else {
                    "debug_resolve_pass"
                };
                // Reads G-Buffer ONLY -> RenderGraph automatically culls Froxel, Hi-Z, Hybrid AO, Deferred PBR & GI/SSR!
                graph.add_pass(
                    pass_name,
                    RgPassFlags::NONE,
                    |pb| {
                        pb.sample_tex(gbuf.albedo)
                            .sample_tex(gbuf.normal)
                            .sample_tex(gbuf.depth)
                            .sample_tex(gbuf.pbr)
                            .sample_tex(gbuf.mat_kind)
                            .color_target(output_tex);
                    },
                    move |ctx| {
                        let keys = [
                            PhysicalBindingKey::buffer(res.ids.cam_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                            ctx.resources.tex_binding_key(gbuf.albedo),
                            ctx.resources.tex_binding_key(gbuf.normal),
                            ctx.resources.tex_binding_key(gbuf.depth),
                            ctx.resources.tex_binding_key(gbuf.pbr),
                            ctx.resources.tex_binding_key(gbuf.mat_kind),
                        ];
                        let bg = ctx.bind_cache.get_or_create(
                            res.debug_resolve_layout_key,
                            &keys,
                            || {
                                make_debug_resolve_bg(
                                    ctx.device,
                                    &res.debug_resolve_bgl,
                                    &res.cam_buf,
                                    &res.style_buf,
                                    ctx.resources.texture_view(gbuf.albedo),
                                    ctx.resources.texture_view(gbuf.normal),
                                    ctx.resources.texture_view(gbuf.depth),
                                    ctx.resources.texture_view(gbuf.pbr),
                                    ctx.resources.texture_view(gbuf.mat_kind),
                                )
                            },
                        );
                        let pipeline = if use_export_pipeline {
                            &res.export_debug_resolve_pipeline
                        } else {
                            &res.debug_resolve_pipeline
                        };
                        let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some(pass_name),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(output_tex),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(pipeline);
                        rpass.set_bind_group(0, bg.as_ref(), &[]);
                        rpass.draw(0..3, 0..1);
                    },
                );
            } else {
                // Single-mode Lighting / AO / GI / Reflections / Exposure / NaN / Volume DebugView Resolve
                // Only declares the exact source texture needed -> preserves RenderGraph surgical pass culling!
                let src_tex = if debug_view.is_direct_only() {
                    lighting.direct_hdr
                } else if debug_view.is_ao_only() {
                    lighting.ao_bent
                } else if debug_view.is_volume_debug() {
                    lighting.vol_debug.unwrap_or(lighting.scene_hdr)
                } else {
                    lighting.scene_hdr
                };
                let pass_name = if use_export_pipeline {
                    "lighting_debug_resolve_export_pass"
                } else {
                    "lighting_debug_resolve_pass"
                };
                graph.add_pass(
                    pass_name,
                    RgPassFlags::NONE,
                    |pb| {
                        pb.sample_tex(gbuf.albedo)
                            .sample_tex(gbuf.normal)
                            .sample_tex(gbuf.pbr)
                            .sample_tex(src_tex)
                            .color_target(output_tex);
                    },
                    move |ctx| {
                        let dummy_key = PhysicalBindingKey::texture(res.ids.black_dummy_tex, 0);
                        let keys = [
                            PhysicalBindingKey::buffer(res.ids.style_buf, 0),
                            PhysicalBindingKey::buffer(res.ids.lighting_buf, 0),
                            ctx.resources.tex_binding_key(gbuf.albedo),
                            ctx.resources.tex_binding_key(gbuf.normal),
                            ctx.resources.tex_binding_key(gbuf.pbr),
                            ctx.resources.tex_binding_key(src_tex),
                            dummy_key,
                            dummy_key,
                            dummy_key,
                        ];
                        let bg = ctx.bind_cache.get_or_create(
                            res.lighting_debug_layout_key,
                            &keys,
                            || {
                                make_lighting_debug_bg(
                                    ctx.device,
                                    &res.lighting_debug_bgl,
                                    &res.style_buf,
                                    &res.lighting_buf,
                                    ctx.resources.texture_view(gbuf.albedo),
                                    ctx.resources.texture_view(gbuf.normal),
                                    ctx.resources.texture_view(gbuf.pbr),
                                    ctx.resources.texture_view(src_tex),
                                    &res.black_dummy_view,
                                    &res.black_dummy_view,
                                    &res.black_dummy_view,
                                )
                            },
                        );
                        let pipeline = if use_export_pipeline {
                            &res.export_lighting_debug_pipeline
                        } else {
                            &res.lighting_debug_pipeline
                        };
                        let mut rpass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some(pass_name),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: ctx.resources.texture_view(output_tex),
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        rpass.set_pipeline(pipeline);
                        rpass.set_bind_group(0, bg.as_ref(), &[]);
                        rpass.draw(0..3, 0..1);
                    },
                );
            }
    }

    /// Encode full RenderGraph frame (Project -> Sort -> 7-RT G-Buffer -> Phase 3 Shadows/Froxel/Hi-Z/SurfelGI/AO/DirectPBR/GI+SSR -> Resolve).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        pool: &GpuSplatPool,
        cpu_splats_for_cpu_sort: &[SplatGpu],
        camera: &OrbitCamera,
        settings: &RenderSettings,
        elapsed_time: f32,
    ) {
        let prep = self.prepare_frame_inputs(
            device,
            queue,
            pool,
            cpu_splats_for_cpu_sort,
            camera,
            settings,
            elapsed_time,
            settings.pixel_scale,
        );
        self.encode_pending_rtt_ui(device, queue, encoder);

        let vw = self.virtual_w;
        let vh = self.virtual_h;
        let res = &self.res;
        let dyn_tex = &self.dynamic_textures;
        let tex_surf = &self.textured_surface_res;
        let custom_graphs = &self.custom_graphs;
        let cpu_buf = &self.cpu_sort_staging_buf;
        let cpu_gen = self.cpu_sort_staging_gen;
        let shadows = ShadowMapBundle {
            dir_tex: &self.dir_shadow_tex,
            dir_view: &self.dir_shadow_view,
            dir_static_tex: &self.dir_shadow_static_tex,
            dir_static_view: &self.dir_shadow_static_view,
            dir_gen: self.dir_shadow_gen,
            dir_res: self.dir_shadow_res,
            local_tex: &self.local_shadow_atlas_tex,
            local_view: &self.local_shadow_atlas_view,
            local_static_tex: &self.local_shadow_static_tex,
            local_static_view: &self.local_shadow_static_view,
        };
        let surfel_vol_a = &self.surfel_vol_a;
        let surfel_vol_b = &self.surfel_vol_b;
        let wrc_targets = &self.wrc_targets;
        let vol_pool = &self.vol_pool;

        let mut graph = RenderGraphBuilder::new();
        let out_w_live = vw * settings.pixel_scale.max(1);
        let out_h_live = vh * settings.pixel_scale.max(1);
        graph.blackboard_mut().insert(FrameResolutionConfig {
            shadow_res: shadows.dir_res,
            virtual_w: vw,
            virtual_h: vh,
            output_w: out_w_live,
            output_h: out_h_live,
            pixel_scale: settings.pixel_scale.max(1),
        });

        let (mut gbuf, imported) = Self::build_geometry_passes(
            res,
            cpu_buf,
            cpu_gen,
            &mut graph,
            pool,
            prep.render_w,
            prep.render_h,
            prep.cpu_draw_count,
            prep.sh_eval_active,
            prep.normal_filter_mode,
            prep.opaque_earlyz_active,
            prep.cluster_cull_active,
            Some((custom_graphs, dyn_tex)),
        );
        if !tex_surf.prepared_draws.is_empty() {
            Self::build_textured_surface_geometry_passes(
                res,
                dyn_tex,
                tex_surf,
                &mut graph,
                gbuf,
                prep.render_w,
                prep.render_h,
            );
        }
        if custom_graphs.has_enabled_hook(CustomRenderHook::AfterGeometry) {
            let mut gbuf_slots = HookTexSlots {
                gbuf_albedo: Some(gbuf.albedo),
                gbuf_normal: Some(gbuf.normal),
                gbuf_depth: Some(gbuf.depth),
                gbuf_pbr: Some(gbuf.pbr),
                gbuf_mat_kind: Some(gbuf.mat_kind),
                gbuf_instance: Some(gbuf.instance_id),
                ..Default::default()
            };
            custom_graphs.inject_hook_passes(
                &mut graph,
                CustomRenderHook::AfterGeometry,
                &mut gbuf_slots,
                &res.cam_buf,
                res.ids.cam_buf,
                dyn_tex,
                prep.render_w,
                prep.render_h,
                out_w_live,
                out_h_live,
            );
            if let Some(t) = gbuf_slots.gbuf_albedo {
                gbuf.albedo = t;
            }
            if let Some(t) = gbuf_slots.gbuf_normal {
                gbuf.normal = t;
            }
            if let Some(t) = gbuf_slots.gbuf_depth {
                gbuf.depth = t;
            }
        }
        let mut lighting = Self::build_phase3_lighting_and_gi_passes(
            res,
            shadows,
            surfel_vol_a,
            surfel_vol_b,
            wrc_targets,
            vol_pool,
            &mut graph,
            gbuf,
            Some(imported),
            imported.materials,
            &prep,
            prep.render_w,
            prep.render_h,
            settings.debug_view,
            true,
            Some((tex_surf, dyn_tex)),
        );
        if custom_graphs.has_enabled_hook(CustomRenderHook::AfterLighting) {
            let mut light_slots = HookTexSlots {
                scene_hdr: Some(lighting.scene_hdr),
                gbuf_albedo: Some(gbuf.albedo),
                gbuf_normal: Some(gbuf.normal),
                gbuf_depth: Some(gbuf.depth),
                gbuf_pbr: Some(gbuf.pbr),
                gbuf_mat_kind: Some(gbuf.mat_kind),
                gbuf_instance: Some(gbuf.instance_id),
                ..Default::default()
            };
            custom_graphs.inject_hook_passes(
                &mut graph,
                CustomRenderHook::AfterLighting,
                &mut light_slots,
                &res.cam_buf,
                res.ids.cam_buf,
                dyn_tex,
                prep.render_w,
                prep.render_h,
                out_w_live,
                out_h_live,
            );
            if let Some(t) = light_slots.scene_hdr {
                lighting.scene_hdr = t;
            }
        }

        let output_tex = graph.import_texture(
            "frame_output_view",
            ExternalTexture::view_only(
                output_view,
                res.ids.output_view,
                vw * settings.pixel_scale.max(1),
                vh * settings.pixel_scale.max(1),
                res.output_format,
            ),
        );
        let bloom_kernel_refs = BloomKernelGpuRefs {
            src_buf: &self.bloom_kernel_src_buf,
            src_gen: self.bloom_kernel_src_gen,
            freq_buf: &self.bloom_kernel_freq_buf,
            freq_gen: self.bloom_kernel_freq_gen,
            energy_buf: &self.bloom_kernel_energy_buf,
        };
        let painterly_hist_refs = self
            .painterly_history
            .as_ref()
            .filter(|_| {
                settings.pipeline_mode == StylizationPipelineMode::PainterlyImpasto
                    && settings.painterly.history_enabled
                    && settings.debug_view == DebugView::Final
            })
            .map(|p| p.gpu_refs());
        let temporal_hist_refs = self
            .temporal_history
            .as_ref()
            .filter(|_| {
                matches!(
                    prep.upscaler_mode,
                    UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
                ) && settings.debug_view == DebugView::Final
                    && prep.compare_mode == DebugCompareMode::Single
            })
            .map(|h| h.gpu_refs());
        Self::build_resolve_pass(
            res,
            bloom_kernel_refs,
            painterly_hist_refs,
            temporal_hist_refs,
            &mut graph,
            gbuf,
            lighting,
            Some(imported),
            imported.materials,
            output_tex,
            &prep,
            vw,
            vh,
            settings.debug_view,
            false,
            true,
            Some((custom_graphs, dyn_tex)),
        );

        self.res.gpu_profiler.mark_submitted();
        self.res.gpu_profiler.begin_frame(device, queue);
        let exec = graph.execute(
            device,
            queue,
            encoder,
            &mut self.rg_pool,
            &mut self.bind_cache,
            &mut self.extracted,
        );
        self.res.gpu_profiler.end_frame(encoder);
        if prep.cluster_cull_active {
            self.res.cluster_culler.finish_frame();
        }
        self.last_graph_stats = exec.graph_stats;
        self.last_pool_stats = exec.pool_stats;
        if settings.pipeline_mode == StylizationPipelineMode::PainterlyImpasto
            && settings.painterly.history_enabled
            && settings.debug_view == DebugView::Final
        {
            if let Some(ref mut p) = self.painterly_history {
                p.advance();
            }
        }
        if matches!(
            prep.upscaler_mode,
            UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
        ) && settings.debug_view == DebugView::Final
            && prep.compare_mode == DebugCompareMode::Single
        {
            if let Some(ref mut th) = self.temporal_history {
                th.advance();
            }
        }
        self.temporal_frame_idx = self.temporal_frame_idx.wrapping_add(1);
        pool.encode_snapshot_prev_instances(encoder);

        if !self.pending_ui_verts.is_empty() && !self.pending_ui_indices.is_empty() {
            self.ui_overlay_live.render(
                device,
                queue,
                encoder,
                output_view,
                &self.pending_ui_verts,
                &self.pending_ui_indices,
            );
        }
    }

    /// Render a secondary scene camera directly into a named `DynamicTexturePool` slot (`Rgba8UnormSrgb`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_sub_camera_to_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        slot: &str,
        pool: &GpuSplatPool,
        cpu_splats_for_cpu_sort: &[SplatGpu],
        camera: &OrbitCamera,
        settings: &RenderSettings,
        elapsed_time: f32,
    ) {
        let vw = self.virtual_w;
        let vh = self.virtual_h;
        if self
            .dynamic_textures
            .ensure_slot(device, slot, vw, vh, DynamicTextureFormat::Rgba8UnormSrgb)
            .is_err()
        {
            return;
        }
        let saved_vp = self.prev_view_proj;
        let saved_eye = self.prev_cam_eye;
        let saved_fwd = self.prev_cam_forward;
        let saved_jitter = self.prev_jitter_px;
        let saved_mode = self.prev_upscaler_mode;
        let saved_rdims = self.prev_render_dims;
        let saved_has_prev = self.has_prev_frame;
        let saved_wrc_ping = self.wrc_ping;
        let saved_wrc_ready = self.wrc_ready;
        let saved_prev_wrc_bounds = self.prev_wrc_bounds;
        let saved_wrc_far_ping = self.wrc_far_ping;
        let saved_wrc_far_ready = self.wrc_far_ready;
        let saved_wrc_far_cursor = self.wrc_far_slice_cursor;
        let saved_gi_static = self.gi_static_frames;
        let saved_gi_burst = self.gi_burst_frames;
        let saved_gi_sig = self.last_gi_scene_sig;
        let saved_gi_pool = self.last_gi_pool_gen;
        let mut prep = self.prepare_frame_inputs(
            device,
            queue,
            pool,
            cpu_splats_for_cpu_sort,
            camera,
            settings,
            elapsed_time,
            1,
        );
        self.prev_view_proj = saved_vp;
        self.prev_cam_eye = saved_eye;
        self.prev_cam_forward = saved_fwd;
        self.prev_jitter_px = saved_jitter;
        self.prev_upscaler_mode = saved_mode;
        self.prev_render_dims = saved_rdims;
        self.has_prev_frame = saved_has_prev;
        self.wrc_ping = saved_wrc_ping;
        self.wrc_ready = saved_wrc_ready;
        self.prev_wrc_bounds = saved_prev_wrc_bounds;
        self.wrc_far_ping = saved_wrc_far_ping;
        self.wrc_far_ready = saved_wrc_far_ready;
        self.wrc_far_slice_cursor = saved_wrc_far_cursor;
        self.gi_static_frames = saved_gi_static;
        self.gi_burst_frames = saved_gi_burst;
        self.last_gi_scene_sig = saved_gi_sig;
        self.last_gi_pool_gen = saved_gi_pool;
        prep.run_world_rc = false;
        prep.wrc_ping = saved_wrc_ping;
        prep.wrc_far_ping = saved_wrc_far_ping;
        prep.far_rc_z_count = 0;

        let res = &self.res;
        let dyn_tex = &self.dynamic_textures;
        let tex_surf = &self.textured_surface_res;
        let Some(slot_entry) = dyn_tex.get(slot) else {
            return;
        };
        let cpu_buf = &self.cpu_sort_staging_buf;
        let cpu_gen = self.cpu_sort_staging_gen;
        let shadows = ShadowMapBundle {
            dir_tex: &self.dir_shadow_tex,
            dir_view: &self.dir_shadow_view,
            dir_static_tex: &self.dir_shadow_static_tex,
            dir_static_view: &self.dir_shadow_static_view,
            dir_gen: self.dir_shadow_gen,
            dir_res: self.dir_shadow_res,
            local_tex: &self.local_shadow_atlas_tex,
            local_view: &self.local_shadow_atlas_view,
            local_static_tex: &self.local_shadow_static_tex,
            local_static_view: &self.local_shadow_static_view,
        };
        let surfel_vol_a = &self.surfel_vol_a;
        let surfel_vol_b = &self.surfel_vol_b;
        let wrc_targets = &self.wrc_targets;
        let vol_pool = &self.vol_pool;

        let mut graph = RenderGraphBuilder::new();
        graph.blackboard_mut().insert(FrameResolutionConfig {
            shadow_res: shadows.dir_res,
            virtual_w: vw,
            virtual_h: vh,
            output_w: vw,
            output_h: vh,
            pixel_scale: 1,
        });

        let (gbuf, imported) = Self::build_geometry_passes(
            res,
            cpu_buf,
            cpu_gen,
            &mut graph,
            pool,
            vw,
            vh,
            prep.cpu_draw_count,
            prep.sh_eval_active,
            prep.normal_filter_mode,
            prep.opaque_earlyz_active,
            prep.cluster_cull_active,
            None,
        );
        if !tex_surf.prepared_draws.is_empty() {
            Self::build_textured_surface_geometry_passes(
                res,
                dyn_tex,
                tex_surf,
                &mut graph,
                gbuf,
                vw,
                vh,
            );
        }
        let lighting = Self::build_phase3_lighting_and_gi_passes(
            res,
            shadows,
            surfel_vol_a,
            surfel_vol_b,
            wrc_targets,
            vol_pool,
            &mut graph,
            gbuf,
            Some(imported),
            imported.materials,
            &prep,
            vw,
            vh,
            settings.debug_view,
            false,
            Some((tex_surf, dyn_tex)),
        );
        let target_tex = graph.import_texture(
            "sub_cam_dyn_target",
            ExternalTexture::view_only(
                &slot_entry.view,
                slot_entry.physical_id,
                vw,
                vh,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            )
            .with_generation(slot_entry.generation),
        );
        let bloom_kernel_refs = BloomKernelGpuRefs {
            src_buf: &self.bloom_kernel_src_buf,
            src_gen: self.bloom_kernel_src_gen,
            freq_buf: &self.bloom_kernel_freq_buf,
            freq_gen: self.bloom_kernel_freq_gen,
            energy_buf: &self.bloom_kernel_energy_buf,
        };
        Self::build_resolve_pass(
            res,
            bloom_kernel_refs,
            None,
            None,
            &mut graph,
            gbuf,
            lighting,
            Some(imported),
            imported.materials,
            target_tex,
            &prep,
            vw,
            vh,
            settings.debug_view,
            true,
            false,
            None,
        );
        let _ = graph.execute(
            device,
            queue,
            encoder,
            &mut self.rg_pool,
            &mut self.bind_cache,
            &mut self.extracted,
        );
        if prep.cluster_cull_active {
            self.res.cluster_culler.finish_frame();
        }
    }

    /// Execute a complete single-submission RenderGraph frame directly into an RGBA8 byte buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame_to_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuSplatPool,
        cpu_splats_for_cpu_sort: &[SplatGpu],
        camera: &OrbitCamera,
        settings: &RenderSettings,
        elapsed_time: f32,
        upscale: u32,
    ) -> (u32, u32, Vec<u8>) {
        let prep = self.prepare_frame_inputs(
            device,
            queue,
            pool,
            cpu_splats_for_cpu_sort,
            camera,
            settings,
            elapsed_time,
            upscale,
        );

        let vw = self.virtual_w;
        let vh = self.virtual_h;
        let out_w = vw * upscale.max(1);
        let out_h = vh * upscale.max(1);

        let unpadded_bpr = out_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rg_frame_readback"),
            size: (padded_bpr * out_h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_id = PhysicalId::next();

        let ui_idx_count = if !self.pending_ui_verts.is_empty() && !self.pending_ui_indices.is_empty()
        {
            self.ui_overlay_export.upload(
                device,
                queue,
                &self.pending_ui_verts,
                &self.pending_ui_indices,
            )
        } else {
            0
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rg_frame_to_rgba8_encoder"),
        });
        self.encode_pending_rtt_ui(device, queue, &mut encoder);

        let ui_overlay_export = &self.ui_overlay_export;
        let res = &self.res;
        let dyn_tex = &self.dynamic_textures;
        let tex_surf = &self.textured_surface_res;
        let custom_graphs = &self.custom_graphs;
        let cpu_buf = &self.cpu_sort_staging_buf;
        let cpu_gen = self.cpu_sort_staging_gen;
        let shadows = ShadowMapBundle {
            dir_tex: &self.dir_shadow_tex,
            dir_view: &self.dir_shadow_view,
            dir_static_tex: &self.dir_shadow_static_tex,
            dir_static_view: &self.dir_shadow_static_view,
            dir_gen: self.dir_shadow_gen,
            dir_res: self.dir_shadow_res,
            local_tex: &self.local_shadow_atlas_tex,
            local_view: &self.local_shadow_atlas_view,
            local_static_tex: &self.local_shadow_static_tex,
            local_static_view: &self.local_shadow_static_view,
        };
        let surfel_vol_a = &self.surfel_vol_a;
        let surfel_vol_b = &self.surfel_vol_b;
        let wrc_targets = &self.wrc_targets;
        let vol_pool = &self.vol_pool;

        let mut graph = RenderGraphBuilder::new();
        graph.blackboard_mut().insert(FrameResolutionConfig {
            shadow_res: shadows.dir_res,
            virtual_w: vw,
            virtual_h: vh,
            output_w: out_w,
            output_h: out_h,
            pixel_scale: upscale.max(1),
        });

        let (mut gbuf, imported) = Self::build_geometry_passes(
            res,
            cpu_buf,
            cpu_gen,
            &mut graph,
            pool,
            prep.render_w,
            prep.render_h,
            prep.cpu_draw_count,
            prep.sh_eval_active,
            prep.normal_filter_mode,
            prep.opaque_earlyz_active,
            prep.cluster_cull_active,
            Some((custom_graphs, dyn_tex)),
        );
        if !tex_surf.prepared_draws.is_empty() {
            Self::build_textured_surface_geometry_passes(
                res,
                dyn_tex,
                tex_surf,
                &mut graph,
                gbuf,
                prep.render_w,
                prep.render_h,
            );
        }
        if custom_graphs.has_enabled_hook(CustomRenderHook::AfterGeometry) {
            let mut gbuf_slots = HookTexSlots {
                gbuf_albedo: Some(gbuf.albedo),
                gbuf_normal: Some(gbuf.normal),
                gbuf_depth: Some(gbuf.depth),
                gbuf_pbr: Some(gbuf.pbr),
                gbuf_mat_kind: Some(gbuf.mat_kind),
                gbuf_instance: Some(gbuf.instance_id),
                ..Default::default()
            };
            custom_graphs.inject_hook_passes(
                &mut graph,
                CustomRenderHook::AfterGeometry,
                &mut gbuf_slots,
                &res.cam_buf,
                res.ids.cam_buf,
                dyn_tex,
                prep.render_w,
                prep.render_h,
                out_w,
                out_h,
            );
            if let Some(t) = gbuf_slots.gbuf_albedo {
                gbuf.albedo = t;
            }
            if let Some(t) = gbuf_slots.gbuf_normal {
                gbuf.normal = t;
            }
            if let Some(t) = gbuf_slots.gbuf_depth {
                gbuf.depth = t;
            }
        }
        let mut lighting = Self::build_phase3_lighting_and_gi_passes(
            res,
            shadows,
            surfel_vol_a,
            surfel_vol_b,
            wrc_targets,
            vol_pool,
            &mut graph,
            gbuf,
            Some(imported),
            imported.materials,
            &prep,
            prep.render_w,
            prep.render_h,
            settings.debug_view,
            true,
            Some((tex_surf, dyn_tex)),
        );
        if custom_graphs.has_enabled_hook(CustomRenderHook::AfterLighting) {
            let mut light_slots = HookTexSlots {
                scene_hdr: Some(lighting.scene_hdr),
                gbuf_albedo: Some(gbuf.albedo),
                gbuf_normal: Some(gbuf.normal),
                gbuf_depth: Some(gbuf.depth),
                gbuf_pbr: Some(gbuf.pbr),
                gbuf_mat_kind: Some(gbuf.mat_kind),
                gbuf_instance: Some(gbuf.instance_id),
                ..Default::default()
            };
            custom_graphs.inject_hook_passes(
                &mut graph,
                CustomRenderHook::AfterLighting,
                &mut light_slots,
                &res.cam_buf,
                res.ids.cam_buf,
                dyn_tex,
                prep.render_w,
                prep.render_h,
                out_w,
                out_h,
            );
            if let Some(t) = light_slots.scene_hdr {
                lighting.scene_hdr = t;
            }
        }

        let export_tex = graph.create_texture(RgTextureDesc::d2(
            "rg_export_rgba8_srgb",
            out_w,
            out_h,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ));
        let bloom_kernel_refs = BloomKernelGpuRefs {
            src_buf: &self.bloom_kernel_src_buf,
            src_gen: self.bloom_kernel_src_gen,
            freq_buf: &self.bloom_kernel_freq_buf,
            freq_gen: self.bloom_kernel_freq_gen,
            energy_buf: &self.bloom_kernel_energy_buf,
        };
        let painterly_hist_refs = self
            .painterly_history
            .as_ref()
            .filter(|_| {
                settings.pipeline_mode == StylizationPipelineMode::PainterlyImpasto
                    && settings.painterly.history_enabled
                    && settings.debug_view == DebugView::Final
            })
            .map(|p| p.gpu_refs());
        let temporal_hist_refs = self
            .temporal_history
            .as_ref()
            .filter(|_| {
                matches!(
                    prep.upscaler_mode,
                    UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
                ) && settings.debug_view == DebugView::Final
                    && prep.compare_mode == DebugCompareMode::Single
            })
            .map(|h| h.gpu_refs());
        Self::build_resolve_pass(
            res,
            bloom_kernel_refs,
            painterly_hist_refs,
            temporal_hist_refs,
            &mut graph,
            gbuf,
            lighting,
            Some(imported),
            imported.materials,
            export_tex,
            &prep,
            vw,
            vh,
            settings.debug_view,
            true,
            true,
            Some((custom_graphs, dyn_tex)),
        );

        if ui_idx_count > 0 && settings.debug_view == DebugView::Final {
            graph.add_pass(
                "ui_overlay_export",
                RgPassFlags::NEVER_CULL,
                |pb| {
                    pb.color_target_blend(export_tex);
                },
                move |ctx| {
                    let view = ctx.resources.texture_view(export_tex);
                    ui_overlay_export.encode_pass(ctx.encoder, view, ui_idx_count);
                },
            );
        }

        let rb_handle = graph.import_buffer("rg_frame_readback", &readback, rb_id, 0);
        graph.add_pass(
            "export_readback_copy",
            RgPassFlags::NEVER_CULL,
            |pb| {
                pb.copy_src_tex(export_tex).copy_dst_buf(rb_handle);
            },
            move |ctx| {
                let tex = ctx
                    .resources
                    .texture(export_tex)
                    .expect("Transient export texture must have backing wgpu::Texture");
                ctx.encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: ctx.resources.buffer(rb_handle),
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded_bpr),
                            rows_per_image: Some(out_h),
                        },
                    },
                    wgpu::Extent3d {
                        width: out_w,
                        height: out_h,
                        depth_or_array_layers: 1,
                    },
                );
            },
        );

        let exec = graph.execute(
            device,
            queue,
            &mut encoder,
            &mut self.rg_pool,
            &mut self.bind_cache,
            &mut self.extracted,
        );
        if prep.cluster_cull_active {
            self.res.cluster_culler.finish_frame();
        }
        self.last_graph_stats = exec.graph_stats;
        self.last_pool_stats = exec.pool_stats;
        if settings.pipeline_mode == StylizationPipelineMode::PainterlyImpasto
            && settings.painterly.history_enabled
            && settings.debug_view == DebugView::Final
        {
            if let Some(ref mut p) = self.painterly_history {
                p.advance();
            }
        }
        if matches!(
            prep.upscaler_mode,
            UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
        ) && settings.debug_view == DebugView::Final
            && prep.compare_mode == DebugCompareMode::Single
        {
            if let Some(ref mut th) = self.temporal_history {
                th.advance();
            }
        }
        self.temporal_frame_idx = self.temporal_frame_idx.wrapping_add(1);
        pool.encode_snapshot_prev_instances(&mut encoder);

        queue.submit(Some(encoder.finish()));
        self.res.gpu_profiler.mark_submitted();
        let pixels = readback_rgba8_rows(device, &readback, out_h, unpadded_bpr, padded_bpr);
        (out_w, out_h, pixels)
    }

    /// Re-resolve ONLY Pass 5 against already-extracted virtual G-Buffer textures with a different
    /// `DebugView` (avoids 4x geometry projection/rasterization in `render_diagnostic_passes`).
    pub fn render_retained_debug_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_settings: &RenderSettings,
        debug_view: DebugView,
        upscale: u32,
    ) -> (u32, u32, Vec<u8>) {
        let mut s = base_settings.clone();
        s.debug_view = debug_view;
        let (total, padded) = self.last_splat_counts;
        let style_u = s.to_uniform(total, padded);
        let mut style_final_u = style_u;
        style_final_u.counts_debug[2] = DebugView::Final as u32;
        queue.write_buffer(&self.res.style_buf, 0, bytemuck::bytes_of(&style_u));
        queue.write_buffer(
            &self.res.style_final_buf,
            0,
            bytemuck::bytes_of(&style_final_u),
        );

        let (Some(rt_alb), Some(rt_n), Some(rt_d), Some(rt_pbr), Some(rt_mk)) = (
            self.extracted.get(ExtractionSlot::GBufAlbedo).cloned(),
            self.extracted.get(ExtractionSlot::GBufNormal).cloned(),
            self.extracted.get(ExtractionSlot::GBufDepth).cloned(),
            self.extracted.get(ExtractionSlot::GBufPbr).cloned(),
            self.extracted.get(ExtractionSlot::GBufMatKind).cloned(),
        ) else {
            let out_w = self.virtual_w * upscale.max(1);
            let out_h = self.virtual_h * upscale.max(1);
            return (out_w, out_h, vec![0u8; (out_w * out_h * 4) as usize]);
        };

        let out_w = rt_alb.width * upscale.max(1);
        let out_h = rt_alb.height * upscale.max(1);
        let unpadded_bpr = out_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rg_retained_debug_readback"),
            size: (padded_bpr * out_h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_id = PhysicalId::next();

        let rt_hdr = self.extracted.get(ExtractionSlot::SceneHdr).cloned();
        let rt_vol_debug = self.extracted.get(EXTRACTION_VOL_DEBUG).cloned();
        let rt_direct = self.extracted.get(EXTRACTION_DIRECT_HDR).cloned();
        let rt_ao = self.extracted.get(EXTRACTION_AO_BENT).cloned();

        let res = &self.res;
        let mat_buf = &self.retained_materials_buf;
        let mat_ver = self.retained_materials_write_ver;
        let shadows = ShadowMapBundle {
            dir_tex: &self.dir_shadow_tex,
            dir_view: &self.dir_shadow_view,
            dir_static_tex: &self.dir_shadow_static_tex,
            dir_static_view: &self.dir_shadow_static_view,
            dir_gen: self.dir_shadow_gen,
            dir_res: self.dir_shadow_res,
            local_tex: &self.local_shadow_atlas_tex,
            local_view: &self.local_shadow_atlas_view,
            local_static_tex: &self.local_shadow_static_tex,
            local_static_view: &self.local_shadow_static_view,
        };
        let surfel_vol_a = &self.surfel_vol_a;
        let surfel_vol_b = &self.surfel_vol_b;
        let wrc_targets = &self.wrc_targets;
        let vol_pool = &self.vol_pool;
        let retained_prep = FramePrep {
            cpu_draw_count: None,
            dir_jobs: Vec::new(),
            local_jobs: Vec::new(),
            shadow_dirty: false,
            shadow_static_dirty: false,
            shadow_static_ranges: Vec::new(),
            shadow_dynamic_ranges: Vec::new(),
            run_surfel_gi: false,
            surfel_update_mask: 0,
            run_world_rc: false,
            surfel_ping: self.surfel_ping,
            wrc_ping: self.wrc_ping,
            wrc_far_ping: self.wrc_far_ping,
            far_rc_z_count: 0,
            splat_count: self.last_splat_counts.0,
            cluster_count: 0,
            lut_dirty: self.lut_never_baked,
            bloom_active: self.last_bloom_active || debug_view == DebugView::Bloom,
            bloom_kernel_dirty: self.bloom_kernel_never_baked
                && (self.last_bloom_active || debug_view == DebugView::Bloom),
            bloom_roi: self.last_bloom_roi,
            volumes_active: self.last_volumes_active,
            fog_active: self.last_fog_active,
            vol_shadows_dirty: false,
            vol_shadow_slot_count: self.vol_pool.vol_shadow_slot_count,
            vol_shadow_max_res: 256,
            sim_fluid_active: false,
            sim_mpm_active: false,
            sim_needs_clear: false,
            sim_in_ping: self.vol_sim_ping,
            sim_after_fluid_ping: self.vol_sim_ping,
            sim_final_ping: self.vol_sim_ping,
            vol_splats_active: false,
            vol_splat_blend: VolSplatBlendMode::Auto,
            vol_shadow_slot_rects: Vec::new(),
            compare_mode: DebugCompareMode::Single,
            pipeline_mode: self.last_pipeline_mode,
            normal_filter_mode: NormalFilterMode::ScreenBilateral,
            opaque_earlyz_active: false,
            cluster_cull_active: false,
            glyph_ascii_atlas_slot: String::new(),
            dir_cookie_slot: String::new(),
            sh_eval_active: false,
            render_w: rt_alb.width,
            render_h: rt_alb.height,
            upscaler_mode: UpscalerMode::Off,
            rcas_active: false,
            dof_mode: DofMode::Off,
            dof_stage: DofStage::PreStylizeHdr,
            output_w: out_w,
            output_h: out_h,
        };

        let mut graph = RenderGraphBuilder::new();
        let gbuf = SceneGBuffer {
            albedo: graph.import_texture("retained_albedo", ExternalTexture::retained(&rt_alb)),
            normal: graph.import_texture("retained_normal", ExternalTexture::retained(&rt_n)),
            depth: graph.import_texture("retained_depth", ExternalTexture::retained(&rt_d)),
            pbr: graph.import_texture("retained_pbr", ExternalTexture::retained(&rt_pbr)),
            mat_kind: graph.import_texture("retained_mat_kind", ExternalTexture::retained(&rt_mk)),
            instance_id: RgTextureId(u32::MAX),
            velocity: RgTextureId(u32::MAX),
        };
        let mat_handle = graph.import_buffer(
            "retained_materials",
            mat_buf,
            res.ids.retained_materials,
            mat_ver,
        );

        let lighting = if debug_view.is_gbuffer_only() {
            Phase3LightingOutputs {
                direct_hdr: RgTextureId(u32::MAX),
                ao_bent: RgTextureId(u32::MAX),
                scene_hdr: RgTextureId(u32::MAX),
                vol_debug: None,
                debug_branch_src: None,
            }
        } else if debug_view == DebugView::Final && self.last_debug_view == DebugView::Final {
            if let Some(ref hdr) = rt_hdr {
                let scene_hdr =
                    graph.import_texture("retained_scene_hdr", ExternalTexture::retained(hdr));
                Phase3LightingOutputs {
                    direct_hdr: RgTextureId(u32::MAX),
                    ao_bent: RgTextureId(u32::MAX),
                    scene_hdr,
                    vol_debug: None,
                    debug_branch_src: None,
                }
            } else {
                Self::build_phase3_lighting_and_gi_passes(
                    res,
                    shadows,
                    surfel_vol_a,
                    surfel_vol_b,
                    wrc_targets,
                    vol_pool,
                    &mut graph,
                    gbuf,
                    None,
                    mat_handle,
                    &retained_prep,
                    rt_alb.width,
                    rt_alb.height,
                    debug_view,
                    false,
                    None,
                )
            }
        } else if debug_view == DebugView::Shadows {
            if let Some(ref dh) = rt_direct {
                let direct_hdr =
                    graph.import_texture("retained_direct_hdr", ExternalTexture::retained(dh));
                Phase3LightingOutputs {
                    direct_hdr,
                    ao_bent: RgTextureId(u32::MAX),
                    scene_hdr: RgTextureId(u32::MAX),
                    vol_debug: None,
                    debug_branch_src: None,
                }
            } else {
                Self::build_phase3_lighting_and_gi_passes(
                    res,
                    shadows,
                    surfel_vol_a,
                    surfel_vol_b,
                    wrc_targets,
                    vol_pool,
                    &mut graph,
                    gbuf,
                    None,
                    mat_handle,
                    &retained_prep,
                    rt_alb.width,
                    rt_alb.height,
                    debug_view,
                    false,
                    None,
                )
            }
        } else if debug_view.is_ao_only() {
            if let Some(ref ao) = rt_ao {
                let ao_bent =
                    graph.import_texture("retained_ao_bent", ExternalTexture::retained(ao));
                Phase3LightingOutputs {
                    direct_hdr: RgTextureId(u32::MAX),
                    ao_bent,
                    scene_hdr: RgTextureId(u32::MAX),
                    vol_debug: None,
                    debug_branch_src: None,
                }
            } else {
                Self::build_phase3_lighting_and_gi_passes(
                    res,
                    shadows,
                    surfel_vol_a,
                    surfel_vol_b,
                    wrc_targets,
                    vol_pool,
                    &mut graph,
                    gbuf,
                    None,
                    mat_handle,
                    &retained_prep,
                    rt_alb.width,
                    rt_alb.height,
                    debug_view,
                    false,
                    None,
                )
            }
        } else if debug_view.is_volume_debug() {
            if let Some(ref vd) = rt_vol_debug {
                let vol_debug =
                    graph.import_texture("retained_vol_debug", ExternalTexture::retained(vd));
                Phase3LightingOutputs {
                    direct_hdr: RgTextureId(u32::MAX),
                    ao_bent: RgTextureId(u32::MAX),
                    scene_hdr: vol_debug,
                    vol_debug: Some(vol_debug),
                    debug_branch_src: None,
                }
            } else {
                Self::build_phase3_lighting_and_gi_passes(
                    res,
                    shadows,
                    surfel_vol_a,
                    surfel_vol_b,
                    wrc_targets,
                    vol_pool,
                    &mut graph,
                    gbuf,
                    None,
                    mat_handle,
                    &retained_prep,
                    rt_alb.width,
                    rt_alb.height,
                    debug_view,
                    false,
                    None,
                )
            }
        } else {
            Self::build_phase3_lighting_and_gi_passes(
                res,
                shadows,
                surfel_vol_a,
                surfel_vol_b,
                wrc_targets,
                vol_pool,
                &mut graph,
                gbuf,
                None,
                mat_handle,
                &retained_prep,
                rt_alb.width,
                rt_alb.height,
                debug_view,
                false,
                None,
            )
        };

        let export_tex = graph.create_texture(RgTextureDesc::d2(
            "rg_debug_rgba8_srgb",
            out_w,
            out_h,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ));
        let bloom_kernel_refs = BloomKernelGpuRefs {
            src_buf: &self.bloom_kernel_src_buf,
            src_gen: self.bloom_kernel_src_gen,
            freq_buf: &self.bloom_kernel_freq_buf,
            freq_gen: self.bloom_kernel_freq_gen,
            energy_buf: &self.bloom_kernel_energy_buf,
        };
        Self::build_resolve_pass(
            res,
            bloom_kernel_refs,
            None,
            None,
            &mut graph,
            gbuf,
            lighting,
            None,
            mat_handle,
            export_tex,
            &retained_prep,
            rt_alb.width,
            rt_alb.height,
            debug_view,
            true,
            false,
            None,
        );

        let rb_handle = graph.import_buffer("rg_retained_debug_readback", &readback, rb_id, 0);
        graph.add_pass(
            "debug_readback_copy",
            RgPassFlags::NEVER_CULL,
            |pb| {
                pb.copy_src_tex(export_tex).copy_dst_buf(rb_handle);
            },
            move |ctx| {
                let tex = ctx
                    .resources
                    .texture(export_tex)
                    .expect("Transient export texture must have backing wgpu::Texture");
                ctx.encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: ctx.resources.buffer(rb_handle),
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded_bpr),
                            rows_per_image: Some(out_h),
                        },
                    },
                    wgpu::Extent3d {
                        width: out_w,
                        height: out_h,
                        depth_or_array_layers: 1,
                    },
                );
            },
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rg_retained_debug_encoder"),
        });
        let exec = graph.execute(
            device,
            queue,
            &mut encoder,
            &mut self.rg_pool,
            &mut self.bind_cache,
            &mut self.extracted,
        );
        self.last_graph_stats = exec.graph_stats;
        self.last_pool_stats = exec.pool_stats;

        queue.submit(Some(encoder.finish()));
        self.res.gpu_profiler.mark_submitted();
        let pixels = readback_rgba8_rows(device, &readback, out_h, unpadded_bpr, padded_bpr);
        (out_w, out_h, pixels)
    }

    /// Render the most recently extracted frame into an RGBA8 byte buffer (immutable `&self` API).
    pub fn render_resolved_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upscale: u32,
    ) -> (u32, u32, Vec<u8>) {
        self.render_resolved_rgba8_inner(device, queue, upscale, 0)
    }

    /// Render the most recently extracted frame plus any active retained UI overlay into an RGBA8 buffer.
    /// Used by real-time live screen recording (`post_render_capture`) to capture rendered frames without re-rasterizing geometry.
    pub fn render_resolved_rgba8_with_ui(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upscale: u32,
    ) -> (u32, u32, Vec<u8>) {
        let ui_idx_count =
            if !self.pending_ui_verts.is_empty() && !self.pending_ui_indices.is_empty() {
                self.ui_overlay_export.upload(
                    device,
                    queue,
                    &self.pending_ui_verts,
                    &self.pending_ui_indices,
                )
            } else {
                0
            };
        self.render_resolved_rgba8_inner(device, queue, upscale, ui_idx_count)
    }

    fn render_resolved_rgba8_inner(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upscale: u32,
        ui_idx_count: u32,
    ) -> (u32, u32, Vec<u8>) {
        let (Some(rt_alb), Some(rt_n), Some(rt_d), Some(rt_pbr), Some(rt_mk)) = (
            self.extracted.get(ExtractionSlot::GBufAlbedo),
            self.extracted.get(ExtractionSlot::GBufNormal),
            self.extracted.get(ExtractionSlot::GBufDepth),
            self.extracted.get(ExtractionSlot::GBufPbr),
            self.extracted.get(ExtractionSlot::GBufMatKind),
        ) else {
            let out_w = self.virtual_w * upscale.max(1);
            let out_h = self.virtual_h * upscale.max(1);
            return (out_w, out_h, vec![0u8; (out_w * out_h * 4) as usize]);
        };

        let out_w = rt_alb.width * upscale.max(1);
        let out_h = rt_alb.height * upscale.max(1);

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("png_export_tex"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bpr = out_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_export_readback"),
            size: (padded_bpr * out_h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("png_export_encoder"),
        });

        if self.last_compare_mode == DebugCompareMode::Single
            && matches!(self.last_debug_view, DebugView::Final | DebugView::Clay)
        {
            if let Some(rt_styl) = self.extracted.get(EXTRACTION_STYLIZED_VIRTUAL) {
                let bloom_view = if self.last_bloom_active {
                    self.extracted
                        .get(EXTRACTION_BLOOM)
                        .map(|b| b.view.as_ref())
                        .unwrap_or(&self.res.black_dummy_view)
                } else {
                    &self.res.black_dummy_view
                };
                let comp_bg = make_final_composite_bg(
                    device,
                    &self.res.final_composite_bgl,
                    &self.res.export_composite_buf,
                    rt_styl.view.as_ref(),
                    bloom_view,
                    &self.res.color_lut_view,
                    &self.res.linear_sampler,
                    &self.res.blue_noise_view,
                    rt_mk.view.as_ref(),
                );
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("png_export_final_composite"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&self.res.export_final_composite_pipeline);
                rpass.set_bind_group(0, &comp_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
        } else if self.last_compare_mode == DebugCompareMode::Single
            && self.last_debug_view.is_gbuffer_only()
        {
            let debug_bg = make_debug_resolve_bg(
                device,
                &self.res.debug_resolve_bgl,
                &self.res.cam_buf,
                &self.res.style_buf,
                rt_alb.view.as_ref(),
                rt_n.view.as_ref(),
                rt_d.view.as_ref(),
                rt_pbr.view.as_ref(),
                rt_mk.view.as_ref(),
            );
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("png_export_debug_resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.res.export_debug_resolve_pipeline);
            rpass.set_bind_group(0, &debug_bg, &[]);
            rpass.draw(0..3, 0..1);
        } else {
            let slot = if self.last_debug_view == DebugView::Bloom {
                EXTRACTION_BLOOM
            } else if self.last_debug_view.is_direct_only() {
                EXTRACTION_DIRECT_HDR
            } else if self.last_debug_view.is_ao_only() {
                EXTRACTION_AO_BENT
            } else if self.last_debug_view.is_volume_debug() {
                EXTRACTION_VOL_DEBUG
            } else {
                ExtractionSlot::SceneHdr
            };
            let src_view = self
                .extracted
                .get(slot)
                .map(|r| r.view.as_ref())
                .unwrap_or(&self.res.black_dummy_view);
            let final_view = self
                .extracted
                .get(EXTRACTION_STYLIZED_VIRTUAL)
                .map(|r| r.view.as_ref())
                .unwrap_or(&self.res.black_dummy_view);
            let aux_direct_view = self
                .extracted
                .get(EXTRACTION_DIRECT_HDR)
                .map(|r| r.view.as_ref())
                .unwrap_or(&self.res.black_dummy_view);
            let aux_ao_view = self
                .extracted
                .get(EXTRACTION_AO_BENT)
                .map(|r| r.view.as_ref())
                .unwrap_or(&self.res.black_dummy_view);
            let bg = make_lighting_debug_bg(
                device,
                &self.res.lighting_debug_bgl,
                &self.res.style_buf,
                &self.res.lighting_buf,
                rt_alb.view.as_ref(),
                rt_n.view.as_ref(),
                rt_pbr.view.as_ref(),
                src_view,
                final_view,
                aux_direct_view,
                aux_ao_view,
            );
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("png_export_lighting_debug"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.res.export_lighting_debug_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        if ui_idx_count > 0 && self.last_debug_view == DebugView::Final {
            self.ui_overlay_export
                .encode_pass(&mut encoder, &view, ui_idx_count);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(out_h),
                },
            },
            wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let pixels = readback_rgba8_rows(device, &readback, out_h, unpadded_bpr, padded_bpr);
        (out_w, out_h, pixels)
    }

    pub fn export_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
        upscale: u32,
    ) -> Result<(u32, u32), String> {
        let (out_w, out_h, pixels) = self.render_resolved_rgba8(device, queue, upscale);
        save_rgba8_png(path, &pixels, out_w, out_h)?;
        Ok((out_w, out_h))
    }

    /// Execute a full RenderGraph frame directly to a PNG file on disk (single submission, no dummy view).
    #[allow(clippy::too_many_arguments)]
    pub fn export_frame_png(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuSplatPool,
        cpu_splats_for_cpu_sort: &[SplatGpu],
        camera: &OrbitCamera,
        settings: &RenderSettings,
        elapsed_time: f32,
        upscale: u32,
        path: &Path,
    ) -> Result<(u32, u32), String> {
        let (out_w, out_h, pixels) = self.render_frame_to_rgba8(
            device,
            queue,
            pool,
            cpu_splats_for_cpu_sort,
            camera,
            settings,
            elapsed_time,
            upscale,
        );
        save_rgba8_png(path, &pixels, out_w, out_h)?;
        Ok((out_w, out_h))
    }

    /// 1x1 GPU pixel pick reading Octahedral WorldNormal from RT1 (`Rg16Float`), linear depth
    /// from RT2 (`R32Float`), ramp_id from RT3 (`Rgba8Uint`), outline_group_id from RT4 (`Rg16Uint`),
    /// and `instance_idx + 1` from RT5 (`R32Uint` -> O(1) lookup to exact 64-bit `EntityId`).
    pub fn pick_virtual_pixel(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vx: u32,
        vy: u32,
    ) -> PixelPickResult {
        let (Some(rt_n), Some(rt_d), Some(rt_pbr), Some(rt_mk), Some(rt_inst)) = (
            self.extracted.get(ExtractionSlot::GBufNormal),
            self.extracted.get(ExtractionSlot::GBufDepth),
            self.extracted.get(ExtractionSlot::GBufPbr),
            self.extracted.get(ExtractionSlot::GBufMatKind),
            self.extracted.get(ExtractionSlot::GBufInstance),
        ) else {
            return PixelPickResult {
                pixel: [vx, vy],
                hit: false,
                entity_id: 0,
                kind_id: 0,
                ramp_id: 0,
                linear_depth: 0.0,
                world_normal: [0.0, 1.0, 0.0],
            };
        };

        let x = vx.min(rt_n.width.saturating_sub(1));
        let y = vy.min(rt_n.height.saturating_sub(1));
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;

        let mk_rb = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: align,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rb_n = mk_rb("pick_rb_n");
        let rb_d = mk_rb("pick_rb_d");
        let rb_pbr = mk_rb("pick_rb_pbr");
        let rb_mk = mk_rb("pick_rb_mk");
        let rb_inst = mk_rb("pick_rb_inst");

        let mut encoder = device.create_command_encoder(&Default::default());
        let one = wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let origin = wgpu::Origin3d { x, y, z: 0 };
        let copy_one = |enc: &mut wgpu::CommandEncoder, tex: &wgpu::Texture, buf: &wgpu::Buffer| {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                        rows_per_image: Some(1),
                    },
                },
                one,
            );
        };
        copy_one(&mut encoder, rt_n.texture.as_ref(), &rb_n);
        copy_one(&mut encoder, rt_d.texture.as_ref(), &rb_d);
        copy_one(&mut encoder, rt_pbr.texture.as_ref(), &rb_pbr);
        copy_one(&mut encoder, rt_mk.texture.as_ref(), &rb_mk);
        copy_one(&mut encoder, rt_inst.texture.as_ref(), &rb_inst);
        queue.submit(Some(encoder.finish()));

        let sn = rb_n.slice(..);
        let sd = rb_d.slice(..);
        let sp = rb_pbr.slice(..);
        let sm = rb_mk.slice(..);
        let si = rb_inst.slice(..);
        sn.map_async(wgpu::MapMode::Read, |_| {});
        sd.map_async(wgpu::MapMode::Read, |_| {});
        sp.map_async(wgpu::MapMode::Read, |_| {});
        sm.map_async(wgpu::MapMode::Read, |_| {});
        si.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);

        let n_bytes = sn.get_mapped_range();
        let d_bytes = sd.get_mapped_range();
        let p_bytes = sp.get_mapped_range();
        let m_bytes = sm.get_mapped_range();
        let i_bytes = si.get_mapped_range();

        let oct_x = f16_to_f32(u16::from_le_bytes([n_bytes[0], n_bytes[1]]));
        let oct_y = f16_to_f32(u16::from_le_bytes([n_bytes[2], n_bytes[3]]));
        let world_normal = decode_octahedral_normal_cpu([oct_x, oct_y]);

        let depth = f32::from_le_bytes(d_bytes[0..4].try_into().unwrap());
        let ramp_id = (p_bytes[3] >> 4) & 0xF;
        let kind_id = u16::from_le_bytes([m_bytes[2], m_bytes[3]]);
        let inst_idx_plus_1 = u32::from_le_bytes(i_bytes[0..4].try_into().unwrap());
        let entity_id = if inst_idx_plus_1 > 0 {
            self.last_instance_entity_ids
                .get((inst_idx_plus_1 - 1) as usize)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };

        let hit = depth < 500.0 && (kind_id > 0 || inst_idx_plus_1 > 0);
        PixelPickResult {
            pixel: [x, y],
            hit,
            entity_id: if hit { entity_id } else { 0 },
            kind_id: if hit { kind_id } else { 0 },
            ramp_id: if hit { ramp_id } else { 0 },
            linear_depth: if hit { depth } else { 0.0 },
            world_normal,
        }
    }
}

/// CPU mirror of UE 5.9 `OctahedralCommon.ush` unit normal decoder.
pub fn decode_octahedral_normal_cpu(e: [f32; 2]) -> [f32; 3] {
    let mut vx = e[0];
    let mut vy = e[1];
    let vz = 1.0 - vx.abs() - vy.abs();
    if vz < 0.0 {
        let sx = if vx >= 0.0 { 1.0 } else { -1.0 };
        let sy = if vy >= 0.0 { 1.0 } else { -1.0 };
        let fx = (1.0 - vy.abs()) * sx;
        let fy = (1.0 - vx.abs()) * sy;
        vx = fx;
        vy = fy;
    }
    let len = (vx * vx + vy * vy + vz * vz).sqrt();
    if len > 1e-6 {
        [vx / len, vy / len, vz / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

pub fn encode_octahedral_normal_cpu(n: [f32; 3]) -> [f32; 2] {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let (nx, ny, nz) = if len > 1e-6 {
        (n[0] / len, n[1] / len, n[2] / len)
    } else {
        (0.0, 1.0, 0.0)
    };
    let inv_l1 = 1.0 / (nx.abs() + ny.abs() + nz.abs()).max(1e-6);
    let mut px = nx * inv_l1;
    let mut py = ny * inv_l1;
    if nz <= 0.0 {
        let sx = if px >= 0.0 { 1.0 } else { -1.0 };
        let sy = if py >= 0.0 { 1.0 } else { -1.0 };
        let fx = (1.0 - py.abs()) * sx;
        let fy = (1.0 - px.abs()) * sy;
        px = fx;
        py = fy;
    }
    [px, py]
}

pub(crate) fn save_rgba8_png(
    path: &Path,
    pixels: &[u8],
    out_w: u32,
    out_h: u32,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    image::save_buffer_with_format(
        path,
        pixels,
        out_w,
        out_h,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("Failed to save PNG: {e}"))
}

fn readback_rgba8_rows(
    device: &wgpu::Device,
    readback: &wgpu::Buffer,
    out_h: u32,
    unpadded_bpr: u32,
    padded_bpr: u32,
) -> Vec<u8> {
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);

    let mapped = slice.get_mapped_range();
    let mut pixels = Vec::with_capacity((unpadded_bpr * out_h) as usize);
    for row in 0..out_h {
        let start = (row * padded_bpr) as usize;
        pixels.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
    }
    drop(mapped);
    readback.unmap();
    pixels
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_unfilterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_depth_shadow_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(64),
            height: height.max(64),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn clear_depth_view(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &str) {
    let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
    });
}

fn tex_depth_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_cmp_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        count: None,
    }
}

fn tex_3d_filterable_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_filter_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn tex_unfilterable_compute_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex_3d_write_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}

fn tex_uint_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_cluster_froxel_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    light_u: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    counts: &wgpu::Buffer,
    indices: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cluster_froxel_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: lights.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: counts.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: indices.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_splat_shadow_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    shadow_pass_buf: &wgpu::Buffer,
    raw_splats: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    splat_inst_ids: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    atlas_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("splat_shadow_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: shadow_pass_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<ShadowPassUniform>() as u64),
                }),
            },
            wgpu::BindGroupEntry { binding: 1, resource: raw_splats.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: splat_inst_ids.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: materials.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(atlas_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

fn make_single_tex_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(view),
        }],
    })
}

fn make_surfel_clear_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    accum: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("surfel_clear_bg"),
        layout: bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 6,
            resource: accum.as_entire_binding(),
        }],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_surfel_inject_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    style: &wgpu::Buffer,
    light_u: &wgpu::Buffer,
    raw_splats: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    splat_inst_ids: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    accum: &wgpu::Buffer,
    dir_shadow: &wgpu::TextureView,
    cmp_sampler: &wgpu::Sampler,
    surfel_prev: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    lights: &wgpu::Buffer,
    wrc_c1_sh_prev: &wgpu::TextureView,
    wrc_u: &wgpu::Buffer,
    wrc_far_sh_prev: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("surfel_inject_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: raw_splats.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: splat_inst_ids.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: materials.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: accum.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(dir_shadow) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(cmp_sampler) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(surfel_prev) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 12, resource: lights.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(wrc_c1_sh_prev) },
            wgpu::BindGroupEntry { binding: 14, resource: wrc_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(wrc_far_sh_prev) },
        ],
    })
}

fn make_surfel_resolve_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    light_u: &wgpu::Buffer,
    accum: &wgpu::Buffer,
    surfel_prev: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    surfel_dst_mip0: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("surfel_resolve_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: accum.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(surfel_prev) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(surfel_dst_mip0) },
        ],
    })
}

fn make_surfel_mipgen_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    light_u: &wgpu::Buffer,
    src_mip: &wgpu::TextureView,
    dst_mip: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("surfel_mipgen_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(src_mip) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(dst_mip) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_hybrid_ao_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    light_u: &wgpu::Buffer,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    mat_kind: &wgpu::TextureView,
    hiz_depth: &wgpu::TextureView,
    surfel_vol: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    blue_noise: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hybrid_ao_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(depth) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(mat_kind) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(hiz_depth) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(surfel_vol) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(blue_noise) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_gi_ssr_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    light_u: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    direct_hdr: &wgpu::TextureView,
    ao_bent: &wgpu::TextureView,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    pbr: &wgpu::TextureView,
    mat_kind: &wgpu::TextureView,
    hiz_depth: &wgpu::TextureView,
    surfel_vol: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    blue_noise: &wgpu::TextureView,
    wrc_c1_sh: &wgpu::TextureView,
    wrc_c0_indirection: &wgpu::Buffer,
    wrc_c0_sh: &wgpu::Buffer,
    wrc_u: &wgpu::Buffer,
    wrc_far_sh: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_ssr_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: materials.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(direct_hdr) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ao_bent) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(depth) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(pbr) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(mat_kind) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(hiz_depth) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(surfel_vol) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(blue_noise) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(wrc_c1_sh) },
            wgpu::BindGroupEntry { binding: 16, resource: wrc_c0_indirection.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: wrc_c0_sh.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 18, resource: wrc_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(wrc_far_sh) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_wrc_mark_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    wrc_u: &wgpu::Buffer,
    gbuf_depth: &wgpu::TextureView,
    gbuf_normal: &wgpu::TextureView,
    indirection: &wgpu::Buffer,
    counter: &wgpu::Buffer,
    probe_coords: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_mark_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wrc_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(gbuf_depth) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(gbuf_normal) },
            wgpu::BindGroupEntry { binding: 11, resource: indirection.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 12, resource: counter.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 14, resource: probe_coords.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_wrc_dense_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    style: &wgpu::Buffer,
    light_u: &wgpu::Buffer,
    wrc_u: &wgpu::Buffer,
    surfel_vol: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    upper_cascade: &wgpu::TextureView,
    out_cascade: &wgpu::TextureView,
    out_c1_sh: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_dense_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wrc_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(surfel_vol) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(upper_cascade) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(out_cascade) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(out_c1_sh) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_wrc_far_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    style: &wgpu::Buffer,
    light_u: &wgpu::Buffer,
    wrc_u: &wgpu::Buffer,
    surfel_vol: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    far_sh_prev: &wgpu::TextureView,
    far_sh_dst: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_far_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wrc_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(surfel_vol) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(far_sh_prev) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(far_sh_dst) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_wrc_c0_trace_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    light_u: &wgpu::Buffer,
    wrc_u: &wgpu::Buffer,
    surfel_vol: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    upper_c1: &wgpu::TextureView,
    c0_coords: &wgpu::Buffer,
    c0_counter: &wgpu::Buffer,
    c0_sh_out: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_c0_trace_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 2, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wrc_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(surfel_vol) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(upper_c1) },
            wgpu::BindGroupEntry { binding: 15, resource: c0_coords.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 16, resource: c0_counter.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: c0_sh_out.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_lighting_debug_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    style: &wgpu::Buffer,
    lighting: &wgpu::Buffer,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    pbr: &wgpu::TextureView,
    src_tex: &wgpu::TextureView,
    final_tex: &wgpu::TextureView,
    aux_direct_tex: &wgpu::TextureView,
    aux_ao_tex: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lighting_debug_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: lighting.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(pbr) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(src_tex) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(final_tex) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(aux_direct_tex) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(aux_ao_tex) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_project_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    raw: &wgpu::Buffer,
    proj: &wgpu::Buffer,
    keys: &wgpu::Buffer,
    vals: &wgpu::Buffer,
    indirect: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    splat_inst_ids: &wgpu::Buffer,
    materials: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("project_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: raw.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: proj.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: keys.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: vals.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: indirect.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: splat_inst_ids.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: materials.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_raster_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    proj: &wgpu::Buffer,
    vals: &wgpu::Buffer,
    atlas_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    temporal: &wgpu::Buffer,
    raw_splats: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    prev_instances: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raster_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: proj.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: vals.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(atlas_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 6, resource: temporal.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: raw_splats.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: prev_instances.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_deferred_pbr_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    light_u: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    shadow_slots: &wgpu::Buffer,
    cluster_counts: &wgpu::Buffer,
    cluster_indices: &wgpu::Buffer,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    pbr: &wgpu::TextureView,
    mat_kind: &wgpu::TextureView,
    dir_shadow: &wgpu::TextureView,
    local_shadow_atlas: &wgpu::TextureView,
    shadow_cmp_sampler: &wgpu::Sampler,
    surfel_vol: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    blue_noise: &wgpu::TextureView,
    dir_cookie: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("deferred_pbr_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: light_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: materials.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: lights.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: shadow_slots.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: cluster_counts.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: cluster_indices.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(depth) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(pbr) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(mat_kind) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(dir_shadow) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(local_shadow_atlas) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(shadow_cmp_sampler) },
            wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(surfel_vol) },
            wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(blue_noise) },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(dir_cookie) },
        ],
    })
}

fn tex_2d_filterable_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn make_combine_lut_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    lut_u: &wgpu::Buffer,
    lut_dst: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("combine_lut_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: lut_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(lut_dst) },
        ],
    })
}

fn make_hist_clear_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    hist_bins: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hist_clear_bg"),
        layout: bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 2,
            resource: hist_bins.as_entire_binding(),
        }],
    })
}

fn make_hist_build_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    scene_hdr: &wgpu::TextureView,
    hist_bins: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hist_build_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene_hdr) },
            wgpu::BindGroupEntry { binding: 2, resource: hist_bins.as_entire_binding() },
        ],
    })
}

fn make_eye_adapt_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    exp_u: &wgpu::Buffer,
    hist_bins: &wgpu::Buffer,
    exposure_state: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("eye_adapt_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: exp_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: hist_bins.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: exposure_state.as_entire_binding() },
        ],
    })
}

fn make_bloom_kernel_resample_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    bloom_u: &wgpu::Buffer,
    kernel_src: &wgpu::Buffer,
    kernel_freq: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_fft_kernel_resample_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: kernel_src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: kernel_freq.as_entire_binding() },
        ],
    })
}

fn make_bloom_kernel_energy_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    bloom_u: &wgpu::Buffer,
    kernel_freq: &wgpu::Buffer,
    kernel_energy: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_fft_kernel_energy_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: kernel_freq.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: kernel_energy.as_entire_binding() },
        ],
    })
}

fn make_bloom_kernel_vfft_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    bloom_u: &wgpu::Buffer,
    kernel_freq: &wgpu::Buffer,
    kernel_energy: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_fft_kernel_vfft_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: kernel_freq.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: kernel_energy.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_bloom_prefilter_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    bloom_u: &wgpu::Buffer,
    exposure_state: &wgpu::Buffer,
    src_tex: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    freq_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_fft_prefilter_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: exposure_state.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(src_tex) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 5, resource: freq_buf.as_entire_binding() },
        ],
    })
}

fn make_bloom_convolve_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    bloom_u: &wgpu::Buffer,
    freq_buf: &wgpu::Buffer,
    kernel_freq: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_fft_convolve_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: freq_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: kernel_freq.as_entire_binding() },
        ],
    })
}

fn make_bloom_hifft_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    bloom_u: &wgpu::Buffer,
    freq_buf: &wgpu::Buffer,
    bloom_out: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_fft_hifft_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: freq_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(bloom_out) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_pixel_stylize_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    comp_u: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    exposure_state: &wgpu::Buffer,
    scene_hdr: &wgpu::TextureView,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    pbr: &wgpu::TextureView,
    mat_kind: &wgpu::TextureView,
    blue_noise_view: &wgpu::TextureView,
    color_lut_view: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    bloom_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pixel_stylize_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: palette.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: comp_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: materials.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: exposure_state.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(scene_hdr) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(depth) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(pbr) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(mat_kind) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(blue_noise_view) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(color_lut_view) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(bloom_view) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_final_composite_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    comp_u: &wgpu::Buffer,
    stylized_virtual: &wgpu::TextureView,
    bloom_view: &wgpu::TextureView,
    color_lut_view: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    blue_noise_view: &wgpu::TextureView,
    gbuf_mat_kind: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("final_composite_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: comp_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(stylized_virtual) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(bloom_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(color_lut_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(blue_noise_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(gbuf_mat_kind) },
        ],
    })
}

/// Generate a deterministic, tileable 256x256 cold-press watercolor/canvas paper tooth LUT (R8Unorm).
fn generate_cold_press_paper_256() -> Vec<u8> {
    const DIM: usize = 256;
    let hash2 = |ix: i32, iy: i32, period: i32, seed: u32| -> f32 {
        let wx = ix.rem_euclid(period) as u32;
        let wy = iy.rem_euclid(period) as u32;
        let mut h = wx
            .wrapping_mul(374_761_393)
            .wrapping_add(wy.wrapping_mul(668_265_263))
            .wrapping_add(seed.wrapping_mul(1_442_695_041));
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        h ^= h >> 16;
        (h & 0xFFFF) as f32 / 65535.0
    };
    let periodic_noise = |u: f32, v: f32, period: i32, seed: u32| -> f32 {
        let px = u * period as f32;
        let py = v * period as f32;
        let ix = px.floor() as i32;
        let iy = py.floor() as i32;
        let fx = px - ix as f32;
        let fy = py - iy as f32;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sy = fy * fy * (3.0 - 2.0 * fy);
        let n00 = hash2(ix, iy, period, seed);
        let n10 = hash2(ix + 1, iy, period, seed);
        let n01 = hash2(ix, iy + 1, period, seed);
        let n11 = hash2(ix + 1, iy + 1, period, seed);
        let nx0 = n00 + (n10 - n00) * sx;
        let nx1 = n01 + (n11 - n01) * sx;
        nx0 + (nx1 - nx0) * sy
    };

    let mut out = vec![128u8; DIM * DIM];
    for y in 0..DIM {
        let v = y as f32 / DIM as f32;
        for x in 0..DIM {
            let u = x as f32 / DIM as f32;
            // Multi-octave cold-press paper bumps + subtle horizontal/vertical linen canvas fiber weave
            let n1 = periodic_noise(u, v, 16, 11);
            let n2 = periodic_noise(u, v, 32, 23);
            let n3 = periodic_noise(u, v, 64, 47);
            let n4 = periodic_noise(u, v, 128, 89);
            let fiber_h = periodic_noise(u * 0.25, v, 64, 131);
            let fiber_v = periodic_noise(u, v * 0.25, 64, 173);
            let weave = ((u * std::f32::consts::TAU * 64.0).sin() * 0.5 + 0.5)
                * ((v * std::f32::consts::TAU * 64.0).cos() * 0.5 + 0.5);
            let h = n1 * 0.22
                + n2 * 0.28
                + n3 * 0.24
                + n4 * 0.14
                + (fiber_h + fiber_v) * 0.04
                + weave * 0.04;
            out[y * DIM + x] = (h.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn make_debug_resolve_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    pbr: &wgpu::TextureView,
    mat_kind: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("debug_resolve_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(depth) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(pbr) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(mat_kind) },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::palette::builtin_palettes;
    use engine_gpu::context::GpuContext;
    use engine_splat::baker::{bake_scene_script, preset_floating_island};

    #[test]
    fn octahedral_normal_roundtrip_under_0_05_degrees() {
        let samples: [[f32; 3]; 9] = [
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.37, 0.81, -0.45],
            [-0.62, -0.55, -0.56],
            [0.21, -0.92, 0.33],
        ];
        for s in samples {
            let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            let n = [s[0] / len, s[1] / len, s[2] / len];
            let oct = encode_octahedral_normal_cpu(n);
            let dec = decode_octahedral_normal_cpu(oct);
            let dot = (n[0] * dec[0] + n[1] * dec[1] + n[2] * dec[2]).clamp(-1.0, 1.0);
            let deg = dot.acos().to_degrees();
            assert!(deg < 0.01, "Octahedral error too large: {deg} deg for {n:?}");
        }
    }

    #[test]
    fn headless_full_pipeline_renders_pbr_culls_debug_and_picks_pixel() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 3;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            960,
            600,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_target"),
            size: wgpu::Extent3d {
                width: 960,
                height: 600,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_view = dummy.create_view(&Default::default());

        for (idx, mode) in [SortMode::GpuRadix, SortMode::CpuCounting].into_iter().enumerate() {
            settings.sort_mode = mode;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &dummy_view,
                &pool,
                &world.splats,
                &camera,
                &settings,
                1.0,
            );
            gpu.queue.submit(Some(encoder.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
            if idx == 0 {
                // Frame 1 (shadows dirty + 32^3 Color LUT dirty + FFT Bloom kernel dirty): 17 live passes, 0 culled
                assert!(renderer.last_shadow_pass_ran());
                assert!(renderer.last_lut_pass_ran());
                assert_eq!(renderer.last_graph_stats().live_passes, 17);
            } else {
                // Frame 2 (static scene, color grading & bloom kernel): skips shadow_depth_pass, combine_lut_pass & bloom_kernel_fft_pass!
                assert!(!renderer.last_shadow_pass_ran());
                assert!(!renderer.last_lut_pass_ran());
                assert_eq!(renderer.last_graph_stats().live_passes, 14);
            }
            assert_eq!(renderer.last_graph_stats().culled_passes, 0);
        }

        // Steady-state frame (both Surfel ping-pong bind groups warmed) must reuse pooled textures & hit bind group cache
        let misses_before = renderer.bind_cache_stats().misses;
        settings.sort_mode = SortMode::GpuRadix;
        {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &dummy_view,
                &pool,
                &world.splats,
                &camera,
                &settings,
                1.1,
            );
            gpu.queue.submit(Some(encoder.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        }
        assert_eq!(renderer.last_pool_stats().textures_allocated_this_frame, 0);
        assert_eq!(renderer.bind_cache_stats().misses, misses_before);

        // Verify RenderGraph AUTOMATICALLY CULLS all 5 lighting/AO/GI passes on DebugView::Normals!
        settings.debug_view = DebugView::Normals;
        {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &dummy_view,
                &pool,
                &world.splats,
                &camera,
                &settings,
                1.2,
            );
            gpu.queue.submit(Some(encoder.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        }
        assert_eq!(renderer.last_graph_stats().live_passes, 4);
        assert_eq!(renderer.last_graph_stats().culled_passes, 5);
        assert_eq!(
            renderer.last_graph_stats().culled_pass_names,
            vec![
                "cluster_froxel_pass",
                "virtual_hiz_pass",
                "hybrid_ao_pass",
                "deferred_pbr_pass",
                "gi_ssr_composite_pass",
            ]
        );

        // Verify surgical culling on DebugView::Shadows (culls Hi-Z, Hybrid AO, GI/SSR)
        settings.debug_view = DebugView::Shadows;
        {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &dummy_view,
                &pool,
                &world.splats,
                &camera,
                &settings,
                1.2,
            );
            gpu.queue.submit(Some(encoder.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        }
        assert_eq!(
            renderer.last_graph_stats().culled_pass_names,
            vec!["virtual_hiz_pass", "hybrid_ao_pass", "gi_ssr_composite_pass"]
        );

        // Verify surgical culling on DebugView::Ao (culls Froxel, Deferred PBR, GI/SSR)
        settings.debug_view = DebugView::Ao;
        {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &dummy_view,
                &pool,
                &world.splats,
                &camera,
                &settings,
                1.2,
            );
            gpu.queue.submit(Some(encoder.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        }
        assert_eq!(
            renderer.last_graph_stats().culled_pass_names,
            vec!["cluster_froxel_pass", "deferred_pbr_pass", "gi_ssr_composite_pass"]
        );
        settings.debug_view = DebugView::Final;

        // Verify exact GPU pixel pick at center hits the island via 7-RT extracted G-Buffer
        let (vw, vh) = renderer.virtual_size();
        let pick = renderer.pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(pick.hit, "Center pixel should hit the framed Floating Island");
        assert!(pick.kind_id > 0);
        let nlen = (pick.world_normal[0].powi(2)
            + pick.world_normal[1].powi(2)
            + pick.world_normal[2].powi(2))
        .sqrt();
        assert!((nlen - 1.0).abs() < 0.05, "Octahedral normal should be unit length, got {nlen}");

        // Verify rest -> live GPU buffer copy + switch works seamlessly (and marks shadows dirty for live MPM!)
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut encoder);
        pool.set_use_live(true);
        renderer.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &dummy_view,
            &pool,
            &world.splats,
            &camera,
            &settings,
            1.0,
        );
        gpu.queue.submit(Some(encoder.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
        assert!(
            renderer.last_shadow_pass_ran(),
            "Live MPM mode must refresh splat shadows dynamically"
        );

        let (_, _, pixels) = renderer.render_resolved_rgba8(&gpu.device, &gpu.queue, 1);
        let mut unique = std::collections::HashSet::new();
        for chunk in pixels.chunks_exact(4) {
            unique.insert([chunk[0], chunk[1], chunk[2]]);
        }
        assert!(unique.len() >= 8);
    }

    #[test]
    fn phase3_froxel_local_lights_shadows_ao_and_gi_tiers_verify_on_gpu() {
        use engine_core::camera::ProjectionMode;
        use engine_core::lighting::{LocalLightKind, SceneLocalLight};
        use engine_core::render_settings::ShadowFilterMode;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 2;
        settings.relight_strength = 1.0;
        settings.ambient_strength = 0.22;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        settings.use_color_ramps = false;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        let avg_luma = |rgba: &[u8]| -> f64 {
            let mut sum = 0.0f64;
            let mut n = 0usize;
            for px in rgba.chunks_exact(4) {
                sum += 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
                n += 1;
            }
            sum / n.max(1) as f64
        };

        // 1. Verify B3 Shadows produce both lit & shadowed regions on the Floating Island across all 3 filter modes
        for filter in [
            ShadowFilterMode::CrispPixelSnapped,
            ShadowFilterMode::BayerDithered,
            ShadowFilterMode::SmoothPcf,
        ] {
            settings.lighting.shadow_filter = filter;
            settings.debug_view = DebugView::Shadows;
            let (_, _, sh_rgba) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            let mut bright_cnt = 0usize;
            let mut dark_fg_cnt = 0usize;
            for px in sh_rgba.chunks_exact(4) {
                // Background is (5, 5, 10); shadowed foreground has R==G==B < 140
                if px[0] > 200 && px[1] > 200 && px[2] > 200 {
                    bright_cnt += 1;
                } else if px[0] == px[1] && px[1] == px[2] && px[0] < 140 {
                    dark_fg_cnt += 1;
                }
            }
            assert!(
                bright_cnt > 100 && dark_fg_cnt > 20,
                "Shadow filter {:?} should produce both lit ({bright_cnt}) and shadowed ({dark_fg_cnt}) pixels",
                filter
            );
        }

        // 2. Verify A3 Clustered Froxel Local Lights illuminate the scene in BOTH Orthographic & Perspective!
        settings.debug_view = DebugView::Final;
        settings.lighting.shadow_filter = ShadowFilterMode::BayerDithered;
        let base_input = SceneLightingInput {
            scene_bounds_min: world.bounds_min.to_array(),
            scene_bounds_max: world.bounds_max.to_array(),
            ..Default::default()
        };
        let mut lit_input = base_input.clone();
        let c = world.center();
        lit_input.local_lights.push(SceneLocalLight {
            kind: LocalLightKind::Point,
            position: [c.x + 0.5, c.y + world.radius() * 0.65, c.z + 0.8],
            direction: [0.0, -1.0, 0.0],
            color_srgb: [1.0, 0.35, 0.15],
            intensity: 14.0,
            radius: world.radius() * 3.0,
            source_radius: 0.25,
            cast_shadows: true,
            ..Default::default()
        });
        lit_input.local_lights.push(SceneLocalLight {
            kind: LocalLightKind::Spot,
            position: [c.x - 1.2, c.y + world.radius() * 0.9, c.z + 1.0],
            direction: [0.4, -0.8, -0.4],
            color_srgb: [0.2, 0.7, 1.0],
            intensity: 16.0,
            radius: world.radius() * 3.5,
            inner_cone_deg: 22.0,
            outer_cone_deg: 55.0,
            cast_shadows: true,
            ..Default::default()
        });
        lit_input.local_lights.push(SceneLocalLight {
            kind: LocalLightKind::Rect,
            position: [c.x, c.y + world.radius() * 0.7, c.z + 1.5],
            direction: [0.0, -0.4, -0.9],
            color_srgb: [1.0, 0.95, 0.8],
            intensity: 6.0,
            radius: world.radius() * 3.0,
            rect_width: 1.8,
            rect_height: 1.0,
            cast_shadows: false,
            ..Default::default()
        });

        for proj in [ProjectionMode::Orthographic, ProjectionMode::Perspective] {
            camera.projection = proj;
            renderer.set_scene_lighting(base_input.clone());
            let (_, _, base_px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            renderer.set_scene_lighting(lit_input.clone());
            let (_, _, lit_px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            let l_base = avg_luma(&base_px);
            let l_lit = avg_luma(&lit_px);
            assert!(
                l_lit > l_base + 1.0,
                "Froxel local lights ({:?}) must brighten frame: lit={l_lit:.2} vs base={l_base:.2}",
                proj
            );
        }

        // 3. Verify Hybrid AO & World 3D RC + VCT + SSR DebugViews produce non-trivial output across all GI tiers
        camera.projection = ProjectionMode::Orthographic;
        settings.debug_view = DebugView::Ao;
        let (_, _, ao_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(avg_luma(&ao_px) > 15.0, "Hybrid AO view must produce visible AO");

        for tier in [GiTier::SkyShOnly, GiTier::SurfelVct, GiTier::WorldRcVctSsr] {
            settings.lighting.gi_tier = tier;
            settings.debug_view = DebugView::IndirectGi;
            let (_, _, gi_px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            assert!(
                avg_luma(&gi_px) > 5.0,
                "IndirectGi ({:?}) must produce non-zero indirect radiance",
                tier
            );
            settings.debug_view = DebugView::Reflections;
            let (_, _, refl_px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            assert!(
                avg_luma(&refl_px) > 2.0,
                "Reflections ({:?}) must produce non-zero specular radiance",
                tier
            );
        }
    }

    #[test]
    fn phase4_color_lut_exposure_bloom_and_two_mode_pixel_fusion() {
        use engine_core::render_settings::{
            BloomSpace, ExposureMode, TonemapperKind, WorkingColorSpace,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 2;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        // Test non-sRGB swapchain target (`Bgra8Unorm`) explicitly exercises OETF + 8-bit triangular dither!
        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Bgra8Unorm,
            320,
            200,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        let avg_luma = |rgba: &[u8]| -> f64 {
            let mut sum = 0.0f64;
            let mut n = 0usize;
            for px in rgba.chunks_exact(4) {
                sum += 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
                n += 1;
            }
            sum / n.max(1) as f64
        };

        // 1. Verify 32^3 Color LUT dirty-caching + automatic re-bake on tonemapper/color change
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(renderer.last_lut_pass_ran(), "First frame must bake 32^3 LUT");

        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.016,
            1,
        );
        assert!(
            !renderer.last_lut_pass_ran(),
            "Unchanged color grading must reuse cached 32^3 LUT"
        );

        // 2. Verify all 4 Tonemappers + both Working Color Spaces bake & execute cleanly
        for ws in [WorkingColorSpace::LinearSrgb, WorkingColorSpace::AcesCg] {
            settings.color.working_space = ws;
            for tm in [
                TonemapperKind::AcesFilmic,
                TonemapperKind::AgX,
                TonemapperKind::PbrNeutral,
                TonemapperKind::None,
            ] {
                settings.color.tonemapper = tm;
                let (_, _, px) = renderer.render_frame_to_rgba8(
                    &gpu.device,
                    &gpu.queue,
                    &pool,
                    &world.splats,
                    &camera,
                    &settings,
                    0.032,
                    1,
                );
                assert!(
                    renderer.last_lut_pass_ran(),
                    "Switching to {:?}/{:?} must re-bake LUT",
                    ws,
                    tm
                );
                assert!(avg_luma(&px) > 10.0, "Tonemapper {:?} output must be non-black", tm);
            }
        }

        // 3. Verify RenderGraph AUTOMATICALLY CULLS `bloom_pass` when bloom is disabled!
        settings.post.bloom_enabled = false;
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.048,
            1,
        );
        assert!(
            renderer
                .last_graph_stats()
                .culled_pass_names
                .contains(&"bloom_pass"),
            "Disabling Bloom must automatically cull bloom_pass, got {:?}",
            renderer.last_graph_stats().culled_pass_names
        );

        // 4. Verify Manual EV100 Exposure + AutoHistogram 64-bin Exposure in PainterlyImpasto HDR mode
        settings.apply_painterly_oil_preset();
        settings.color.tonemapper = TonemapperKind::AcesFilmic;
        settings.post.bloom_enabled = true;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = -2.0;
        let (_, _, dark_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.064,
            1,
        );
        settings.post.exposure_ev100 = 2.0;
        let (_, _, bright_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.080,
            1,
        );
        assert!(
            avg_luma(&bright_px) > avg_luma(&dark_px) + 15.0,
            "EV100 +2.0 ({:.2}) must be significantly brighter than EV100 -2.0 ({:.2})",
            avg_luma(&bright_px),
            avg_luma(&dark_px)
        );

        settings.post.exposure_mode = ExposureMode::AutoHistogram;
        settings.post.exposure_ev100 = 0.0;
        let (_, _, auto_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.12,
            1,
        );
        assert!(avg_luma(&auto_px) > 15.0, "AutoHistogram exposure must produce well-exposed output");

        // 5. Verify both pipelines (`StylizedHdrToPixel` / `PainterlyImpasto`), all presets,
        //    Lens FX, and non-sRGB Bgra8Unorm swapchain OETF path execute cleanly!
        let unorm_target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("non_srgb_swapchain_test"),
            size: wgpu::Extent3d {
                width: 320,
                height: 200,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let unorm_view = unorm_target.create_view(&Default::default());

        settings.apply_stylized_pbr_pixel_preset();
        settings.post.bloom_space = BloomSpace::PixelGrid;
        settings.post.vignette_intensity = 0.25;
        settings.post.chromatic_aberration = 0.5;
        settings.post.sharpen_strength = 0.25;
        settings.post.film_grain = 0.08;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        renderer.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &unorm_view,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.15,
        );
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);

        settings.apply_painterly_oil_preset();
        let (_, _, oil_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.18,
            1,
        );
        assert!(avg_luma(&oil_px) > 10.0);
        let live_paint = renderer.last_graph_stats().live_pass_names.clone();
        assert!(
            live_paint.contains(&"painterly_tensor_pass")
                && live_paint.contains(&"painterly_bg_pass")
                && live_paint.contains(&"painterly_splat_pass")
                && live_paint.contains(&"painterly_resolve_pass"),
            "PainterlyImpasto must execute all 4 painterly passes: {:?}",
            live_paint
        );

        settings.apply_painterly_impasto_preset();
        settings.painterly.frame_enabled = true;
        let (_, _, impasto_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.20,
            1,
        );
        assert!(avg_luma(&impasto_px) > 10.0);
        assert_ne!(oil_px, impasto_px, "Impasto + frame must visibly differ from Oil preset");

        settings.apply_painterly_watercolor_preset();
        let (_, _, wc_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.22,
            1,
        );
        assert!(avg_luma(&wc_px) > 10.0);
        assert_ne!(oil_px, wc_px, "Watercolor preset with handmade ink must differ from Oil preset");
    }

    #[test]
    fn phase2_smolder_segment_cull_overlap_blackbody_and_dual_mode_fusion() {
        use crate::volume::{
            SceneVolumeInput, SceneVolumeItem, VOL_SOURCE_PROCEDURAL, VOL_SOURCE_SPARSE_BRICK,
        };
        use engine_core::render_settings::VolumeStylizeMode;
        use engine_volume::{VolumeBakeConfig, VolumePresetKind, bake_preset_volume};
        use std::sync::Arc;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 2;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        // 1. Zero-cost culling when no volumes exist
        let (_, _, baseline_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(
            !renderer
                .last_graph_stats()
                .live_pass_names
                .contains(&"volume_cull_segments_pass"),
            "Empty volume scene must cull volume_cull_segments_pass"
        );
        assert!(
            !renderer
                .last_graph_stats()
                .live_pass_names
                .contains(&"volume_raymarch_pass"),
            "Empty volume scene must cull volume_raymarch_pass"
        );

        // 2. Attach 3 overlapping Smolder volumes: Sparse .cvol Smoke + Blackbody Fire + Procedural Mist
        let fire_asset = bake_preset_volume(&VolumeBakeConfig {
            name: "FireTest".into(),
            preset: VolumePresetKind::ExplosionFireball,
            resolution: 24,
            frames: 1,
            frame_rate: 12.0,
            empty_threshold: 0.02,
            generate_mip1: false,
        });
        let fire_frame = Arc::new(fire_asset.mips[0].frames[0].clone());
        let ctr = world.center() + glam::Vec3::new(0.0, 0.8, 0.0);

        let make_item = |entity_id: u64,
                         pos: glam::Vec3,
                         scale: glam::Vec3,
                         source_kind: u32,
                         sparse_frame: Option<Arc<engine_volume::SparseVolumeFrame>>,
                         bb_k: f32,
                         bb_i: f32,
                         stylize: VolumeStylizeMode| SceneVolumeItem {
            entity_id,
            model: glam::Mat4::from_scale_rotation_translation(scale, glam::Quat::IDENTITY, pos),
            source_kind,
            shape_or_sim_slot: 0,
            fbm_octaves: 3,
            fbm_scale: 3.5,
            scroll_vel: [0.0, -0.4, 0.0],
            edge_softness: 0.25,
            albedo: [0.85, 0.88, 0.92],
            density_scale: 3.2,
            absorption_scale: 1.0,
            emissive_color: [0.2, 0.8, 0.3],
            emissive_intensity: if bb_k <= 0.0 { 0.35 } else { 0.0 },
            blackbody_temp_k: bb_k,
            blackbody_intensity: bb_i,
            phase_g_forward: 0.6,
            phase_g_back: -0.2,
            phase_lobe_blend: 0.7,
            multi_scatter_strength: 0.5,
            cast_volumetric_shadow: true,
            receive_shadows: true,
            stylize_mode: stylize,
            sparse_frame,
            voxel_size_local: 1.0 / 24.0,
            sim_buoyancy: 2.0,
            sim_vorticity: 1.5,
            sim_dissipation: 0.96,
            sim_fuel_rate: 0.0,
            sim_emitter_radius: 0.2,
            is_mpm_inject: false,
            mpm_splat_radius: 0.25,
            mpm_inject_density: 1.0,
            ..Default::default()
        };

        renderer.set_scene_volumes(SceneVolumeInput {
            volumes: vec![
                make_item(
                    100,
                    ctr,
                    glam::Vec3::splat(2.4),
                    VOL_SOURCE_SPARSE_BRICK,
                    Some(fire_frame),
                    3200.0,
                    2.8,
                    VolumeStylizeMode::SceneDefault,
                ),
                make_item(
                    101,
                    ctr + glam::Vec3::new(0.6, 0.2, 0.2),
                    glam::Vec3::splat(2.2),
                    VOL_SOURCE_PROCEDURAL,
                    None,
                    0.0,
                    0.0,
                    VolumeStylizeMode::SceneDefault,
                ),
            ],
            forces: Vec::new(),
            signature: 42,
        });

        let (_, _, vol_pix_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.05,
            1,
        );
        let live_names = &renderer.last_graph_stats().live_pass_names;
        assert!(
            live_names.contains(&"volume_cull_segments_pass")
                && live_names.contains(&"volume_raymarch_pass"),
            "Active volumes must execute volume_cull_segments_pass + volume_raymarch_pass: {:?}",
            live_names
        );
        assert_ne!(
            baseline_px, vol_pix_px,
            "Smolder volumes must visibly affect the rendered frame"
        );

        // 3. Verify PainterlyImpasto mode + all Volume DebugViews execute cleanly
        settings.apply_painterly_oil_preset();
        let (_, _, vol_paint_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.10,
            1,
        );
        assert_ne!(vol_pix_px, vol_paint_px);

        for dv in [
            DebugView::VolumeSegments,
            DebugView::VolumeAdaptiveGroups,
            DebugView::VolumeDensity,
        ] {
            settings.debug_view = dv;
            let (_, _, dbg_px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.10,
                1,
            );
            let non_black = dbg_px
                .chunks_exact(4)
                .filter(|p| p[0] > 5 || p[1] > 5 || p[2] > 5)
                .count();
            assert!(
                non_black > 40,
                "Volume DebugView::{:?} must produce non-empty visualization ({non_black} lit px)",
                dv
            );
        }
    }

    #[test]
    fn phase3_mboit_4moment_volumetric_shadows_self_and_scene() {
        use crate::volume::{
            SceneVolumeInput, SceneVolumeItem, VOL_SOURCE_SPARSE_BRICK, prepare_vol_shadow_slots,
        };
        use engine_core::lighting::{LocalLightKind, SceneLightingInput, SceneLocalLight};
        use engine_core::render_settings::VolumeStylizeMode;
        use engine_gpu::context::GpuContext;
        use engine_splat::baker::{bake_scene_script, preset_floating_island};
        use engine_volume::{VolumeBakeConfig, VolumePresetKind, bake_preset_volume};
        use std::sync::Arc;

        let gpu = GpuContext::new_headless().expect("Headless WebGPU adapter");
        let palettes = engine_core::palette::builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.apply_painterly_oil_preset();
        settings.pixel_scale = 1;
        settings.sun_elevation_deg = 78.0;
        settings.sun_azimuth_deg = 10.0;
        settings.sun_intensity = 1.6;
        settings.relight_strength = 1.0;
        settings.debug_view = DebugView::Shadows;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            192,
            128,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        // Place a dense hovering cloud directly above the floating island along the sun ray
        let cloud_asset = bake_preset_volume(&VolumeBakeConfig {
            name: "ShadowCloud".into(),
            preset: VolumePresetKind::CumulusCloud,
            resolution: 24,
            frames: 1,
            frame_rate: 8.0,
            empty_threshold: 0.02,
            generate_mip1: false,
        });
        let cloud = Arc::new(cloud_asset.mips[0].frames[0].clone());
        let cloud_pos = world.center() + settings.sun_direction() * 2.6;
        let vol_input = SceneVolumeInput {
            volumes: vec![SceneVolumeItem {
                entity_id: 301,
                model: glam::Mat4::from_scale_rotation_translation(
                    glam::Vec3::new(3.8, 2.0, 3.8),
                    glam::Quat::IDENTITY,
                    cloud_pos,
                ),
                source_kind: VOL_SOURCE_SPARSE_BRICK,
                shape_or_sim_slot: 0,
                fbm_octaves: 3,
                fbm_scale: 3.0,
                scroll_vel: [0.0; 3],
                edge_softness: 0.25,
                albedo: [0.95, 0.96, 1.0],
                density_scale: 4.5,
                absorption_scale: 1.4,
                emissive_color: [0.0; 3],
                emissive_intensity: 0.0,
                blackbody_temp_k: 0.0,
                blackbody_intensity: 0.0,
                phase_g_forward: 0.65,
                phase_g_back: -0.2,
                phase_lobe_blend: 0.75,
                multi_scatter_strength: 0.55,
                cast_volumetric_shadow: true,
                receive_shadows: true,
                stylize_mode: VolumeStylizeMode::SceneDefault,
                sparse_frame: Some(cloud),
                voxel_size_local: 1.0 / 24.0,
                sim_buoyancy: 0.0,
                sim_vorticity: 0.0,
                sim_dissipation: 0.0,
                sim_fuel_rate: 0.0,
                sim_emitter_radius: 0.2,
                is_mpm_inject: false,
                mpm_splat_radius: 0.1,
                mpm_inject_density: 1.0,
                ..Default::default()
            }],
            forces: Vec::new(),
            signature: 0x3333_5555,
        };

        // Add 1 nearby omni light (touches cloud) + 1 far omni light (culled!)
        let mut lighting_in = SceneLightingInput::default();
        lighting_in.local_lights.push(SceneLocalLight {
            kind: LocalLightKind::Point,
            position: [cloud_pos.x, cloud_pos.y + 0.5, cloud_pos.z],
            color_srgb: [1.0, 0.8, 0.5],
            intensity: 4.0,
            radius: 5.0,
            cast_shadows: true,
            ..Default::default()
        });
        lighting_in.local_lights.push(SceneLocalLight {
            kind: LocalLightKind::Point,
            position: [45.0, 2.0, 45.0],
            color_srgb: [0.5, 0.8, 1.0],
            intensity: 4.0,
            radius: 4.0,
            cast_shadows: true,
            ..Default::default()
        });
        renderer.set_scene_lighting(lighting_in.clone());
        renderer.set_scene_volumes(vol_input.clone());

        // Check CPU Light-vs-Volume culling: 1 Sun Ortho + 1 nearby Omni Octahedral (far light culled!)
        let prep_l = prepare_frame_lighting(&lighting_in, &camera, &settings, pool.splat_count, 0);
        let (slots, _, _) = prepare_vol_shadow_slots(
            &vol_input.volumes,
            None,
            false,
            &prep_l.gpu_lights,
            prep_l.uniform.gi_flags[2],
            &settings,
            vol_input.signature,
            0.0,
        );
        assert_eq!(
            slots.len(),
            2,
            "Expected 1 Sun Ortho + 1 nearby Omni Octahedral slot (far light culled)"
        );
        assert_eq!(slots[0].meta[0], 0xFFFF);
        assert_eq!(slots[0].meta[1], 0); // Ortho
        assert_eq!(slots[1].meta[1], 2); // Omni Octahedral

        // Frame 1: volumetric shadows OFF -> baseline opaque surface shadow map
        settings.volume.volumetric_shadows = false;
        let (_, _, shadows_no_vol) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let mean_no_vol: f64 = shadows_no_vol
            .chunks_exact(4)
            .map(|p| p[0] as f64)
            .sum::<f64>()
            / (shadows_no_vol.len() / 4) as f64;

        // Frame 2: volumetric shadows ON -> smoke cloud casts soft 4-Moment MBOIT shadow onto opaque island!
        settings.volume.volumetric_shadows = true;
        let (_, _, shadows_with_vol) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(
            renderer.last_vol_shadow_pass_ran(),
            "volume_shadow_gen_pass must run on first enabled frame"
        );
        assert!(
            renderer
                .last_graph_stats()
                .live_pass_names
                .contains(&"volume_shadow_gen_pass"),
            "volume_shadow_gen_pass must be live in RenderGraph"
        );
        let mean_with_vol: f64 = shadows_with_vol
            .chunks_exact(4)
            .map(|p| p[0] as f64)
            .sum::<f64>()
            / (shadows_with_vol.len() / 4) as f64;
        assert!(
            mean_with_vol < mean_no_vol - 1.5,
            "4-Moment MBOIT volumetric shadow must measurably darken opaque surfaces beneath cloud (no_vol={mean_no_vol:.2}, with_vol={mean_with_vol:.2})"
        );

        // Frame 3: static scene -> dirty-cache skips volume_shadow_gen_pass!
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(
            !renderer.last_vol_shadow_pass_ran(),
            "Static volumes & lights must dirty-cache and skip volume_shadow_gen_pass"
        );

        // Frame 4: DebugView::VolumeShadows produces clear visualization
        settings.debug_view = DebugView::VolumeShadows;
        let (_, _, vol_shadow_dbg) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let shadowed_px = vol_shadow_dbg
            .chunks_exact(4)
            .filter(|p| p[2] > p[0].saturating_add(15))
            .count();
        assert!(
            shadowed_px > 20,
            "DebugView::VolumeShadows must clearly highlight volumetric shadow regions ({shadowed_px} shadowed px)"
        );
    }

    #[test]
    fn phase4_global_froxel_volfog_unified_transmittance() {
        use engine_core::camera::ProjectionMode;
        use engine_gpu::context::GpuContext;
        use engine_splat::baker::{bake_scene_script, preset_floating_island};

        let gpu = GpuContext::new_headless().expect("Headless WebGPU adapter");
        let palettes = engine_core::palette::builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.apply_painterly_oil_preset();
        settings.pixel_scale = 1;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());
        camera.projection = ProjectionMode::Perspective;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            192,
            128,
            1,
            &palettes[0],
            &settings,
        );

        // 1. Fog OFF -> zero-cost culling
        settings.volumetric_fog.enabled = false;
        let (_, _, no_fog_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(
            !renderer
                .last_graph_stats()
                .live_pass_names
                .contains(&"volfog_inject_pass"),
            "volfog_inject_pass must be culled when fog is disabled"
        );

        // 2. Fog ON in Perspective (Log-Z) -> live passes + measurable warm atmospheric haze
        settings.volumetric_fog.enabled = true;
        settings.volumetric_fog.density = 0.085;
        settings.volumetric_fog.scattering_color = [0.78, 0.86, 1.0];
        settings.volumetric_fog.height_falloff = 0.15;
        settings.volumetric_fog.max_distance = 36.0;
        let (_, _, persp_fog_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.2,
            1,
        );
        let live = &renderer.last_graph_stats().live_pass_names;
        assert!(
            live.contains(&"volfog_inject_pass") && live.contains(&"volfog_integrate_pass"),
            "Global Froxel Fog must run volfog_inject_pass + volfog_integrate_pass: {:?}",
            live
        );
        let diff_luma: f64 = no_fog_px
            .chunks_exact(4)
            .zip(persp_fog_px.chunks_exact(4))
            .map(|(a, b)| {
                ((a[0] as f64 - b[0] as f64).abs()
                    + (a[1] as f64 - b[1] as f64).abs()
                    + (a[2] as f64 - b[2] as f64).abs())
                    / 3.0
            })
            .sum::<f64>()
            / (no_fog_px.len() / 4) as f64;
        assert!(
            diff_luma > 3.0,
            "Global Froxel Fog must visibly scatter light across depth (diff_luma={diff_luma:.2})"
        );

        // 3. Fog ON in Orthographic (Linear-Z) -> clean render without artifacts
        camera.projection = ProjectionMode::Orthographic;
        let (_, _, ortho_fog_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.4,
            1,
        );
        assert_ne!(persp_fog_px, ortho_fog_px);
    }

    #[test]
    fn phase5_realtime_fluid_sim_and_mpm_injection_60_frames_stable() {
        use crate::volume::{SceneVolumeInput, SceneVolumeItem, VOL_SOURCE_DYNAMIC_SIM};
        use crate::volume_sim::SceneVolumeForce;
        use engine_core::render_settings::VolumeStylizeMode;
        use engine_gpu::context::GpuContext;
        use engine_splat::baker::{bake_scene_script, preset_floating_island};

        let gpu = GpuContext::new_headless().expect("Headless WebGPU adapter");
        let palettes = engine_core::palette::builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.apply_painterly_oil_preset();
        settings.pixel_scale = 2;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            192,
            128,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        let ctr = world.center() + glam::Vec3::new(0.0, 1.0, 0.0);
        // Slot 0: Real-Time GPU 3D Fluid/Smoke Sim with Fuel Combustion + Wind ForceField
        let fluid_vol = SceneVolumeItem {
            entity_id: 501,
            model: glam::Mat4::from_scale_rotation_translation(
                glam::Vec3::new(2.8, 3.2, 2.8),
                glam::Quat::IDENTITY,
                ctr,
            ),
            source_kind: VOL_SOURCE_DYNAMIC_SIM,
            shape_or_sim_slot: 0,
            fbm_octaves: 2,
            fbm_scale: 3.0,
            scroll_vel: [0.0; 3],
            edge_softness: 0.2,
            albedo: [0.85, 0.88, 0.92],
            density_scale: 3.5,
            absorption_scale: 1.1,
            emissive_color: [0.0; 3],
            emissive_intensity: 0.0,
            blackbody_temp_k: 2600.0,
            blackbody_intensity: 1.8,
            phase_g_forward: 0.55,
            phase_g_back: -0.2,
            phase_lobe_blend: 0.7,
            multi_scatter_strength: 0.55,
            cast_volumetric_shadow: true,
            receive_shadows: true,
            stylize_mode: VolumeStylizeMode::SceneDefault,
            sparse_frame: None,
            voxel_size_local: 1.0 / 32.0,
            sim_buoyancy: 3.2,
            sim_vorticity: 2.0,
            sim_dissipation: 0.965,
            sim_fuel_rate: 0.6,
            sim_emitter_radius: 0.24,
            is_mpm_inject: false,
            mpm_splat_radius: 0.2,
            mpm_inject_density: 1.0,
            ..Default::default()
        };
        // Slot 1: MLS-MPM Particle Injection Volume wrapping the island splats
        let mpm_vol = SceneVolumeItem {
            entity_id: 502,
            model: glam::Mat4::from_scale_rotation_translation(
                glam::Vec3::new(4.0, 2.4, 4.0),
                glam::Quat::IDENTITY,
                world.center(),
            ),
            source_kind: VOL_SOURCE_DYNAMIC_SIM,
            shape_or_sim_slot: 1,
            albedo: [0.65, 0.85, 0.95],
            density_scale: 2.0,
            blackbody_temp_k: 0.0,
            blackbody_intensity: 0.0,
            is_mpm_inject: true,
            mpm_splat_radius: 0.25,
            mpm_inject_density: 1.2,
            ..fluid_vol.clone()
        };

        renderer.set_scene_volumes(SceneVolumeInput {
            volumes: vec![fluid_vol, mpm_vol],
            forces: vec![SceneVolumeForce {
                position: ctr.to_array(),
                radius: 20.0,
                direction: [1.0, 0.15, 0.0],
                strength: 2.8,
                kind: 0, // Wind
            }],
            signature: 0x5555_AAAA,
        });

        let mut frame1_px = Vec::new();
        let mut frame60_px = Vec::new();
        for f in 0..60u32 {
            if f == 20 {
                renderer.push_fluid_impulse(ctr.to_array(), [0.0, 1.0, 0.5], 2.5, 4.0);
            }
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                (f as f32) * (1.0 / 60.0),
                1,
            );
            if f == 0 {
                let live = &renderer.last_graph_stats().live_pass_names;
                assert!(
                    live.contains(&"volume_fluid_sim_pass")
                        && live.contains(&"volume_mpm_inject_pass"),
                    "Phase 5 must execute volume_fluid_sim_pass + volume_mpm_inject_pass: {:?}",
                    live
                );
                frame1_px = px;
            } else if f == 59 {
                frame60_px = px;
            }
        }

        // Verify fluid evolved dramatically over 60 frames with zero corruption
        assert_ne!(
            frame1_px, frame60_px,
            "Real-time 3D FluidSim plume must evolve & drift over 60 frames"
        );
        let lit_px = frame60_px
            .chunks_exact(4)
            .filter(|p| p[0] > 10 || p[1] > 10 || p[2] > 10)
            .count();
        assert!(
            lit_px > 200,
            "60-frame FluidSim + MpmInject must stay numerically stable and render cleanly ({lit_px} lit px)"
        );

        // Verify Edit/Play reset cleanly clears & restarts simulation
        renderer.reset_volume_sim();
        let (_, _, reset_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert_ne!(frame60_px, reset_px, "reset_volume_sim must clear accumulated fluid state");
    }

    #[test]
    fn phase_b_volumetric_gaussian_vol3dgs_erf_clip_and_stochastic_modes() {
        use engine_core::palette::builtin_palettes;
        use engine_gpu::context::GpuContext;
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SHADING_MODEL_VOLUMETRIC_MEDIA, SplatGpu,
            covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // Build an opaque base island + overlapping Track B VolumetricMedia Gaussian cloud & hot thermal core
        let mut world = engine_splat::baker::bake_scene_script(
            &engine_splat::baker::preset_floating_island(),
            Some(0.18),
        );
        let base_count = world.splats.len();
        let ctr = world.center();

        let mut splats = world.splats.clone();
        let mut inst_ids = vec![0u32; base_count];

        let cloud_cov = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.45, 0.35, 0.45));
        let fire_cov = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.28, 0.42, 0.28));
        for i in 0..24u32 {
            let a = (i as f32) * 0.52;
            let r = 0.25 + ((i % 4) as f32) * 0.14;
            let p = ctr + glam::Vec3::new(a.cos() * r, 0.65 + ((i % 3) as f32) * 0.18, a.sin() * r);
            splats.push(SplatGpu::new_volumetric(
                p,
                1.6,
                cloud_cov,
                [235, 242, 255],
                0,
                20,
                (i & 3) as u8,
                0.0,
                0.65,
                0.2,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            inst_ids.push(1u32);
        }
        // Hot Blackbody volumetric Gaussian plume overlapping the island floor (tests erf depth clip!)
        for i in 0..10u32 {
            let p = ctr + glam::Vec3::new(-0.35, 0.15 + (i as f32) * 0.14, 0.15);
            splats.push(SplatGpu::new_volumetric(
                p,
                2.2,
                fire_cov,
                [255, 160, 90],
                0,
                21,
                (i & 3) as u8,
                0.92,
                0.35,
                0.15,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            inst_ids.push(2u32);
        }

        let instances = [
            GpuInstance::identity_live(1).with_material_id(0, false),
            GpuInstance::identity_live(2)
                .with_material_id(1, false)
                .with_volumetric_media(true),
            GpuInstance::identity_live(3)
                .with_material_id(2, false)
                .with_volumetric_media(true),
        ];
        let mat_cloud = MaterialGpu::from_params(
            [235, 244, 255],
            1.0,
            0.0,
            0.5,
            0.5,
            1.0,
            [0.0; 3],
            0.0,
            SHADING_MODEL_VOLUMETRIC_MEDIA,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            engine_core::render_settings::FootprintShape::SoftGaussian,
            0,
            20,
            0,
            false,
            true,
            true,
        )
        .with_volumetric_media_params(2.6, 0.9, 0.65, -0.2, 0.75, 0.0, 0.0, 0.6, 0, true, true);
        let mat_fire = MaterialGpu::from_params(
            [255, 180, 110],
            1.0,
            0.0,
            0.5,
            0.5,
            1.0,
            [1.0, 0.35, 0.08],
            1.4,
            SHADING_MODEL_VOLUMETRIC_MEDIA,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            engine_core::render_settings::FootprintShape::SoftGaussian,
            0,
            21,
            0,
            false,
            true,
            true,
        )
        .with_volumetric_media_params(3.2, 1.1, 0.4, -0.15, 0.65, 3000.0, 2.2, 0.5, 0, true, true);

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[MaterialGpu::default(), mat_cloud, mat_fire]);
        assert!(pool.has_vol_media());

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.apply_painterly_oil_preset();
        settings.sort_mode = SortMode::GpuRadix;
        settings.volume.enabled = true;
        settings.volume.vol_splat_blend_mode = VolSplatBlendMode::SortedAlpha;

        let mut camera = OrbitCamera::new_isometric();
        camera.target = ctr + glam::Vec3::new(0.0, 0.4, 0.0);
        camera.distance = 4.6;
        camera.pitch = 0.25;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            160,
            90,
            1,
            &palettes[0],
            &settings,
        );

        // 1. HD-2D SortedAlpha (Vol3DGS analytical Beer-Lambert + erf depth clip)
        let (_, _, sorted_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let live_sorted = renderer.last_graph_stats().live_pass_names.clone();
        assert!(
            live_sorted.contains(&"vol_splat_shade_pass")
                && live_sorted.contains(&"vol_splat_raster_pass")
                && live_sorted.contains(&"vol_dual_composite_pass"),
            "SortedAlpha must run vol_splat_shade + vol_splat_raster + vol_dual_composite: {:?}",
            live_sorted
        );

        // 2. Stylized PBR Pixel Stochastic4Spp (sorting-free 2x2 Blue-Noise + Depth32Float!)
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.volume.vol_splat_blend_mode = VolSplatBlendMode::Stochastic4Spp;
        let (_, _, stoch4_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let live_stoch = renderer.last_graph_stats().live_pass_names.clone();
        assert!(
            live_stoch.contains(&"vol_splat_stochastic_pass")
                && live_stoch.contains(&"vol_splat_stoch_resolve_pass"),
            "Stochastic4Spp must run vol_splat_stochastic + resolve: {:?}",
            live_stoch
        );
        assert_ne!(sorted_px, stoch4_px, "Stylized Stochastic4Spp must differ from HD-2D SortedAlpha");

        // 3. Stochastic1Spp retro 1-bit blue-noise dither
        settings.volume.vol_splat_blend_mode = VolSplatBlendMode::Stochastic1Spp;
        let (_, _, stoch1_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert_ne!(stoch1_px, stoch4_px, "1-SPP and 4-SPP stochastic modes must differ");

        // 4. Diagnostic views: VolSplatTransmittance & VolSplatOverdraw
        settings.debug_view = DebugView::VolSplatTransmittance;
        let (_, _, trans_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let vol_covered_px = trans_px.chunks_exact(4).filter(|p| p[0] > 45).count();
        assert!(
            vol_covered_px > 60,
            "VolSplatTransmittance must visualize volumetric Gaussian coverage ({vol_covered_px} px)"
        );

        settings.debug_view = DebugView::VolSplatOverdraw;
        let (_, _, ov_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let hot_ov_px = ov_px.chunks_exact(4).filter(|p| p[0] > 40 || p[1] > 40).count();
        assert!(
            hot_ov_px > 60,
            "VolSplatOverdraw must visualize overlapping Gaussian splats ({hot_ov_px} px)"
        );

        // 5. Disabling volumes must cleanly exclude VolumetricMedia splats from rendering
        settings.debug_view = DebugView::Final;
        settings.volume.enabled = false;
        let (_, _, no_vol_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert_ne!(stoch4_px, no_vol_px, "VolumetricMedia splats must visibly contribute to final image");
        world.splats.clear();
    }

    #[test]
    fn phase_c_volumetric_gaussian_mboit_bidirectional_shadows() {
        use engine_core::palette::builtin_palettes;
        use engine_gpu::context::GpuContext;
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SHADING_MODEL_VOLUMETRIC_MEDIA, SplatGpu,
            covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // Opaque 3DGS flat ground plane + overhead Volumetric Gaussian cloud (ZERO Smolder VolumeComps!)
        let mut splats = Vec::new();
        let mut inst_ids = Vec::new();
        let tile_cov = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.22, 0.05, 0.22));
        for ix in -8..=8 {
            for iz in -8..=8 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.28, 0.0, iz as f32 * 0.28),
                    0.98,
                    tile_cov,
                    [220, 224, 232],
                    0,
                    1,
                    engine_core::render_settings::FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }
        // Overhead thick VolumetricMedia Gaussian cloud directly under the Sun!
        let cloud_cov = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.55, 0.42, 0.55));
        for i in 0..18u32 {
            let a = (i as f32) * 0.7;
            let r = ((i % 3) as f32) * 0.24;
            splats.push(SplatGpu::new_volumetric(
                glam::Vec3::new(a.cos() * r, 1.9 + ((i % 2) as f32) * 0.18, a.sin() * r),
                3.0,
                cloud_cov,
                [240, 245, 255],
                0,
                25,
                (i & 3) as u8,
                0.0,
                0.6,
                0.3,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
            inst_ids.push(1u32);
        }

        let instances = [
            GpuInstance::identity_live(1).with_material_id(0, false),
            GpuInstance::identity_live(2)
                .with_material_id(1, false)
                .with_volumetric_media(true),
        ];
        let mat_cloud = MaterialGpu::from_params(
            [240, 245, 255],
            1.0,
            0.0,
            0.5,
            0.5,
            1.0,
            [0.0; 3],
            0.0,
            SHADING_MODEL_VOLUMETRIC_MEDIA,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            engine_core::render_settings::FootprintShape::SoftGaussian,
            0,
            25,
            0,
            false,
            true,
            true,
        )
        .with_volumetric_media_params(3.4, 1.2, 0.6, -0.2, 0.72, 0.0, 0.0, 0.5, 0, true, true);

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[MaterialGpu::default(), mat_cloud]);

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.apply_painterly_oil_preset();
        settings.sun_elevation_deg = 78.0; // Nearly overhead sun -> cloud casts shadow straight onto floor!
        settings.sun_azimuth_deg = 25.0;
        settings.sun_intensity = 2.6;
        settings.relight_strength = 1.0;
        settings.volume.enabled = true;
        settings.volume.volumetric_shadows = true;

        // Camera looking down at the floor beneath the overhead cloud
        let mut camera = OrbitCamera::new_isometric();
        camera.target = glam::Vec3::new(0.0, 0.0, 0.0);
        camera.distance = 4.8;
        camera.pitch = 0.78;
        camera.yaw = 0.3;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            160,
            90,
            1,
            &palettes[0],
            &settings,
        );

        let (_, _, with_shad_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let live_names = renderer.last_graph_stats().live_pass_names.clone();
        assert!(
            live_names.contains(&"vol_splat_shadow_pass")
                && live_names.contains(&"volume_shadow_gen_pass"),
            "Standalone Volumetric Gaussian cloud must trigger vol_splat_shadow_pass + volume_shadow_gen_pass: {:?}",
            live_names
        );

        // Verify DebugView::VolumeShadows shows the cloud's soft MBOIT shadow cast onto the ground!
        settings.debug_view = DebugView::VolumeShadows;
        let (_, _, dbg_shad_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        // Shadowed ground pixels have blue-violet tint (b > r + 15) in VolumeShadows diagnostic!
        let shadow_cast_px = dbg_shad_px
            .chunks_exact(4)
            .filter(|p| p[2] > p[0].saturating_add(12))
            .count();
        assert!(
            shadow_cast_px > 40,
            "Volumetric Gaussian cloud must cast measurable MBOIT shadow onto opaque 3DGS floor ({shadow_cast_px} px)"
        );

        // Compare Final image WITH vs WITHOUT volumetric shadows -> shadows visibly darken ground + cloud self-shadow!
        settings.debug_view = DebugView::Final;
        settings.volume.volumetric_shadows = false;
        let (_, _, no_shad_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let sum_with: u64 = with_shad_px.chunks_exact(4).map(|p| (p[0] as u64) + (p[1] as u64) + (p[2] as u64)).sum();
        let sum_without: u64 = no_shad_px.chunks_exact(4).map(|p| (p[0] as u64) + (p[1] as u64) + (p[2] as u64)).sum();
        assert!(
            sum_with < sum_without,
            "4-Moment MBOIT volumetric Gaussian shadow must attenuate scene radiance (with={sum_with} vs without={sum_without})"
        );
    }

    #[test]
    fn extended_render_debug_views_show_flags_split_and_quad_verify_on_gpu() {
        use crate::settings::{DebugQuadPreset, RenderDebugConfig};

        let Ok(gpu) = GpuContext::new_headless() else {
            eprintln!("Skipping GPU extended render debug test: no adapter available");
            return;
        };

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut settings = RenderSettings::default();
        settings.lighting.gi_tier = GiTier::WorldRcVctSsr;
        settings.post.bloom_enabled = true;
        settings.post.bloom_intensity = 0.6;
        let palettes = builtin_palettes();
        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            192,
            128,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );
        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        // 1. Verify G-Buffer material debug views automatically cull all 5 lighting/AO/GI passes!
        for view in [
            DebugView::BaseColor,
            DebugView::Roughness,
            DebugView::Metallic,
            DebugView::MaterialAo,
            DebugView::ShadingModel,
            DebugView::PbrValidator,
        ] {
            settings.debug_view = view;
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.5,
                1,
            );
            assert_eq!(
                renderer.last_graph_stats().culled_pass_names,
                vec![
                    "cluster_froxel_pass",
                    "virtual_hiz_pass",
                    "hybrid_ao_pass",
                    "deferred_pbr_pass",
                    "gi_ssr_composite_pass",
                ],
                "G-Buffer view {view:?} must cull all 5 lighting/AO/GI passes"
            );
            let lit = px.chunks_exact(4).filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8).count();
            assert!(lit > 40, "G-Buffer view {view:?} produced empty output ({lit} lit px)");
        }

        // 2. Verify Direct Lighting sub-views render non-empty & surgically cull Hi-Z / Hybrid AO / GI/SSR
        for view in [
            DebugView::DirectLighting,
            DebugView::DirectDiffuse,
            DebugView::DirectSpecular,
            DebugView::ShadowCascades,
            DebugView::LightComplexity,
            DebugView::Emissive,
        ] {
            settings.debug_view = view;
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.5,
                1,
            );
            assert!(
                renderer
                    .last_graph_stats()
                    .culled_pass_names
                    .contains(&"gi_ssr_composite_pass"),
                "Direct-only view {view:?} must cull gi_ssr_composite_pass"
            );
            let non_zero = px.chunks_exact(4).filter(|p| p[0] > 4 || p[1] > 4 || p[2] > 4).count();
            assert!(non_zero > 20, "Direct view {view:?} rendered empty ({non_zero} px)");
        }

        // 3. Verify Indirect GI / BentNormals / Lookdev / Exposure / Bloom / NaN views render cleanly
        for view in [
            DebugView::IndirectLighting,
            DebugView::SkyIbl,
            DebugView::SurfelVct,
            DebugView::WorldRc,
            DebugView::Ssr,
            DebugView::BentNormals,
            DebugView::LightingOnly,
            DebugView::DetailLighting,
            DebugView::PreTonemapHdr,
            DebugView::Bloom,
            DebugView::FalseColorExposure,
            DebugView::NanInfDetector,
        ] {
            settings.debug_view = view;
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.5,
                1,
            );
            let non_zero = px.chunks_exact(4).filter(|p| p[0] > 4 || p[1] > 4 || p[2] > 4).count();
            assert!(non_zero > 20, "View {view:?} rendered empty ({non_zero} px)");
        }

        // 4. Verify Show Flags isolation: disabling direct_sun visibly reduces DirectLighting radiance
        settings.debug_view = DebugView::DirectLighting;
        settings.debug_config = RenderDebugConfig::default();
        let (_, _, dir_sun_on) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.5,
            1,
        );
        settings.debug_config.show_flags.direct_sun = false;
        let (_, _, dir_sun_off) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.5,
            1,
        );
        let sum_on: u64 = dir_sun_on.chunks_exact(4).map(|p| (p[0] as u64) + (p[1] as u64) + (p[2] as u64)).sum();
        let sum_off: u64 = dir_sun_off.chunks_exact(4).map(|p| (p[0] as u64) + (p[1] as u64) + (p[2] as u64)).sum();
        assert!(
            sum_off < sum_on,
            "Disabling show_flags.direct_sun must reduce direct radiance (on={sum_on} vs off={sum_off})"
        );

        // Verify standalone World 3D RC Show Flag toggles `world_rc_pass` on/off in WorldRcVctSsr
        settings.debug_config = RenderDebugConfig::default();
        settings.debug_view = DebugView::Final;
        settings.lighting.gi_tier = GiTier::WorldRcVctSsr;
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.5,
            1,
        );
        assert!(
            renderer.last_graph_stats().live_pass_names.contains(&"world_rc_pass"),
            "world_rc_pass must run when show_flags.world_rc = true"
        );
        settings.debug_config.show_flags.world_rc = false;
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.5,
            1,
        );
        assert!(
            !renderer.last_graph_stats().live_pass_names.contains(&"world_rc_pass"),
            "world_rc_pass must be skipped when show_flags.world_rc = false: {:?}",
            renderer.last_graph_stats().live_pass_names
        );

        settings.debug_config = RenderDebugConfig::default();

        // 5. Verify single-frame Split-Screen A/B (both G-Buffer & custom direct branch)
        for view in [DebugView::Normals, DebugView::DirectDiffuse, DebugView::IndirectLighting] {
            settings.debug_view = view;
            settings.debug_config.compare_mode = DebugCompareMode::SplitScreen;
            settings.debug_config.split_x = 0.5;
            let (w, h, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.5,
                1,
            );
            // Center vertical divider line at x = w/2 must be bright (~242)
            let mid_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            assert!(
                px[mid_idx] > 180 && px[mid_idx + 1] > 180 && px[mid_idx + 2] > 180,
                "Split-Screen ({view:?}) must draw crisp center divider line, got {:?}",
                &px[mid_idx..mid_idx + 3]
            );
        }

        // 6. Verify single-frame 2x2 Quad Overview across all 3 presets
        settings.debug_view = DebugView::Final;
        settings.debug_config.compare_mode = DebugCompareMode::QuadOverview;
        for preset in [
            DebugQuadPreset::Lighting,
            DebugQuadPreset::Material,
            DebugQuadPreset::GiBreakdown,
        ] {
            settings.debug_config.quad_preset = preset;
            let (w, h, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.5,
                1,
            );
            let mid_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
            assert!(
                px[mid_idx] > 160 && px[mid_idx + 1] > 160,
                "QuadOverview ({preset:?}) must draw crisp center crosshair"
            );
            let non_zero = px.chunks_exact(4).filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8).count();
            assert!(non_zero > 100, "QuadOverview ({preset:?}) rendered empty");
        }
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) as u32) << 31;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let frac = (bits & 0x03FF) as u32;
        if exp == 0 {
            if frac == 0 {
                f32::from_bits(sign)
            } else {
                let val = (frac as f32) * 2.0f32.powi(-24);
                if sign != 0 { -val } else { val }
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        }
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        if exp == 255 {
            return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            sign | 0x7BFF
        } else if new_exp <= 0 {
            sign
        } else {
            sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
        }
    }

    fn run_direct_gpu_fft_bloom_case(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        fft: &BloomFftPipelines,
        fft_n: u32,
        src_w: u32,
        src_h: u32,
        scene_rgba: &[[f32; 4]],
        kernel: &BloomKernelData,
        post: &engine_core::render_settings::PostProcessSettings,
    ) -> (u32, u32, Vec<[f32; 4]>) {
        let (bloom_u, roi) = ConvolutionBloomUniform::from_settings(
            post,
            src_w,
            src_h,
            kernel.width,
            kernel.height,
        );
        let bloom_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("test_bloom_u"),
                contents: bytemuck::bytes_of(&bloom_u),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let exp_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("test_exp"),
                contents: bytemuck::cast_slice(&[1.0f32, 1.0, 0.18, 0.0]),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let kernel_src_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("test_ksrc"),
                contents: bytemuck::cast_slice(&kernel.rgba_f32),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let freq_bytes = bloom_freq_buf_size(fft_n);
        let kernel_freq_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_kfreq"),
            size: freq_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let kernel_energy_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_kenergy"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let freq_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_freq"),
            size: freq_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let scene_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_scene_hdr"),
            size: wgpu::Extent3d {
                width: src_w,
                height: src_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VirtualTargets::SCENE_HDR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut f16_bytes = Vec::with_capacity((src_w * src_h * 8) as usize);
        for px in scene_rgba {
            for &c in px {
                f16_bytes.extend_from_slice(&f32_to_f16_bits(c).to_le_bytes());
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &scene_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &f16_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(src_w * 8),
                rows_per_image: Some(src_h),
            },
            wgpu::Extent3d {
                width: src_w,
                height: src_h,
                depth_or_array_layers: 1,
            },
        );
        let scene_view = scene_tex.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_bloom_out"),
            size: wgpu::Extent3d {
                width: roi.roi_w,
                height: roi.roi_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VirtualTargets::SCENE_HDR_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let unpadded_bpr = roi.roi_w * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_bloom_rb"),
            size: (padded_bpr * roi.roi_h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tier = fft.tier(fft_n);
        let k1_bg = make_bloom_kernel_resample_bg(
            device,
            &fft.kernel_resample_bgl,
            &bloom_buf,
            &kernel_src_buf,
            &kernel_freq_buf,
        );
        let k2_bg = make_bloom_kernel_energy_bg(
            device,
            &fft.kernel_energy_bgl,
            &bloom_buf,
            &kernel_freq_buf,
            &kernel_energy_buf,
        );
        let k3_bg = make_bloom_kernel_vfft_bg(
            device,
            &fft.kernel_vfft_bgl,
            &bloom_buf,
            &kernel_freq_buf,
            &kernel_energy_buf,
        );
        let p1_bg = make_bloom_prefilter_bg(
            device,
            &fft.prefilter_bgl,
            &bloom_buf,
            &exp_buf,
            &scene_view,
            &sampler,
            &freq_buf,
        );
        let p2_bg = make_bloom_convolve_bg(
            device,
            &fft.convolve_bgl,
            &bloom_buf,
            &freq_buf,
            &kernel_freq_buf,
        );
        let p3_bg = make_bloom_hifft_bg(device, &fft.hifft_bgl, &bloom_buf, &freq_buf, &out_view);

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&tier.kernel_resample_hfft);
            cp.set_bind_group(0, &k1_bg, &[]);
            cp.dispatch_workgroups(1, fft_n, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&tier.kernel_energy_reduce);
            cp.set_bind_group(0, &k2_bg, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&tier.kernel_vfft_normalize);
            cp.set_bind_group(0, &k3_bg, &[]);
            cp.dispatch_workgroups(fft_n / 2, 3, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&tier.prefilter_hfft);
            cp.set_bind_group(0, &p1_bg, &[]);
            cp.dispatch_workgroups(1, fft_n, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&tier.vfft_convolve_vifft);
            cp.set_bind_group(0, &p2_bg, &[]);
            cp.dispatch_workgroups(fft_n / 2, 3, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&tier.hifft_crop);
            cp.set_bind_group(0, &p3_bg, &[]);
            cp.dispatch_workgroups(1, roi.roi_h, 1);
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(roi.roi_h),
                },
            },
            wgpu::Extent3d {
                width: roi.roi_w,
                height: roi.roi_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((roi.roi_w * roi.roi_h) as usize);
        for row in 0..roi.roi_h {
            let base = (row * padded_bpr) as usize;
            for x in 0..roi.roi_w {
                let off = base + (x as usize) * 8;
                let r = f16_bits_to_f32(u16::from_le_bytes([mapped[off], mapped[off + 1]]));
                let g = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 2], mapped[off + 3]]));
                let b = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 4], mapped[off + 5]]));
                let a = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 6], mapped[off + 7]]));
                out.push([r, g, b, a]);
            }
        }
        drop(mapped);
        readback.unmap();
        (roi.roi_w, roi.roi_h, out)
    }

    #[test]
    fn fft_convolution_bloom_math_energy_impulse_and_anti_wrap() {
        use crate::bloom_kernel::{BuiltinKernelKind, resolve_builtin_kernel};
        use engine_core::render_settings::{BloomFftSize, PostProcessSettings};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let fft = BloomFftPipelines::new(&gpu.device);
        let optical = resolve_builtin_kernel(BuiltinKernelKind::OpticalAiry);
        let anamorphic = resolve_builtin_kernel(BuiltinKernelKind::AnamorphicStreak);

        // 1. Impulse PSF centration & chromatic tint preservation across ALL 3 FFT tiers (256/512/1024)
        for tier in BloomFftSize::ALL {
            let mut post = PostProcessSettings::default();
            post.bloom_fft_size = tier;
            post.bloom_threshold = 0.0;
            post.bloom_radius = 0.75;

            let (sw, sh) = (192u32, 192u32);
            let mut impulse = vec![[0.0f32, 0.0, 0.0, 1.0]; (sw * sh) as usize];
            // Place a 2x2 bright impulse dead-center
            for dy in 0..2 {
                for dx in 0..2 {
                    impulse[((sh / 2 - 1 + dy) * sw + (sw / 2 - 1 + dx)) as usize] =
                        [24.0, 24.0, 24.0, 1.0];
                }
            }
            let (rw, rh, out) = run_direct_gpu_fft_bloom_case(
                &gpu.device,
                &gpu.queue,
                &fft,
                tier.dim(),
                sw,
                sh,
                &impulse,
                &anamorphic,
                &post,
            );
            // Locate global peak pixel — must land within <= 1px of dead center (zero fftshift drift!)
            let mut best_val = -1.0f32;
            let mut best_xy = (0u32, 0u32);
            for y in 0..rh {
                for x in 0..rw {
                    let p = out[(y * rw + x) as usize];
                    assert!(
                        p[0].is_finite() && p[1].is_finite() && p[2].is_finite(),
                        "Non-finite FFT output at ({x},{y}) tier={tier:?}"
                    );
                    let lum = p[0] + p[1] + p[2];
                    if lum > best_val {
                        best_val = lum;
                        best_xy = (x, y);
                    }
                }
            }
            let cx = rw / 2;
            let cy = rh / 2;
            assert!(
                best_xy.0.abs_diff(cx) <= 2 && best_xy.1.abs_diff(cy) <= 2,
                "Tier {:?} impulse peak drifted: got {:?}, expected near ({cx},{cy})",
                tier,
                best_xy
            );
            // Verify Anamorphic horizontal streak extends further along X than Y AND keeps blue > red tint!
            let off = (rw / 8).max(8);
            let horiz_wing = out[(cy * rw + (cx + off)) as usize];
            let vert_wing = out[((cy + off) * rw + cx) as usize];
            assert!(
                horiz_wing[2] > vert_wing[2] * 2.5,
                "Tier {:?} anamorphic horizontal streak must dominate vertical wing (h={:?}, v={:?})",
                tier,
                horiz_wing,
                vert_wing
            );
            assert!(
                horiz_wing[2] > horiz_wing[0] * 1.5,
                "Tier {:?} scalar luminance normalization must preserve anamorphic cyan-blue tint ({:?})",
                tier,
                horiz_wing
            );
        }

        // 2. Energy conservation on uniform interior (with tight kernel so interior has zero edge dropoff)
        {
            let mut post = PostProcessSettings::default();
            post.bloom_fft_size = BloomFftSize::Low256;
            post.bloom_threshold = 0.0;
            post.bloom_radius = 0.25;
            let (sw, sh) = (128u32, 128u32);
            let uniform_scene = vec![[2.0f32, 2.0, 2.0, 1.0]; (sw * sh) as usize];
            let (rw, rh, out) = run_direct_gpu_fft_bloom_case(
                &gpu.device,
                &gpu.queue,
                &fft,
                256,
                sw,
                sh,
                &uniform_scene,
                &optical,
                &post,
            );
            let center = out[((rh / 2) * rw + (rw / 2)) as usize];
            assert!(
                (center[1] - 2.0).abs() < 0.08,
                "Normalized FFT kernel must conserve uniform interior luminance (~2.0), got {:?}",
                center
            );
        }

        // 3. Anti-wrap-around padding test: bright light on far left edge must NOT bleed to far right edge!
        {
            let mut post = PostProcessSettings::default();
            post.bloom_fft_size = BloomFftSize::Medium512;
            post.bloom_threshold = 0.0;
            post.bloom_radius = 0.6;
            let (sw, sh) = (192u32, 108u32);
            let mut left_edge = vec![[0.0f32, 0.0, 0.0, 1.0]; (sw * sh) as usize];
            for y in (sh / 2 - 4)..(sh / 2 + 4) {
                for x in 0..4 {
                    left_edge[(y * sw + x) as usize] = [40.0, 40.0, 40.0, 1.0];
                }
            }
            let (rw, rh, out) = run_direct_gpu_fft_bloom_case(
                &gpu.device,
                &gpu.queue,
                &fft,
                512,
                sw,
                sh,
                &left_edge,
                &optical,
                &post,
            );
            let left_px = out[((rh / 2) * rw + 1) as usize][1];
            let right_px = out[((rh / 2) * rw + (rw - 2)) as usize][1];
            assert!(left_px > 0.5, "Left-edge light must produce bright left bloom ({left_px})");
            assert!(
                right_px < left_px * 0.01,
                "Zero-pad gutter must eliminate circular wrap bleed (left={left_px}, right={right_px})"
            );
        }
    }

    #[test]
    fn fft_convolution_bloom_dirty_cache_kernel_swap_and_all_tiers() {
        use crate::bloom_kernel::{BuiltinKernelKind, resolve_builtin_kernel};
        use engine_core::render_settings::BloomFftSize;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 2;
        settings.post.bloom_enabled = true;
        settings.post.bloom_intensity = 0.45;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);
        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            320,
            200,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        // Frame 1: must bake kernel spectrum
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(
            renderer.last_bloom_kernel_pass_ran(),
            "First bloom-enabled frame must bake FFT kernel spectrum"
        );

        // Frame 2: unchanged kernel params -> 0 ms cached steady state!
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.016,
            1,
        );
        assert!(
            !renderer.last_bloom_kernel_pass_ran(),
            "Steady-state frame must reuse cached FFT kernel spectrum"
        );

        // Changing threshold/intensity must NOT re-bake kernel spectrum
        settings.post.bloom_threshold = 0.6;
        settings.post.bloom_intensity = 0.7;
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.032,
            1,
        );
        assert!(
            !renderer.last_bloom_kernel_pass_ran(),
            "Changing threshold/intensity must NOT invalidate cached kernel spectrum"
        );

        // Changing kernel scale (`bloom_radius`) MUST re-bake kernel spectrum
        settings.post.bloom_radius = 1.6;
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.048,
            1,
        );
        assert!(
            renderer.last_bloom_kernel_pass_ran(),
            "Changing bloom_radius must trigger dirty kernel spectrum re-bake"
        );

        // Swapping to FilmHalation EXR kernel MUST re-bake
        let halation = resolve_builtin_kernel(BuiltinKernelKind::FilmHalation);
        renderer.set_bloom_kernel(&gpu.device, &gpu.queue, &halation);
        let _ = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &world.splats,
            &camera,
            &settings,
            0.064,
            1,
        );
        assert!(
            renderer.last_bloom_kernel_pass_ran(),
            "Swapping bloom kernel asset must re-bake spectrum"
        );

        // Switching across all 3 FFT tiers (256 / 512 / 1024) + Pre-Filter Boost executes cleanly
        settings.post.bloom_pre_filter_mult = 2.5;
        for tier in [
            BloomFftSize::Low256,
            BloomFftSize::High1024,
            BloomFftSize::Medium512,
        ] {
            settings.post.bloom_fft_size = tier;
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &world.splats,
                &camera,
                &settings,
                0.08,
                1,
            );
            assert!(
                renderer.last_bloom_kernel_pass_ran(),
                "Switching to FFT tier {:?} must re-bake kernel spectrum",
                tier
            );
            let lit = px.chunks_exact(4).filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8).count();
            assert!(lit > 100, "FFT tier {:?} rendered empty output", tier);
        }
    }

    #[test]
    fn white_furnace_energy_conservation_across_roughness_and_metal() {
        use engine_core::camera::ProjectionMode;
        use engine_core::lighting::{SceneLightingInput, SceneSkyLight};
        use engine_core::render_settings::{
            ColorManagementSettings, DitherMode, ExposureMode, FootprintShape,
            StylizationPipelineMode, TonemapperKind,
        };
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SplatGpu, covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut splats = Vec::new();
        let mut inst_ids = Vec::new();
        let cov = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.45, 0.08, 0.45));
        for ix in -4..=4 {
            for iz in -4..=4 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.35, 0.0, iz as f32 * 0.35),
                    1.0,
                    cov,
                    [255, 255, 255],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }
        let instances = [GpuInstance::identity_live(1).with_material_id(0, false)];

        let palettes = builtin_palettes();
        let true_color_pal = palettes
            .iter()
            .find(|p| p.bypass)
            .expect("True Color palette");
        let mut settings = RenderSettings::default();
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.pixel_scale = 1;
        settings.sun_intensity = 0.0;
        settings.relight_strength = 1.0;
        settings.use_color_ramps = false;
        settings.dither_mode = DitherMode::None;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        settings.lighting.ao_enabled = false;
        settings.lighting.gi_tier = GiTier::SkyShOnly;
        settings.lighting.sky_intensity = 1.0;
        settings.lighting.shadow_tint = [1.0, 1.0, 1.0];
        settings.post.bloom_intensity = 0.0;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = 0.0;
        settings.color = ColorManagementSettings {
            tonemapper: TonemapperKind::None,
            ..Default::default()
        };

        let mut camera = OrbitCamera::new_isometric();
        camera.projection = ProjectionMode::Perspective;
        camera.target = glam::Vec3::ZERO;
        camera.distance = 2.4;
        camera.pitch = 1.45;
        camera.yaw = 0.0;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            1,
            &true_color_pal,
            &settings,
        );
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-3.0, -1.0, -3.0],
            scene_bounds_max: [3.0, 2.0, 3.0],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: true,
                intensity: 0.5,
                zenith_srgb: [1.0, 1.0, 1.0],
                horizon_srgb: [1.0, 1.0, 1.0],
                ground_srgb: [1.0, 1.0, 1.0],
                procedural_atmosphere: false,
            },
            ..Default::default()
        });

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        for (rough, metal) in [(0.15_f32, 0.0_f32), (0.85, 0.0), (0.15, 1.0), (0.85, 1.0)] {
            let mat = MaterialGpu::from_params(
                [255, 255, 255],
                1.0,
                metal,
                rough,
                1.0,
                1.0,
                [0.0; 3],
                0.0,
                1,
                0.0,
                0.1,
                [255, 255, 255],
                0.0,
                FootprintShape::HardDisc,
                0,
                0,
                0,
                false,
                true,
                false,
            );
            pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
            pool.upload_materials(&gpu.device, &gpu.queue, &[mat]);
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            let idx = (32 * 64 + 32) * 4;
            let lum = px[idx] as f32 * 0.2126 + px[idx + 1] as f32 * 0.7152 + px[idx + 2] as f32 * 0.0722;
            // Unit white sky at intensity 0.5 corresponds to linear 0.50 (~187 sRGB byte).
            assert!(
                (150.0..=215.0).contains(&lum),
                "White furnace failed for rough={rough}, metal={metal}: center sRGB={:?}, lum={lum:.1}",
                &px[idx..idx + 4]
            );
        }
    }

    #[test]
    fn zero_sky_floor_leaves_dark_unlit_volume_and_fog() {
        use engine_core::lighting::{SceneLightingInput, SceneSkyLight};
        use engine_core::render_settings::{
            ColorManagementSettings, DitherMode, ExposureMode, FootprintShape,
            StylizationPipelineMode, TonemapperKind,
        };
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SHADING_MODEL_VOLUMETRIC_MEDIA, SplatGpu,
            covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let cov = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::splat(0.65));
        let splats = vec![SplatGpu::new_volumetric(
            glam::Vec3::ZERO,
            2.5,
            cov,
            [230, 235, 245],
            0,
            20,
            0,
            0.0,
            0.0,
            0.0,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        )];
        let inst_ids = vec![0u32];
        let instances = [GpuInstance::identity_live(1)
            .with_material_id(0, false)
            .with_volumetric_media(true)];
        let mat_vol = MaterialGpu::from_params(
            [230, 235, 245],
            1.0,
            0.0,
            0.5,
            0.5,
            1.0,
            [0.0; 3],
            0.0,
            SHADING_MODEL_VOLUMETRIC_MEDIA,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::SoftGaussian,
            0,
            20,
            0,
            false,
            true,
            true,
        );

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[mat_vol]);

        let palettes = builtin_palettes();
        let true_color_pal = palettes
            .iter()
            .find(|p| p.bypass)
            .expect("True Color palette");
        let mut settings = RenderSettings::default();
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.pixel_scale = 1;
        settings.background_srgb = [0.0, 0.0, 0.0];
        settings.sun_intensity = 0.0;
        settings.relight_strength = 1.0;
        settings.use_color_ramps = false;
        settings.dither_mode = DitherMode::None;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        settings.lighting.ao_enabled = false;
        settings.volume.enabled = true;
        settings.volumetric_fog.enabled = true;
        settings.volumetric_fog.density = 0.25;
        settings.post.bloom_intensity = 0.0;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = 0.0;
        settings.color = ColorManagementSettings {
            tonemapper: TonemapperKind::None,
            ..Default::default()
        };

        let mut camera = OrbitCamera::new_isometric();
        camera.target = glam::Vec3::ZERO;
        camera.distance = 3.2;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            1,
            &true_color_pal,
            &settings,
        );
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-3.0, -3.0, -3.0],
            scene_bounds_max: [3.0, 3.0, 3.0],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: false,
                intensity: 0.0,
                procedural_atmosphere: false,
                ..Default::default()
            },
            ..Default::default()
        });

        let (_, _, px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let max_rgb = px
            .chunks_exact(4)
            .map(|c| c[0].max(c[1]).max(c[2]))
            .max()
            .unwrap_or(0);
        assert!(
            max_rgb <= 2,
            "Unlit volume + fog with disabled sky/sun must have zero sky ambient floor, got max RGB={max_rgb}"
        );
    }

    #[test]
    fn rc_m1_anisotropic_clipmap_thin_wall_isolation_and_enclosed_bounce() {
        use engine_core::camera::ProjectionMode;
        use engine_core::lighting::{SceneLightingInput, SceneSkyLight};
        use engine_core::render_settings::{
            ColorManagementSettings, DitherMode, ExposureMode, FootprintShape,
            StylizationPipelineMode, TonemapperKind,
        };
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SplatGpu, covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // Enclosed box with a thin dividing wall at X = 0.0:
        // - Sunlight shines purely from +X -> (-0.98, 0.2, 0.0) onto the bright red +X side of the divider.
        // - The camera views the shadowed -X side of the divider inside a closed ceiling/floor/back-wall alcove.
        // Verifies: (1) zero +X red bleed through thin divider to -X side,
        //           (2) zero sky leak through enclosed ceiling even with bright blue sky enabled,
        //           (3) bit-identical determinism on static consecutive frames.
        let mut splats = Vec::new();
        let mut inst_ids = Vec::new();
        let cov_yz = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.05, 0.24, 0.24));
        let cov_xz = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.24, 0.05, 0.24));

        let cov_xy = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.24, 0.24, 0.05));

        // Thin divider at x = 0.0 (mat 0: neutral gray)
        for iy in -6..=6 {
            for iz in -6..=6 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(0.0, iy as f32 * 0.22, iz as f32 * 0.22),
                    1.0,
                    cov_yz,
                    [180, 180, 180],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::NEG_X,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }
        // Bright red sunlit receiver slab on +X side at x = +0.28 (mat 1: pure crimson)
        for iy in -5..=5 {
            for iz in -5..=5 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(0.28, iy as f32 * 0.22, iz as f32 * 0.22),
                    1.0,
                    cov_yz,
                    [255, 25, 20],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::X,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(1u32);
            }
        }
        // Enclosed -X chamber: roof & floor (y = +-1.32), back wall behind camera (x = -2.20),
        // and +-Z side walls (z = +-1.32) so sky is completely enclosed.
        for ix in -10..=0 {
            for iz in -6..=6 {
                for sy in [-1.32_f32, 1.32_f32] {
                    let nrm = if sy > 0.0 { glam::Vec3::NEG_Y } else { glam::Vec3::Y };
                    splats.push(SplatGpu::new(
                        glam::Vec3::new(ix as f32 * 0.22, sy, iz as f32 * 0.22),
                        1.0,
                        cov_xz,
                        [160, 160, 160],
                        0,
                        0,
                        FootprintShape::HardDisc,
                        0,
                        nrm,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                    inst_ids.push(0u32);
                }
            }
        }
        for iy in -6..=6 {
            for iz in -6..=6 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(-2.20, iy as f32 * 0.22, iz as f32 * 0.22),
                    1.0,
                    cov_yz,
                    [160, 160, 160],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::X,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
            for ix in -10..=0 {
                for sz in [-1.32_f32, 1.32_f32] {
                    let nrm = if sz > 0.0 { glam::Vec3::NEG_Z } else { glam::Vec3::Z };
                    splats.push(SplatGpu::new(
                        glam::Vec3::new(ix as f32 * 0.22, iy as f32 * 0.22, sz),
                        1.0,
                        cov_xy,
                        [160, 160, 160],
                        0,
                        0,
                        FootprintShape::HardDisc,
                        0,
                        nrm,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                    inst_ids.push(0u32);
                }
            }
        }

        let instances = [
            GpuInstance::identity_live(1).with_material_id(0, false),
            GpuInstance::identity_live(2).with_material_id(1, false),
        ];
        let mat_gray = MaterialGpu::from_params(
            [180, 180, 180],
            1.0,
            0.0,
            0.9,
            0.0,
            1.0,
            [0.0; 3],
            0.0,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );
        let mat_red = MaterialGpu::from_params(
            [255, 25, 20],
            1.0,
            0.0,
            0.9,
            0.0,
            1.0,
            [0.0; 3],
            0.0,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[mat_gray, mat_red]);

        let true_color_pal = builtin_palettes()
            .into_iter()
            .find(|p| p.bypass)
            .expect("True Color palette");

        let mut settings = RenderSettings::default();
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.pixel_scale = 1;
        settings.background_srgb = [0.0, 0.0, 0.0];
        settings.sun_azimuth_deg = 90.0;
        settings.sun_elevation_deg = 15.0;
        settings.sun_intensity = 4.5;
        settings.relight_strength = 1.0;
        settings.use_color_ramps = false;
        settings.dither_mode = DitherMode::None;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        settings.lighting.gi_tier = GiTier::SurfelVct;
        settings.lighting.ao_enabled = false;
        settings.lighting.surfel_gi_intensity = 1.0;
        settings.lighting.sky_intensity = 0.8;
        settings.post.bloom_intensity = 0.0;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = 0.0;
        settings.color = ColorManagementSettings {
            tonemapper: TonemapperKind::None,
            ..Default::default()
        };

        let mut camera = OrbitCamera::new_isometric();
        camera.projection = ProjectionMode::Perspective;
        camera.target = glam::Vec3::new(0.0, 0.0, 0.0);
        camera.distance = 1.25;
        camera.pitch = 0.0;
        camera.yaw = -std::f32::consts::FRAC_PI_2; // looking from -X toward x=0 wall

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            1,
            &true_color_pal,
            &settings,
        );
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-3.0, -2.0, -2.0],
            scene_bounds_max: [1.0, 2.0, 2.0],
            sun_cast_shadows: true,
            sky: SceneSkyLight {
                enabled: true,
                intensity: 1.0,
                zenith_srgb: [0.15, 0.45, 1.0],
                horizon_srgb: [0.25, 0.55, 1.0],
                ground_srgb: [0.05, 0.05, 0.05],
                procedural_atmosphere: false,
            },
            ..Default::default()
        });

        // Warmup multi-bounce surfel clipmap
        for _ in 0..18 {
            let _ = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
        }
        let (_, _, f12) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let (_, _, f13) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );

        // Static zero-shimmer check
        assert_eq!(f12, f13, "Static M1 surfel clipmap frames must be bit-identical");

        // Center pixel looks directly at shadowed -X wall inside enclosed chamber
        let idx = (32 * 64 + 32) * 4;
        let r = f13[idx] as i32;
        let g = f13[idx + 1] as i32;
        let b = f13[idx + 2] as i32;
        assert!(
            (r - g).abs() <= 18,
            "Shadowed -X wall bled red across thin wall from +X crimson slab: RGB=({r}, {g}, {b})"
        );
        assert!(
            b < 45 && (b - g).abs() <= 20,
            "Enclosed -X chamber leaked blue sky through roof/wall: RGB=({r}, {g}, {b})"
        );
    }

    #[test]
    fn rc_m2_world_rc_static_zero_shimmer_and_contact_ao_grounding() {
        use engine_core::camera::ProjectionMode;
        use engine_core::lighting::{SceneLightingInput, SceneSkyLight};
        use engine_core::render_settings::{
            ColorManagementSettings, DitherMode, ExposureMode, FootprintShape,
            StylizationPipelineMode, TonemapperKind,
        };
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SplatGpu, covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // L-shaped corner: horizontal floor y=0 + vertical wall at z=-0.6 rising to y=1.6
        let mut splats = Vec::new();
        let mut inst_ids = Vec::new();
        let cov_xz = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.24, 0.05, 0.24));
        let cov_xy = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.24, 0.24, 0.05));

        for ix in -8..=8 {
            for iz in -3..=8 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.20, 0.0, iz as f32 * 0.20),
                    1.0,
                    cov_xz,
                    [220, 220, 220],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
            for iy in 0..=8 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.20, iy as f32 * 0.20, -0.60),
                    1.0,
                    cov_xy,
                    [220, 220, 220],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Z,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }

        let instances = [GpuInstance::identity_live(1).with_material_id(0, false)];
        let mat_neutral = MaterialGpu::from_params(
            [220, 220, 220],
            1.0,
            0.0,
            0.85,
            0.0,
            1.0,
            [0.0; 3],
            0.0,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[mat_neutral]);

        let true_color_pal = builtin_palettes()
            .into_iter()
            .find(|p| p.bypass)
            .expect("True Color palette");

        let mut settings = RenderSettings::default();
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.pixel_scale = 1;
        settings.sun_intensity = 0.0;
        settings.relight_strength = 1.0;
        settings.use_color_ramps = false;
        settings.dither_mode = DitherMode::None;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        settings.lighting.gi_tier = GiTier::WorldRcVctSsr;
        settings.lighting.ao_enabled = true;
        settings.lighting.ao_radius = 1.25;
        settings.lighting.ao_intensity = 1.25;
        settings.lighting.ao_min_floor = 0.25;
        settings.lighting.sky_intensity = 1.0;
        settings.post.bloom_intensity = 0.0;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = 0.0;
        settings.color = ColorManagementSettings {
            tonemapper: TonemapperKind::None,
            ..Default::default()
        };

        let mut camera = OrbitCamera::new_isometric();
        camera.projection = ProjectionMode::Perspective;
        camera.target = glam::Vec3::new(0.0, 0.25, 0.15);
        camera.distance = 2.2;
        camera.pitch = 0.55;
        camera.yaw = 0.0;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            1,
            &true_color_pal,
            &settings,
        );
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-2.0, -0.5, -1.5],
            scene_bounds_max: [2.0, 2.5, 2.0],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: true,
                intensity: 0.7,
                zenith_srgb: [1.0, 1.0, 1.0],
                horizon_srgb: [0.95, 0.95, 0.95],
                ground_srgb: [0.4, 0.4, 0.4],
                procedural_atmosphere: false,
            },
            ..Default::default()
        });

        // 1. Perspective static frames (ensure world_rc_pass runs live and frames 10 == 11)
        for _ in 0..10 {
            let _ = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
        }
        assert!(
            renderer.last_graph_stats().live_pass_names.contains(&"world_rc_pass"),
            "world_rc_pass must execute live in Tier 3 WorldRcVctSsr: {:?}",
            renderer.last_graph_stats().live_pass_names
        );
        let (_, _, p10) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let (_, _, p11) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert_eq!(p10, p11, "Perspective M2 frames must be bit-identical (zero shimmer)");

        // 2. Orthographic parity & static determinism check
        camera.projection = ProjectionMode::Orthographic;
        camera.ortho_half_height = 1.4;
        for _ in 0..4 {
            let _ = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
        }
        let (_, _, o1) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let (_, _, o2) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert_eq!(o1, o2, "Orthographic M2 frames must be bit-identical (zero shimmer)");

        // 3. Contact Bitmask GTAO check: debug view Ao shows corner significantly darker than open flat floor
        settings.debug_view = DebugView::Ao;
        let (_, _, ao_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let ao_slice = ao_px.as_slice();
        let min_ao = (20..44)
            .flat_map(|y| (24..40).map(move |x| ao_slice[(y * 64 + x) * 4]))
            .min()
            .unwrap_or(255);
        let max_ao = (44..58)
            .flat_map(|y| (24..40).map(move |x| ao_slice[(y * 64 + x) * 4]))
            .max()
            .unwrap_or(0);
        assert!(
            (min_ao as u16) + 20 < (max_ao as u16),
            "Soft Voxel Cone AO must darken ground-wall corner relative to open floor: corner_min={min_ao}, open_floor_max={max_ao}"
        );
    }

    #[test]
    fn rc_m3_60_frame_energy_stability_glossy_ssr_and_clearcoat_conservation() {
        use engine_core::camera::ProjectionMode;
        use engine_core::lighting::{SceneLightingInput, SceneSkyLight};
        use engine_core::render_settings::{
            ColorManagementSettings, DitherMode, ExposureMode, FootprintShape,
            StylizationPipelineMode, TonemapperKind,
        };
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SplatGpu, covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let true_color_pal = builtin_palettes()
            .into_iter()
            .find(|p| p.bypass)
            .expect("True Color palette");

        // 1. White-furnace Clearcoat energy conservation test: clearcoat = 1.0 under uniform 0.5 white sky
        let mut wf_splats = Vec::new();
        let mut wf_inst_ids = Vec::new();
        let cov_xz = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.35, 0.06, 0.35));
        for ix in -4..=4 {
            for iz in -4..=4 {
                wf_splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.30, 0.0, iz as f32 * 0.30),
                    1.0,
                    cov_xz,
                    [255, 255, 255],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                wf_inst_ids.push(0u32);
            }
        }
        let wf_inst = [GpuInstance::identity_live(1).with_material_id(0, false)];
        let mat_clearcoat = MaterialGpu::from_params(
            [255, 255, 255],
            1.0,
            0.0,
            0.35,
            1.0,
            1.0,
            [0.0; 3],
            0.0,
            2, // SHADING_CLEAR_COAT
            1.0,
            0.12,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );
        let mut wf_pool = GpuSplatPool::new(&gpu.device, wf_splats.len());
        wf_pool.upload_rest_instanced(&gpu.device, &gpu.queue, &wf_splats, &wf_inst_ids, &wf_inst);
        wf_pool.upload_materials(&gpu.device, &gpu.queue, &[mat_clearcoat]);

        let mut settings = RenderSettings::default();
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.pixel_scale = 1;
        settings.sun_intensity = 0.0;
        settings.relight_strength = 1.0;
        settings.use_color_ramps = false;
        settings.dither_mode = DitherMode::None;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        settings.lighting.ao_enabled = false;
        settings.lighting.gi_tier = GiTier::WorldRcVctSsr;
        settings.lighting.sky_intensity = 1.0;
        settings.post.bloom_intensity = 0.0;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = 0.0;
        settings.color = ColorManagementSettings {
            tonemapper: TonemapperKind::None,
            ..Default::default()
        };

        let mut wf_cam = OrbitCamera::new_isometric();
        wf_cam.projection = ProjectionMode::Perspective;
        wf_cam.target = glam::Vec3::ZERO;
        wf_cam.distance = 2.4;
        wf_cam.pitch = 1.35;
        wf_cam.yaw = 0.0;

        let mut wf_renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            1,
            &true_color_pal,
            &settings,
        );
        wf_renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-3.0, -1.0, -3.0],
            scene_bounds_max: [3.0, 2.0, 3.0],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: true,
                intensity: 0.5,
                zenith_srgb: [1.0, 1.0, 1.0],
                horizon_srgb: [1.0, 1.0, 1.0],
                ground_srgb: [1.0, 1.0, 1.0],
                procedural_atmosphere: false,
            },
            ..Default::default()
        });
        for _ in 0..3 {
            let _ = wf_renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &wf_pool,
                &wf_splats,
                &wf_cam,
                &settings,
                0.0,
                1,
            );
        }
        let (_, _, wf_px) = wf_renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &wf_pool,
            &wf_splats,
            &wf_cam,
            &settings,
            0.0,
            1,
        );
        let c_idx = (32 * 64 + 32) * 4;
        let wf_lum = wf_px[c_idx] as f32 * 0.2126
            + wf_px[c_idx + 1] as f32 * 0.7152
            + wf_px[c_idx + 2] as f32 * 0.0722;
        assert!(
            (150.0..=210.0).contains(&wf_lum),
            "Clearcoat white furnace must conserve energy (~187 sRGB), got lum={wf_lum:.1}, RGB={:?}",
            &wf_px[c_idx..c_idx + 4]
        );

        // 2. 60-frame multi-bounce stability + glossy rough=0.28 SSR floor reflection test
        let mut ssr_splats = Vec::new();
        let mut ssr_ids = Vec::new();
        // Glossy floor at y=0 (mat 0: rough = 0.28, diffuse albedo gray)
        for ix in -8..=8 {
            for iz in -8..=8 {
                ssr_splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.22, 0.0, iz as f32 * 0.22),
                    1.0,
                    cov_xz,
                    [160, 160, 165],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                ssr_ids.push(0u32);
            }
        }
        // Overhead bright magenta-orange emissive panel at z=-0.9, y=0.55..1.15 (mat 1)
        let cov_xy = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.26, 0.26, 0.08));
        for ix in -3..=3 {
            for iy in 2..=5 {
                ssr_splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.22, iy as f32 * 0.22, -0.85),
                    1.0,
                    cov_xy,
                    [255, 160, 40],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Z,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                ssr_ids.push(1u32);
            }
        }
        let ssr_inst = [
            GpuInstance::identity_live(1).with_material_id(0, false),
            GpuInstance::identity_live(2).with_material_id(1, false),
        ];
        let mat_glossy_floor = MaterialGpu::from_params(
            [160, 160, 165],
            1.0,
            0.0,
            0.28,
            0.5,
            1.0,
            [0.0; 3],
            0.0,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );
        let mat_emissive = MaterialGpu::from_params(
            [255, 160, 40],
            1.0,
            0.0,
            0.85,
            0.0,
            1.0,
            [1.0, 0.55, 0.12],
            4.0,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );
        let mut ssr_pool = GpuSplatPool::new(&gpu.device, ssr_splats.len());
        ssr_pool.upload_rest_instanced(&gpu.device, &gpu.queue, &ssr_splats, &ssr_ids, &ssr_inst);
        ssr_pool.upload_materials(&gpu.device, &gpu.queue, &[mat_glossy_floor, mat_emissive]);

        let mut cam = OrbitCamera::new_isometric();
        cam.projection = ProjectionMode::Perspective;
        cam.target = glam::Vec3::new(0.0, 0.25, -0.15);
        cam.distance = 2.4;
        cam.pitch = 0.28;
        cam.yaw = 0.0;

        settings.background_srgb = [0.0, 0.0, 0.0];
        settings.lighting.sky_intensity = 0.05;
        settings.lighting.gi_diffuse_color_boost = 1.25;
        settings.lighting.ssr_max_roughness = 0.45;
        settings.lighting.ssr_intensity = 1.0;

        let mut ssr_renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            1,
            &true_color_pal,
            &settings,
        );
        ssr_renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-2.5, -0.5, -2.5],
            scene_bounds_max: [2.5, 2.5, 2.5],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: false,
                intensity: 0.0,
                procedural_atmosphere: false,
                ..Default::default()
            },
            ..Default::default()
        });

        let mut px_f30 = Vec::new();
        let mut px_f60 = Vec::new();
        for f in 0..60 {
            let (_, _, px) = ssr_renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &ssr_pool,
                &ssr_splats,
                &cam,
                &settings,
                0.0,
                1,
            );
            if f == 29 {
                px_f30 = px;
            } else if f == 59 {
                px_f60 = px;
            }
        }
        assert_eq!(px_f30, px_f60, "60-frame static GI/SSR energy must remain strictly convergent/stable");

        // Verify SSR debug view captures glossy floor reflection of warm emissive block at rough=0.28
        settings.debug_view = DebugView::Ssr;
        let (_, _, ssr_px) = ssr_renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &ssr_pool,
            &ssr_splats,
            &cam,
            &settings,
            0.0,
            1,
        );
        let max_floor_ssr = (36..62)
            .flat_map(|y| {
                let s = ssr_px.as_slice();
                (16..48).map(move |x| s[(y * 64 + x) * 4])
            })
            .max()
            .unwrap_or(0);
        assert!(
            max_floor_ssr > 30,
            "Glossy rough=0.28 floor must show coherent Hi-Z SSR reflection of emissive panel, max_r={max_floor_ssr}"
        );
    }

    #[test]
    fn world_rc_offscreen_bounce_and_thin_wall_isolation() {
        use engine_core::camera::ProjectionMode;
        use engine_core::lighting::{SceneLightingInput, SceneSkyLight};
        use engine_core::render_settings::{
            ColorManagementSettings, DitherMode, ExposureMode, FootprintShape,
            StylizationPipelineMode, TonemapperKind,
        };
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SplatGpu, covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // Visible white receiver wall at z = -1.2 (faces +Z toward camera at z = +0.5).
        // Bright emissive red wall strictly BEHIND camera at z = +1.8 (100% off-screen!).
        // Thin opaque neutral wall at x = +1.4 separating the dark side chamber (x in [1.8, 3.0]).
        let mut splats = Vec::new();
        let mut inst_ids = Vec::new();
        let cov_xy = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.28, 0.28, 0.06));
        let cov_yz = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.06, 0.28, 0.28));
        let cov_xz = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(0.28, 0.06, 0.28));

        // 1. Visible white wall at z = -1.2 (mat 0)
        for ix in -4..=4 {
            for iy in -2..=4 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.22, iy as f32 * 0.22, -1.20),
                    1.0,
                    cov_xy,
                    [235, 235, 235],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Z,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }
        // 2. Off-screen emissive red wall strictly behind camera at z = +1.8 (mat 1, faces -Z)
        for ix in -5..=5 {
            for iy in -2..=4 {
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.22, iy as f32 * 0.22, 1.80),
                    1.0,
                    cov_xy,
                    [255, 20, 20],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::NEG_Z,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(1u32);
            }
        }
        // 3. Enclosed 6-sided dark chamber around x in [1.4, 3.4], y in [-0.66, 1.10], z in [-1.20, 1.40]
        // separated by a single thin wall at x = 1.40 from the external offscreen red wall and sky!
        for iy in -3..=5 {
            for iz in -6..=7 {
                // Thin separator wall at x = 1.40 (faces +X into chamber)
                splats.push(SplatGpu::new(
                    glam::Vec3::new(1.40, iy as f32 * 0.22, iz as f32 * 0.20),
                    1.0,
                    cov_yz,
                    [160, 160, 160],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::X,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
                // Far right wall at x = 3.40 (faces -X into chamber)
                splats.push(SplatGpu::new(
                    glam::Vec3::new(3.40, iy as f32 * 0.22, iz as f32 * 0.20),
                    1.0,
                    cov_yz,
                    [160, 160, 160],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::NEG_X,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }
        for ix in 7..=17 {
            for iy in -3..=5 {
                // Back wall at z = -1.20 (faces +Z)
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.20, iy as f32 * 0.22, -1.20),
                    1.0,
                    cov_xy,
                    [220, 220, 220],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Z,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
                // Front wall behind camera inside chamber at z = +1.40 (faces -Z)
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.20, iy as f32 * 0.22, 1.40),
                    1.0,
                    cov_xy,
                    [160, 160, 160],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::NEG_Z,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }
        for ix in 7..=17 {
            for iz in -6..=7 {
                // Roof at y = +1.10 (faces -Y)
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.20, 1.10, iz as f32 * 0.20),
                    1.0,
                    cov_xz,
                    [160, 160, 160],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::NEG_Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
                // Floor at y = -0.66 (faces +Y)
                splats.push(SplatGpu::new(
                    glam::Vec3::new(ix as f32 * 0.20, -0.66, iz as f32 * 0.20),
                    1.0,
                    cov_xz,
                    [160, 160, 160],
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                inst_ids.push(0u32);
            }
        }

        let instances = [
            GpuInstance::identity_live(1).with_material_id(0, false),
            GpuInstance::identity_live(2).with_material_id(1, false),
        ];
        let mat_white = MaterialGpu::from_params(
            [235, 235, 235],
            1.0,
            0.0,
            0.90,
            0.0,
            1.0,
            [0.0; 3],
            0.0,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );
        let mat_red_emissive = MaterialGpu::from_params(
            [255, 20, 20],
            1.0,
            0.0,
            0.90,
            0.0,
            1.0,
            [1.0, 0.03, 0.03],
            5.5,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[mat_white, mat_red_emissive]);

        let true_color_pal = builtin_palettes()
            .into_iter()
            .find(|p| p.bypass)
            .expect("True Color palette");

        let mut settings = RenderSettings::default();
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.pixel_scale = 1;
        settings.sun_intensity = 0.0;
        settings.relight_strength = 1.0;
        settings.use_color_ramps = false;
        settings.dither_mode = DitherMode::None;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        settings.lighting.gi_tier = GiTier::WorldRcVctSsr;
        settings.lighting.ao_enabled = false;
        settings.lighting.sky_intensity = 0.0;
        settings.lighting.surfel_gi_intensity = 1.25;
        settings.post.bloom_intensity = 0.0;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = 0.0;
        settings.color = ColorManagementSettings {
            tonemapper: TonemapperKind::None,
            ..Default::default()
        };

        // Camera at (0, 0.2, +0.4) looking toward (0, 0.2, -1.2): emissive wall at z=+1.8 is strictly behind camera!
        let mut camera = OrbitCamera::new_isometric();
        camera.projection = ProjectionMode::Perspective;
        camera.target = glam::Vec3::new(0.0, 0.2, -1.2);
        camera.distance = 1.6;
        camera.pitch = 0.0;
        camera.yaw = 0.0;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            1,
            &true_color_pal,
            &settings,
        );
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-3.0, -1.0, -2.5],
            scene_bounds_max: [3.5, 2.0, 2.5],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: false,
                intensity: 0.0,
                procedural_atmosphere: false,
                ..Default::default()
            },
            ..Default::default()
        });

        for _ in 0..18 {
            let _ = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
        }
        assert!(
            renderer.last_graph_stats().live_pass_names.contains(&"world_rc_pass"),
            "world_rc_pass must be live for offscreen bounce verification"
        );
        let (_, _, f12) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let (_, _, f13) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert_eq!(f12, f13, "Perspective World RC frames must be bit-identical");

        let center_idx = (32 * 64 + 32) * 4;
        let r = f13[center_idx] as i32;
        let g = f13[center_idx + 1] as i32;
        assert!(
            r > g + 8,
            "Visible white wall must receive off-screen red bounce from wall behind camera: RGB=({r}, {g}, {})",
            f13[center_idx + 2]
        );

        // Orthographic static parity check
        camera.projection = ProjectionMode::Orthographic;
        camera.ortho_half_height = 1.1;
        for _ in 0..4 {
            let _ = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
        }
        let (_, _, o1) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let (_, _, o2) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert_eq!(o1, o2, "Orthographic World RC frames must be bit-identical");

        // Thin-wall chamber isolation check: move camera inside enclosed chamber (x = 2.4, looking at z = -1.2)
        // under blue sky and intense external red wall -> interior must neither bleed red nor leak sky blue!
        camera.projection = ProjectionMode::Perspective;
        camera.target = glam::Vec3::new(2.4, 0.2, -1.2);
        camera.distance = 1.1;
        settings.lighting.sky_intensity = 1.2;
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-3.0, -1.0, -2.5],
            scene_bounds_max: [3.5, 2.0, 2.5],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: true,
                intensity: 1.2,
                zenith_srgb: [0.15, 0.45, 1.0],
                horizon_srgb: [0.25, 0.55, 1.0],
                ground_srgb: [0.10, 0.25, 0.60],
                procedural_atmosphere: false,
            },
            ..Default::default()
        });
        for _ in 0..12 {
            let _ = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
        }
        let (_, _, ch_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let ch_r = ch_px[center_idx] as i32;
        let ch_g = ch_px[center_idx + 1] as i32;
        let ch_b = ch_px[center_idx + 2] as i32;
        assert!(
            (ch_r - ch_g).abs() <= 18,
            "Enclosed dark chamber bled external red wall across thin wall: RGB=({ch_r}, {ch_g}, {ch_b})"
        );
        assert!(
            ch_b < 45 && (ch_b - ch_g).abs() <= 20,
            "Enclosed dark chamber leaked blue sky across roof/thin wall: RGB=({ch_r}, {ch_g}, {ch_b})"
        );
    }

    #[test]
    fn gpu_driven_cluster_frustum_hiz_and_shadow_cull_zero_false_cull_and_zero_shimmer() {
        use engine_core::camera::ProjectionMode;
        use engine_core::palette::builtin_palettes;
        use engine_core::render_settings::{AnimMode, FootprintShape};
        use engine_gpu::context::GpuContext;
        use engine_gpu::splat_pool::GpuSplatPool;
        use engine_splat::types::{GpuInstance, MaterialGpu, SplatGpu};
        use glam::Vec3;

        let Ok(gpu) = GpuContext::new_headless() else {
            eprintln!("Skipping GPU cluster/Hi-Z test: no adapter available");
            return;
        };

        let mut splats = Vec::new();
        let mut inst_ids = Vec::new();
        let mut push_wall = |z: f32, x0: f32, x1: f32, rgb: [u8; 3], inst_id: u32| {
            let cov = [0.015, 0.0, 0.0, 0.015, 0.0, 0.004];
            for iy in 0..16 {
                for ix in 0..16 {
                    let fx = x0 + (x1 - x0) * (ix as f32 / 15.0);
                    let fy = -1.2 + 2.4 * (iy as f32 / 15.0);
                    splats.push(SplatGpu::new(
                        Vec3::new(fx, fy, z),
                        1.0,
                        cov,
                        rgb,
                        0,
                        0,
                        FootprintShape::SoftGaussian,
                        0,
                        Vec3::Z,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                    inst_ids.push(inst_id);
                }
            }
        };

        // Instance 0: Near blue occluder wall at z = 0.0
        push_wall(0.0, -1.6, 1.6, [30, 80, 235], 0);
        // Instance 1: Bright red wall directly behind occluder at z = -2.0 (Hi-Z occluded initially!)
        push_wall(-2.0, -1.2, 1.2, [245, 35, 35], 1);
        // Instance 2: Green wall behind the camera at z = +12.0 (frustum culled!)
        push_wall(12.0, -1.5, 1.5, [35, 225, 65], 2);

        let instances = [
            GpuInstance::identity_live(100),
            GpuInstance::identity_live(101),
            GpuInstance::identity_live(102),
        ];
        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[MaterialGpu::default()]);
        assert_eq!(pool.cluster_count, 3);

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 1;
        settings.bayer_alpha_dither = false;
        settings.animate = false;
        settings.outline_enabled = false;
        settings.relight_strength = 0.0;
        settings.lighting.gi_tier = GiTier::SkyShOnly;
        settings.post.bloom_enabled = false;

        let mut camera = OrbitCamera::new_isometric();
        camera.projection = ProjectionMode::Perspective;
        camera.target = Vec3::new(0.0, 0.0, 0.0);
        camera.distance = 3.2;
        camera.yaw = 0.0;
        camera.pitch = 0.0;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            160,
            90,
            1,
            &palettes[0],
            &settings,
        );

        // Render frames 0..3 with static camera (converges Two-Phase Hi-Z & verifies bit-exact zero-shimmer)
        let mut frames = Vec::new();
        for _ in 0..4 {
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            frames.push(px);
        }
        assert_eq!(
            frames[2], frames[3],
            "Two-Phase Cluster Hi-Z must be 100% bit-exact zero-shimmer across static frames"
        );
        // Center pixel must see the front blue occluder wall (not red behind it, not black hole)
        let c_idx = ((45 * 160) + 80) * 4;
        assert!(
            frames[3][c_idx + 2] > frames[3][c_idx].saturating_add(40),
            "Front blue wall must win Early-Z cleanly: RGB=({},{},{})",
            frames[3][c_idx],
            frames[3][c_idx + 1],
            frames[3][c_idx + 2]
        );

        // Swing camera to look from behind (-Z looking toward +Z) -> reveals red wall on the VERY SAME FRAME (Phase 2 disocclusion, ZERO 1-frame popping!)
        camera.target = Vec3::new(0.0, 0.0, -2.0);
        camera.yaw = std::f32::consts::PI;
        camera.distance = 3.0;
        let (_, _, disocc_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(
            disocc_px[c_idx] > disocc_px[c_idx + 2].saturating_add(40),
            "Newly disoccluded red wall must appear immediately on first rotated frame (zero 1-frame popping!): RGB=({},{},{})",
            disocc_px[c_idx],
            disocc_px[c_idx + 1],
            disocc_px[c_idx + 2]
        );

        // Orthographic projection parity check
        camera.projection = ProjectionMode::Orthographic;
        let (_, _, ortho_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        assert!(
            ortho_px[c_idx] > ortho_px[c_idx + 2].saturating_add(40),
            "Orthographic cluster + Hi-Z path must preserve full visibility: RGB=({},{},{})",
            ortho_px[c_idx],
            ortho_px[c_idx + 1],
            ortho_px[c_idx + 2]
        );
    }

    #[test]
    fn far_field_gi_large_world_coverage_low_freq_convergence_and_zero_shimmer() {
        use engine_core::camera::ProjectionMode;
        use engine_core::lighting::SceneSkyLight;
        use engine_core::palette::builtin_palettes;
        use engine_core::render_settings::{AnimMode, FootprintShape};
        use engine_gpu::context::GpuContext;
        use engine_gpu::splat_pool::GpuSplatPool;
        use engine_splat::types::{MaterialGpu, SplatGpu};
        use glam::Vec3;

        let Ok(gpu) = GpuContext::new_headless() else {
            eprintln!("Skipping Far-Field GI GPU test: no adapter available");
            return;
        };

        // Build a 120 m world with a far white facade at X = -48 m (well outside Near RC ~32-36 m!)
        // covered by a large dark overhang roof & canyon side walls so C3 + Far World RC must occlude sky.
        let mut splats = Vec::new();
        let mut push_rect = |origin: Vec3, u_axis: Vec3, v_axis: Vec3, nu: usize, nv: usize, n: Vec3, rgb: [u8; 3], rad: f32| {
            let cov = [rad * rad, 0.0, 0.0, rad * rad, 0.0, rad * rad];
            for iv in 0..nv {
                for iu in 0..nu {
                    let fu = (iu as f32 + 0.5) / (nu as f32);
                    let fv = (iv as f32 + 0.5) / (nv as f32);
                    let pos = origin + u_axis * fu + v_axis * fv;
                    splats.push(SplatGpu::new(
                        pos,
                        1.0,
                        cov,
                        rgb,
                        0,
                        0,
                        FootprintShape::SoftGaussian,
                        0,
                        n,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                }
            }
        };

        // Distant white facade at X = -48 m facing +X
        push_rect(
            Vec3::new(-48.0, 0.0, -10.0),
            Vec3::new(0.0, 12.0, 0.0),
            Vec3::new(0.0, 0.0, 20.0),
            12,
            16,
            Vec3::X,
            [225, 225, 225],
            0.95,
        );
        // Thick dark canopy roof at Y = 11.5 m covering X in [-54, -26], Z in [-14, 14]
        push_rect(
            Vec3::new(-54.0, 11.5, -14.0),
            Vec3::new(28.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 28.0),
            14,
            14,
            -Vec3::Y,
            [20, 20, 20],
            1.4,
        );
        // Dark canyon side walls at Z = -11 m and Z = +11 m
        push_rect(
            Vec3::new(-54.0, 0.0, -11.0),
            Vec3::new(28.0, 0.0, 0.0),
            Vec3::new(0.0, 12.0, 0.0),
            14,
            8,
            Vec3::Z,
            [25, 25, 25],
            1.3,
        );
        push_rect(
            Vec3::new(-54.0, 0.0, 11.0),
            Vec3::new(28.0, 0.0, 0.0),
            Vec3::new(0.0, 12.0, 0.0),
            14,
            8,
            -Vec3::Z,
            [25, 25, 25],
            1.3,
        );
        // Ground plaza slab so scene spans X in [-60, +60]
        push_rect(
            Vec3::new(-60.0, -0.5, -12.0),
            Vec3::new(120.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 24.0),
            24,
            8,
            Vec3::Y,
            [180, 175, 165],
            1.6,
        );

        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);
        pool.upload_materials(&gpu.device, &gpu.queue, &[MaterialGpu::default()]);

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 1;
        settings.bayer_alpha_dither = false;
        settings.animate = false;
        settings.outline_enabled = false;
        settings.lighting.gi_tier = GiTier::WorldRcVctSsr;
        settings.lighting.sky_intensity = 1.5;
        settings.post.bloom_enabled = false;
        settings.debug_view = DebugView::IndirectGi;

        let mut camera = OrbitCamera::new_isometric();
        camera.projection = ProjectionMode::Perspective;
        camera.target = Vec3::new(0.0, 5.0, 0.0);
        camera.distance = 8.0;
        camera.yaw = std::f32::consts::FRAC_PI_2; // eye at (+8, 5, 0) looking straight down -X toward X = -48 m!
        camera.pitch = 0.0;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            160,
            90,
            1,
            &palettes[0],
            &settings,
        );

        // 1. Verify CachedSceneFarBounds covers 100% of the 120 m world (uncapped C3 + Far RC)
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-60.0, -1.0, -55.0],
            scene_bounds_max: [60.0, 25.0, 55.0],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: true,
                intensity: 1.5,
                zenith_srgb: [0.15, 0.45, 1.0],
                horizon_srgb: [0.25, 0.55, 1.0],
                ground_srgb: [0.05, 0.08, 0.14],
                procedural_atmosphere: false,
            },
            ..Default::default()
        });
        assert!(
            renderer.cached_far_bounds.c3_bounds[3] >= 135.0
                && renderer.cached_far_bounds.far_rc_bounds[3] >= 135.0,
            "CachedSceneFarBounds must cover 100% of 120m world with margin: {:?}",
            renderer.cached_far_bounds
        );

        // 2. Render 12 static frames -> warmup burst + convergence + static freeze (bit-exact zero shimmer)
        let mut blue_frames = Vec::new();
        for _ in 0..13 {
            let (_, _, px) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
            blue_frames.push(px);
        }
        assert_eq!(
            blue_frames[11], blue_frames[12],
            "Far-Field GI static convergence freeze must be 100% bit-exact zero-shimmer"
        );
        assert!(
            renderer.gi_static_frames >= 8,
            "Static freeze counter must engage after 8 static frames: {}",
            renderer.gi_static_frames
        );
        let center_idx = ((45 * 160) + 80) * 4;
        let blue_r = blue_frames[12][center_idx] as i32;
        let blue_g = blue_frames[12][center_idx + 1] as i32;
        let blue_b = blue_frames[12][center_idx + 2] as i32;
        // Under the dark roof canopy at X = -48 m, Far RC + C3 must strongly occlude the 1.5x blue sky
        // (unoccluded 1.5x blue sky on white albedo would blow out B near 240-255!)
        assert!(
            blue_b < 175,
            "Distant roofed wall at X=-48m must be occluded by C3 + Far World RC instead of unoccluded sky blow-out: RGB=({blue_r}, {blue_g}, {blue_b})"
        );

        // 3. Dynamically change sky to bright warm orange -> scheduler must wake up and propagate to X = -48 m!
        renderer.set_scene_lighting(SceneLightingInput {
            scene_bounds_min: [-60.0, -1.0, -55.0],
            scene_bounds_max: [60.0, 25.0, 55.0],
            sun_cast_shadows: false,
            sky: SceneSkyLight {
                enabled: true,
                intensity: 1.8,
                zenith_srgb: [1.0, 0.35, 0.08],
                horizon_srgb: [1.0, 0.45, 0.12],
                ground_srgb: [0.35, 0.15, 0.05],
                procedural_atmosphere: false,
            },
            ..Default::default()
        });
        for _ in 0..12 {
            let _ = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &camera,
                &settings,
                0.0,
                1,
            );
        }
        let (_, _, warm_px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let warm_r = warm_px[center_idx] as i32;
        let warm_b = warm_px[center_idx + 2] as i32;
        assert!(
            warm_r > blue_r + 12 && warm_r > warm_b + 10,
            "Low-frequency Far RC + C3 update must propagate lighting changes to X=-48m: blue=({blue_r},{blue_g},{blue_b}) -> warm=({warm_r},{},{warm_b})",
            warm_px[center_idx + 1]
        );
    }

    #[test]
    fn debug_view_normals_exact_srgb_byte_encoding_no_double_gamma() {
        use engine_core::camera::ProjectionMode;
        use engine_core::palette::builtin_palettes;
        use engine_core::render_settings::{
            ColorManagementSettings, DebugView, DitherMode, ExposureMode, FootprintShape,
            StylizationPipelineMode, TonemapperKind,
        };
        use engine_splat::types::{
            AnimMode, GpuInstance, MaterialGpu, SplatGpu, covariance_from_quat_scale,
        };

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let true_color_pal = builtin_palettes()
            .into_iter()
            .find(|p| p.bypass)
            .expect("True Color palette");

        // Flat horizontal ground plane with exact world normal (0, 1, 0)
        let cov_xz = covariance_from_quat_scale(glam::Quat::IDENTITY, glam::Vec3::new(1.5, 0.05, 1.5));
        let splats = vec![SplatGpu::new(
            glam::Vec3::ZERO,
            1.0,
            cov_xz,
            [200, 200, 200],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            glam::Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        )];
        let inst_ids = vec![0u32];
        let instances = [GpuInstance::identity_live(1).with_material_id(0, false)];
        let mat_neutral = MaterialGpu::from_params(
            [200, 200, 200],
            1.0,
            0.0,
            0.5,
            0.0,
            1.0,
            [0.0; 3],
            0.0,
            1,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::HardDisc,
            0,
            0,
            0,
            false,
            true,
            false,
        );

        let mut pool = GpuSplatPool::new(&gpu.device, 16);
        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &instances);
        pool.upload_materials(&gpu.device, &gpu.queue, &[mat_neutral]);

        let mut settings = RenderSettings::default();
        settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        settings.pixel_scale = 1;
        settings.dither_mode = DitherMode::None;
        settings.dither_strength = 0.0;
        settings.outline_enabled = false;
        // Intentionally enable tonemapper + bloom to verify Normals debug view bypasses both
        settings.post.bloom_enabled = true;
        settings.post.bloom_intensity = 0.8;
        settings.post.exposure_mode = ExposureMode::Manual;
        settings.post.exposure_ev100 = 1.5;
        settings.color = ColorManagementSettings {
            tonemapper: TonemapperKind::PbrNeutral,
            ..Default::default()
        };
        settings.debug_view = DebugView::Normals;

        let mut camera = OrbitCamera::new_isometric();
        camera.projection = ProjectionMode::Orthographic;
        camera.target = glam::Vec3::ZERO;
        camera.distance = 3.0;
        camera.pitch = 1.2;
        camera.yaw = 0.0;

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            32,
            32,
            1,
            &true_color_pal,
            &settings,
        );

        let (_, _, px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &camera,
            &settings,
            0.0,
            1,
        );
        let c = (16 * 32 + 16) * 4;
        let (r, g, b) = (px[c], px[c + 1], px[c + 2]);
        assert!(
            (126..=130).contains(&r) && g >= 253 && (126..=130).contains(&b),
            "DebugView::Normals for (0,1,0) must output exact sRGB (128, 255, 128) without double-gamma washout, got ({r}, {g}, {b})"
        );
    }
}
