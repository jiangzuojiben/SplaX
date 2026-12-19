//! Smolder Volumetric Rendering GPU Data Structures, Unified Sparse Brick Pool,
//! Volumetric Shadow Slot Allocation, and Global Froxel Volumetric Fog Uniforms.

use crate::lighting::GpuLight;
use crate::volume_sim::SceneVolumeForce;
use bytemuck::{Pod, Zeroable};
use engine_render_config::render_settings::{
    DebugView, RenderSettings, VolSplatBlendMode, VolumeSettings,
    VolumeStylizeMode, VolumetricFogSettings,
};
use engine_volume::format::{BRICK_DATA_U32S_4BIT, SparseVolumeFrame};
use glam::{Mat4, Vec3};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAX_GPU_VOLUMES: usize = 32;
pub const MAX_VOL_SHADOW_SLOTS: usize = 14; // 1 tight Sun Ortho (256^2) + up to 13 local lights (128^2)
pub const VOL_SHADOW_ATLAS_W: u32 = 1024;
pub const VOL_SHADOW_ATLAS_H: u32 = 512;
pub const VOL_TILE_SIZE: u32 = 8;
pub const VOLFOG_W: u32 = 80;
pub const VOLFOG_H: u32 = 45;
pub const VOLFOG_D: u32 = 64;

/// Source type discriminant matching WGSL `VolumeInstanceGpu::meta_flags.x`.
pub const VOL_SOURCE_PROCEDURAL: u32 = 0;
pub const VOL_SOURCE_SPARSE_BRICK: u32 = 1;
pub const VOL_SOURCE_DYNAMIC_SIM: u32 = 2;

/// Volume flags in `VolumeInstanceGpu::meta_flags.z` upper 16 bits.
pub const VOL_FLAG_CAST_SHADOW: u32 = 1 << 0;
pub const VOL_FLAG_RECEIVE_SHADOW: u32 = 1 << 1;
pub const VOL_FLAG_HAS_TEMP: u32 = 1 << 2;

static NEXT_VOL_GEN: AtomicU64 = AtomicU64::new(1);
fn next_vol_gen() -> u64 {
    NEXT_VOL_GEN.fetch_add(1, Ordering::Relaxed)
}

/// CPU-collected volume entry submitted per frame to `SplatRenderer::set_scene_volumes`.
#[derive(Clone, Debug)]
pub struct SceneVolumeItem {
    pub entity_id: u64,
    pub model: Mat4,
    pub source_kind: u32,
    /// Procedural shape ID (`0..3`) or `DynamicVolumePool` slot (`0..3`).
    pub shape_or_sim_slot: u32,
    pub fbm_octaves: u32,
    pub fbm_scale: f32,
    pub scroll_vel: [f32; 3],
    pub edge_softness: f32,
    pub albedo: [f32; 3],
    pub density_scale: f32,
    pub absorption_scale: f32,
    pub emissive_color: [f32; 3],
    pub emissive_intensity: f32,
    pub blackbody_temp_k: f32,
    pub blackbody_intensity: f32,
    pub phase_g_forward: f32,
    pub phase_g_back: f32,
    pub phase_lobe_blend: f32,
    pub multi_scatter_strength: f32,
    pub cast_volumetric_shadow: bool,
    pub receive_shadows: bool,
    pub stylize_mode: VolumeStylizeMode,
    /// Optional sparse brick frame for `VOL_SOURCE_SPARSE_BRICK`.
    pub sparse_frame: Option<Arc<SparseVolumeFrame>>,
    pub voxel_size_local: f32,
    /// Optional fluid sim parameters for Phase 5.
    pub sim_buoyancy: f32,
    pub sim_vorticity: f32,
    pub sim_dissipation: f32,
    pub sim_fuel_rate: f32,
    pub sim_emitter_radius: f32,
    /// Optional MPM particle injection parameters for Phase 5.
    pub is_mpm_inject: bool,
    pub mpm_splat_radius: f32,
    pub mpm_inject_density: f32,
    /// Optional iridescent multi-band cloud palette (`[r, g, b, weight]`, up to 4).
    pub band_palette: Vec<[f32; 4]>,
    pub band_flow_speeds: [f32; 4],
    pub band_softness: f32,
}

impl Default for SceneVolumeItem {
    fn default() -> Self {
        Self {
            entity_id: 0,
            model: Mat4::IDENTITY,
            source_kind: VOL_SOURCE_PROCEDURAL,
            shape_or_sim_slot: 0,
            fbm_octaves: 3,
            fbm_scale: 2.8,
            scroll_vel: [0.0; 3],
            edge_softness: 0.25,
            albedo: [0.86, 0.88, 0.92],
            density_scale: 2.2,
            absorption_scale: 1.0,
            emissive_color: [0.0; 3],
            emissive_intensity: 0.0,
            blackbody_temp_k: 0.0,
            blackbody_intensity: 0.0,
            phase_g_forward: 0.55,
            phase_g_back: -0.20,
            phase_lobe_blend: 0.72,
            multi_scatter_strength: 0.45,
            cast_volumetric_shadow: true,
            receive_shadows: true,
            stylize_mode: VolumeStylizeMode::SceneDefault,
            sparse_frame: None,
            voxel_size_local: 1.0 / 24.0,
            sim_buoyancy: 0.0,
            sim_vorticity: 0.0,
            sim_dissipation: 0.0,
            sim_fuel_rate: 0.0,
            sim_emitter_radius: 0.2,
            is_mpm_inject: false,
            mpm_splat_radius: 0.2,
            mpm_inject_density: 1.0,
            band_palette: Vec::new(),
            band_flow_speeds: [0.2, 0.35, 0.5, 0.65],
            band_softness: 0.35,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SceneVolumeInput {
    pub volumes: Vec<SceneVolumeItem>,
    pub forces: Vec<SceneVolumeForce>,
    pub signature: u64,
}

/// 368-byte GPU volume descriptor (23 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VolumeInstanceGpu {
    pub world_to_local: [[f32; 4]; 4],
    pub local_to_world: [[f32; 4]; 4],
    /// `xyz = linear albedo`, `w = density_scale`.
    pub albedo_density: [f32; 4],
    /// `xyz = linear emissive * intensity`, `w = absorption_scale`.
    pub emissive_absorb: [f32; 4],
    /// `x = g_fwd`, `y = g_back`, `z = lobe_blend`, `w = multi_scatter_strength`.
    pub phase_params: [f32; 4],
    /// `x = blackbody_temp_k`, `y = blackbody_intensity`, `z = fbm_scale`, `w = edge_softness`.
    pub blackbody_proc: [f32; 4],
    /// `xyz = scroll_vel`, `w = world_voxel_step`.
    pub scroll_step: [f32; 4],
    /// `x = source_kind`, `y = shape_or_sim_slot`, `z = fbm_octaves | (stylize_mode << 8) | (flags << 16) | (band_count << 24)`, `w = brick_count`.
    pub meta_flags: [u32; 4],
    /// Offsets (in `u32` words) inside unified `vol_sparse_u32`:
    /// `x = bitmask_off`, `y = indirection_off`, `z = gi_occ_off`, `w = brick_meta_off`.
    pub sparse_offsets: [u32; 4],
    /// `x = voxel_dims.x`, `y = voxel_dims.y`, `z = voxel_dims.z`, `w = brick_data_off`.
    pub grid_dims_a: [u32; 4],
    /// `x = brick_dims.x`, `y = brick_dims.y`, `z = brick_dims.z`, `w = bmx | (bmy << 10) | (bmz << 20)`.
    pub grid_dims_b: [u32; 4],
    /// `x = gi_occ_dims.x`, `y = gi_occ_dims.y`, `z = gi_occ_dims.z`, `w = sim_slot_or_pad`.
    pub gi_occ_dims: [u32; 4],
    /// Iridescent multi-band colors (`[lin_r, lin_g, lin_b, weight]`) for up to 4 bands.
    pub band_colors: [[f32; 4]; 4],
    /// `[flow_speed_0, flow_speed_1, flow_speed_2, band_softness]`
    pub band_flow_soft: [f32; 4],
}

/// 32-byte per-tile (8x8 virtual pixel) Smolder Segment Culling output.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct TileSegmentGpu {
    /// 4 x 8-bit volume indices (`0xFF` = empty slot).
    pub vol_indices: u32,
    /// Bits `0..28`: 7 x 4-bit active volume masks; bits `28..31`: `seg_count` (0..=7).
    pub seg_masks: u32,
    /// 8 x f16 segment boundary depths packed as 4 x u32 (`pack2x16float`).
    pub seg_depths: [u32; 4],
    pub _pad: [u32; 2],
}

/// 80-byte uniform controlling `volume_cull_segments` and `volume_raymarch`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VolumePassUniform {
    /// `x = step_scale`, `y = time`, `z = adaptive_half_thresh`, `w = adaptive_quarter_thresh`.
    pub params_a: [f32; 4],
    /// `x = gi_intensity`, `y = fog_max_distance`, `z = fog_anisotropy`, `w = fog_ambient_intensity`.
    pub params_b: [f32; 4],
    /// `x = volume_count`, `y = max_steps`, `z = flags`, `w = debug_view`.
    pub counts: [u32; 4],
    /// `x = virtual_w`, `y = virtual_h`, `z = tiles_x`, `w = tiles_y`.
    pub dims: [u32; 4],
    /// `x = fog_start_distance`, `y = fog_start_fade_distance`, `zw = 0.0`.
    pub start_params: [f32; 4],
}

pub const VOL_PASS_FLAG_BLUE_NOISE: u32 = 1 << 0;
pub const VOL_PASS_FLAG_ADAPTIVE: u32 = 1 << 1;
pub const VOL_PASS_FLAG_VOL_SHADOWS: u32 = 1 << 2;
pub const VOL_PASS_FLAG_FOG_ENABLED: u32 = 1 << 4;
pub const VOL_PASS_FLAG_VOL_SPLAT_SHADOWS: u32 = 1 << 5;

/// 32-byte uniform (written at 256B dynamic-offset stride per slot) for `vol_splat_shadow.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VolSplatShadowUniform {
    /// `x = slot_idx`, `y = splat_count`, `z = anim_enabled`, `w = pad`.
    pub meta: [u32; 4],
    /// `x = global_density_scale`, `y = elapsed_time`, `z = splat_scale_mult`, `w = pad`.
    pub params: [f32; 4],
}

impl VolumePassUniform {
    #[allow(clippy::too_many_arguments)]
    pub fn from_settings(
        vol_cfg: &VolumeSettings,
        fog_cfg: &VolumetricFogSettings,
        debug_view: DebugView,
        volume_count: u32,
        vol_shadow_slot_count: u32,
        virtual_w: u32,
        virtual_h: u32,
        time: f32,
    ) -> Self {
        let mut flags = 0u32;
        if vol_cfg.blue_noise_jitter {
            flags |= VOL_PASS_FLAG_BLUE_NOISE;
        }
        if vol_cfg.adaptive_sampling {
            flags |= VOL_PASS_FLAG_ADAPTIVE;
        }
        if vol_cfg.volumetric_shadows && vol_shadow_slot_count > 0 {
            flags |= VOL_PASS_FLAG_VOL_SHADOWS;
        }
        if fog_cfg.enabled {
            flags |= VOL_PASS_FLAG_FOG_ENABLED;
        }
        Self {
            params_a: [
                vol_cfg.step_scale.clamp(0.25, 3.0),
                time,
                vol_cfg.adaptive_half_threshold.clamp(0.05, 0.95),
                vol_cfg.adaptive_quarter_threshold.clamp(0.02, 0.85),
            ],
            params_b: [
                vol_cfg.gi_intensity.clamp(0.0, 4.0),
                fog_cfg.max_distance.clamp(4.0, 250.0),
                fog_cfg.anisotropy.clamp(-0.85, 0.85),
                fog_cfg.ambient_intensity.clamp(0.0, 4.0),
            ],
            counts: [
                volume_count,
                vol_cfg.max_steps.clamp(16, 160),
                flags,
                debug_view as u32,
            ],
            dims: [
                virtual_w,
                virtual_h,
                virtual_w.div_ceil(VOL_TILE_SIZE).max(1),
                virtual_h.div_ceil(VOL_TILE_SIZE).max(1),
            ],
            start_params: [
                fog_cfg.start_distance.max(0.0),
                fog_cfg.start_fade_distance.max(0.0),
                0.0,
                0.0,
            ],
        }
    }
}

/// 112-byte Volumetric Shadow Slot descriptor for Phase 3 4-Moment MBOIT Atlas.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VolShadowSlotGpu {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// `xy = atlas uv_min`, `zw = atlas uv_size`.
    pub atlas_rect: [f32; 4],
    /// `xyz = light world pos (or sun dir for ortho)`, `w = light range (or ortho depth)`.
    pub light_pos_range: [f32; 4],
    /// `x = light_index (0xFFFF = sun_c0, 0xFFFE = sun_c1)`, `y = proj_kind (0=ortho, 1=spot, 2=omni_oct)`,
    /// `z = active (0/1)`, `w = slot_res_px`.
    pub meta: [u32; 4],
}

/// 48-byte uniform controlling Track B Native Volumetric Gaussian shading, Vol3DGS / Stochastic
/// rasterization, and Dual-Track composite (`VolSplatUniform` in `vol_splat_math.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VolSplatUniform {
    /// `x = density_scale`, `y = resolved_blend_mode (1..3)`, `z = frame_seed`, `w = 0.0`.
    pub params: [f32; 4],
    /// `x = cpu_opaque_count`, `y = cpu_vol_count`, `z = use_cpu_counts (0/1)`, `w = debug_view`.
    pub counts: [u32; 4],
    /// `x = virtual_w`, `y = virtual_h`, `z = stoch_scale (1 or 2)`, `w = flags (bit0=smolder_active)`.
    pub dims: [u32; 4],
}

impl VolSplatUniform {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        vol_cfg: &VolumeSettings,
        resolved_blend: VolSplatBlendMode,
        debug_view: DebugView,
        cpu_counts: Option<(u32, u32)>,
        virtual_w: u32,
        virtual_h: u32,
        smolder_active: bool,
        frame_idx: u64,
    ) -> Self {
        let (cpu_op, cpu_vol, use_cpu) = match cpu_counts {
            Some((o, v)) => (o, v, 1u32),
            None => (0, 0, 0),
        };
        let stoch_scale = if resolved_blend == VolSplatBlendMode::Stochastic4Spp {
            2u32
        } else {
            1u32
        };
        let flags = if smolder_active { 1u32 } else { 0u32 };
        Self {
            params: [
                vol_cfg.vol_splat_density_scale.clamp(0.05, 16.0),
                resolved_blend as u32 as f32,
                (frame_idx & 0xFFFF) as f32,
                0.0,
            ],
            counts: [cpu_op, cpu_vol, use_cpu, debug_view as u32],
            dims: [virtual_w, virtual_h, stoch_scale, flags],
        }
    }
}

/// 80-byte Global Froxel Volumetric Fog Uniform (Phase 4).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VolFogUniform {
    /// `xyz = linear scattering_color`, `w = base_density`.
    pub scatter_density: [f32; 4],
    /// `x = height_falloff`, `y = base_height`, `z = anisotropy`, `w = max_distance`.
    pub height_aniso: [f32; 4],
    /// `x = noise_strength`, `y = ambient_intensity`, `z = time`, `w = near_plane`.
    pub noise_time: [f32; 4],
    /// `x = froxel_w`, `y = froxel_h`, `z = froxel_d`, `w = flags (bit0=enabled, bit1=is_ortho, bit2=vol_shadows, bit3=csm)`.
    pub dims_flags: [u32; 4],
    /// `x = start_distance`, `y = start_fade_distance`, `z = tan_half_fov_x`, `w = tan_half_fov_y`.
    pub start_params: [f32; 4],
}

impl VolFogUniform {
    pub fn from_settings(
        fog: &VolumetricFogSettings,
        near_plane: f32,
        is_ortho: bool,
        vol_shadows_active: bool,
        csm_shadows_active: bool,
        time: f32,
        tan_half_fov: [f32; 2],
    ) -> Self {
        let srgb_to_lin = |c: f32| {
            let x = c.clamp(0.0, 1.0);
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        };
        let mut flags = 0u32;
        if fog.enabled {
            flags |= 1 << 0;
        }
        if is_ortho {
            flags |= 1 << 1;
        }
        if vol_shadows_active {
            flags |= 1 << 2;
        }
        if csm_shadows_active {
            flags |= 1 << 3;
        }
        Self {
            scatter_density: [
                srgb_to_lin(fog.scattering_color[0]),
                srgb_to_lin(fog.scattering_color[1]),
                srgb_to_lin(fog.scattering_color[2]),
                fog.density.clamp(0.0, 1.0),
            ],
            height_aniso: [
                fog.height_falloff.clamp(0.0, 5.0),
                fog.base_height,
                fog.anisotropy.clamp(-0.85, 0.85),
                fog.max_distance.clamp(4.0, 250.0),
            ],
            noise_time: [
                fog.noise_strength.clamp(0.0, 1.0),
                fog.ambient_intensity.clamp(0.0, 4.0),
                time,
                near_plane.max(0.05),
            ],
            dims_flags: [VOLFOG_W, VOLFOG_H, VOLFOG_D, flags],
            start_params: [
                fog.start_distance.max(0.0),
                fog.start_fade_distance.max(0.0),
                if is_ortho { 0.0 } else { tan_half_fov[0].max(0.0) },
                if is_ortho { 0.0 } else { tan_half_fov[1].max(0.0) },
            ],
        }
    }
}

/// Persistent GPU buffers holding active volume instances, packed sparse brick tables, and volumetric shadow slots.
pub struct GpuVolumePool {
    pub volumes_buf: wgpu::Buffer,
    pub volumes_capacity: usize,
    pub volume_count: u32,

    pub sparse_u32_buf: wgpu::Buffer,
    pub sparse_u32_capacity: usize,

    pub vol_shadow_slots_buf: wgpu::Buffer,
    pub vol_shadow_slot_count: u32,

    pub generation: u64,
    last_signature: u64,
}

impl GpuVolumePool {
    pub fn new(device: &wgpu::Device) -> Self {
        let volumes_capacity = MAX_GPU_VOLUMES;
        let volumes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smolder_volumes_buf"),
            size: (volumes_capacity * std::mem::size_of::<VolumeInstanceGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sparse_u32_capacity = 4096usize;
        let sparse_u32_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smolder_sparse_u32_buf"),
            size: (sparse_u32_capacity * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_shadow_slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smolder_vol_shadow_slots_buf"),
            size: (MAX_VOL_SHADOW_SLOTS * std::mem::size_of::<VolShadowSlotGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            volumes_buf,
            volumes_capacity,
            volume_count: 0,
            sparse_u32_buf,
            sparse_u32_capacity,
            vol_shadow_slots_buf,
            vol_shadow_slot_count: 0,
            generation: next_vol_gen(),
            last_signature: u64::MAX,
        }
    }

    /// Pack all active `SceneVolumeItem`s + sparse `.cvol` frames into GPU buffers.
    /// Returns `true` if data changed (useful for dirty-caching volumetric shadows).
    pub fn sync_volumes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &SceneVolumeInput,
    ) -> bool {
        if input.signature == self.last_signature && input.volumes.len() == self.volume_count as usize
        {
            return false;
        }
        self.last_signature = input.signature;

        let count = input.volumes.len().min(MAX_GPU_VOLUMES);
        self.volume_count = count as u32;
        if count == 0 {
            return true;
        }

        let mut gpu_vols = Vec::with_capacity(count);
        let mut sparse_u32 = Vec::<u32>::with_capacity(1024);
        // Reserve word 0 as safe zero sentinel
        sparse_u32.push(0u32);

        for item in input.volumes.iter().take(count) {
            let det = item.model.determinant();
            let inv = if det.abs() > 1e-8 {
                item.model.inverse()
            } else {
                Mat4::IDENTITY
            };
            let sx = Vec3::new(
                item.model.x_axis.x,
                item.model.x_axis.y,
                item.model.x_axis.z,
            )
            .length()
            .max(0.05);
            let sy = Vec3::new(
                item.model.y_axis.x,
                item.model.y_axis.y,
                item.model.y_axis.z,
            )
            .length()
            .max(0.05);
            let sz = Vec3::new(
                item.model.z_axis.x,
                item.model.z_axis.y,
                item.model.z_axis.z,
            )
            .length()
            .max(0.05);
            let min_scale = sx.min(sy).min(sz);
            let world_step = (min_scale * item.voxel_size_local.clamp(0.01, 0.25)).max(0.02);

            let mut flags = 0u32;
            if item.cast_volumetric_shadow {
                flags |= VOL_FLAG_CAST_SHADOW;
            }
            if item.receive_shadows {
                flags |= VOL_FLAG_RECEIVE_SHADOW;
            }

            let mut bitmask_off = 0u32;
            let mut indirection_off = 0u32;
            let mut gi_occ_off = 0u32;
            let mut brick_meta_off = 0u32;
            let mut brick_data_off = 0u32;
            let mut brick_count = 0u32;
            let mut vdims = [1u32, 1, 1];
            let mut bdims = [1u32, 1, 1];
            let mut bmdims = [1u32, 1, 1];
            let mut gdims = [1u32, 1, 1];

            if item.source_kind == VOL_SOURCE_SPARSE_BRICK {
                if let Some(ref sp) = item.sparse_frame {
                    if sp.has_temperature {
                        flags |= VOL_FLAG_HAS_TEMP;
                    }
                    brick_count = sp.brick_count;
                    vdims = sp.voxel_dims;
                    bdims = sp.brick_dims;
                    bmdims = sp.bitmask_dims;
                    gdims = sp.gi_occ_dims;

                    bitmask_off = sparse_u32.len() as u32;
                    sparse_u32.extend_from_slice(&sp.bitmask_grid);

                    indirection_off = sparse_u32.len() as u32;
                    sparse_u32.extend_from_slice(&sp.indirection_grid);

                    gi_occ_off = sparse_u32.len() as u32;
                    sparse_u32.extend_from_slice(&sp.gi_occlusion_u32_words());

                    brick_meta_off = sparse_u32.len() as u32;
                    for m in &sp.brick_meta {
                        sparse_u32.push(m.density_min_max);
                        sparse_u32.push(m.temp_min_max);
                    }

                    brick_data_off = sparse_u32.len() as u32;
                    sparse_u32.extend_from_slice(&sp.brick_data);
                    debug_assert!(
                        sp.brick_data.len()
                            >= (sp.brick_count as usize) * BRICK_DATA_U32S_4BIT
                    );
                }
            } else if item.source_kind == VOL_SOURCE_DYNAMIC_SIM {
                // Dynamic sim always has temperature/fuel channel in Rg16Float 3D texture
                flags |= VOL_FLAG_HAS_TEMP;
                vdims = [32, 32, 32];
                bdims = [8, 8, 8];
                bmdims = [2, 2, 4];
                gdims = [1, 1, 1];
            }

            let band_count = item.band_palette.len().min(4) as u32;
            let mut band_colors = [[0.0f32; 4]; 4];
            for (bi, stop) in item.band_palette.iter().take(4).enumerate() {
                band_colors[bi] = [
                    stop[0].clamp(0.0, 2.0),
                    stop[1].clamp(0.0, 2.0),
                    stop[2].clamp(0.0, 2.0),
                    stop[3].clamp(0.0, 4.0),
                ];
            }

            let packed_meta_z = (item.fbm_octaves & 0xFF)
                | (((item.stylize_mode as u32) & 0xFF) << 8)
                | ((flags & 0xFF) << 16)
                | ((band_count & 0x7) << 24);
            let packed_bm_dims =
                (bmdims[0] & 0x3FF) | ((bmdims[1] & 0x3FF) << 10) | ((bmdims[2] & 0x3FF) << 20);

            gpu_vols.push(VolumeInstanceGpu {
                world_to_local: inv.to_cols_array_2d(),
                local_to_world: item.model.to_cols_array_2d(),
                albedo_density: [
                    item.albedo[0].clamp(0.0, 1.0),
                    item.albedo[1].clamp(0.0, 1.0),
                    item.albedo[2].clamp(0.0, 1.0),
                    item.density_scale.max(0.0),
                ],
                emissive_absorb: [
                    item.emissive_color[0].max(0.0) * item.emissive_intensity.max(0.0),
                    item.emissive_color[1].max(0.0) * item.emissive_intensity.max(0.0),
                    item.emissive_color[2].max(0.0) * item.emissive_intensity.max(0.0),
                    item.absorption_scale.clamp(0.05, 8.0),
                ],
                phase_params: [
                    item.phase_g_forward.clamp(-0.9, 0.9),
                    item.phase_g_back.clamp(-0.9, 0.9),
                    item.phase_lobe_blend.clamp(0.0, 1.0),
                    item.multi_scatter_strength.clamp(0.0, 1.0),
                ],
                blackbody_proc: [
                    item.blackbody_temp_k.max(0.0),
                    item.blackbody_intensity.max(0.0),
                    item.fbm_scale.max(0.0),
                    item.edge_softness.clamp(0.02, 0.5),
                ],
                scroll_step: [
                    item.scroll_vel[0],
                    item.scroll_vel[1],
                    item.scroll_vel[2],
                    world_step,
                ],
                meta_flags: [
                    item.source_kind,
                    item.shape_or_sim_slot,
                    packed_meta_z,
                    brick_count,
                ],
                sparse_offsets: [bitmask_off, indirection_off, gi_occ_off, brick_meta_off],
                grid_dims_a: [vdims[0], vdims[1], vdims[2], brick_data_off],
                grid_dims_b: [bdims[0], bdims[1], bdims[2], packed_bm_dims],
                gi_occ_dims: [gdims[0], gdims[1], gdims[2], item.shape_or_sim_slot],
                band_colors,
                band_flow_soft: [
                    item.band_flow_speeds[0],
                    item.band_flow_speeds[1],
                    item.band_flow_speeds[2],
                    item.band_softness.clamp(0.05, 1.0),
                ],
            });
        }

        if sparse_u32.len() > self.sparse_u32_capacity {
            let new_cap = sparse_u32.len().next_power_of_two().max(4096);
            self.sparse_u32_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smolder_sparse_u32_buf"),
                size: (new_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.sparse_u32_capacity = new_cap;
            self.generation = next_vol_gen();
        }

        queue.write_buffer(&self.volumes_buf, 0, bytemuck::cast_slice(&gpu_vols));
        queue.write_buffer(&self.sparse_u32_buf, 0, bytemuck::cast_slice(&sparse_u32));
        true
    }

    pub fn upload_shadow_slots(&mut self, queue: &wgpu::Queue, slots: &[VolShadowSlotGpu]) {
        let mut padded = [VolShadowSlotGpu::zeroed(); MAX_VOL_SHADOW_SLOTS];
        let n = slots.len().min(MAX_VOL_SHADOW_SLOTS);
        padded[..n].copy_from_slice(&slots[..n]);
        self.vol_shadow_slot_count = n as u32;
        queue.write_buffer(&self.vol_shadow_slots_buf, 0, bytemuck::cast_slice(&padded));
    }

    pub fn last_signature(&self) -> u64 {
        self.last_signature
    }
}

/// Phase 3 Smolder Light-vs-Volume Culling & Volumetric Shadow Slot Allocation.
/// Allocates:
/// - Slot 0 (`256x256`): Tight Directional Sun orthographic volume shadow covering all shadow-casting volumes
///   plus generous receiver depth beneath them.
/// - Slots 1..13 (`128x128`): Spot perspective & Single-Pass Omni Point Octahedral shadows for local lights
///   whose bounding spheres intersect at least one shadow-casting volume.
/// Returns `(slots, max_slot_res, signature)`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_vol_shadow_slots(
    volumes: &[SceneVolumeItem],
    vol_splat_bounds: Option<([f32; 3], [f32; 3])>,
    vol_splats_animated: bool,
    gpu_lights: &[GpuLight],
    local_light_count: u32,
    settings: &RenderSettings,
    volume_sig: u64,
    elapsed_time: f32,
) -> (Vec<VolShadowSlotGpu>, u32, u64) {
    if !settings.volume.enabled
        || !settings.volume.volumetric_shadows
        || (volumes.is_empty() && vol_splat_bounds.is_none())
    {
        return (Vec::new(), 0, 0);
    }

    // Collect world bounding spheres & union AABB of all shadow-casting Smolder volumes + Track B VolSplats
    let mut casters: Vec<(Vec3, f32)> = Vec::new();
    let mut union_min = Vec3::splat(f32::INFINITY);
    let mut union_max = Vec3::splat(f32::NEG_INFINITY);
    let mut is_animated = vol_splats_animated;

    if let Some((vb_min, vb_max)) = vol_splat_bounds {
        let bmin = Vec3::from(vb_min);
        let bmax = Vec3::from(vb_max);
        let center = (bmin + bmax) * 0.5;
        let radius = ((bmax - bmin) * 0.5).length().max(0.25);
        casters.push((center, radius));
        union_min = union_min.min(bmin);
        union_max = union_max.max(bmax);
    }

    for v in volumes.iter().take(MAX_GPU_VOLUMES) {
        if !v.cast_volumetric_shadow || v.density_scale <= 1e-4 {
            continue;
        }
        if v.source_kind == VOL_SOURCE_DYNAMIC_SIM
            || (v.source_kind == VOL_SOURCE_PROCEDURAL
                && (v.scroll_vel[0].abs() + v.scroll_vel[1].abs() + v.scroll_vel[2].abs()) > 1e-4)
        {
            is_animated = true;
        }
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for sx in [-0.5_f32, 0.5] {
            for sy in [-0.5_f32, 0.5] {
                for sz in [-0.5_f32, 0.5] {
                    let wp = v.model.transform_point3(Vec3::new(sx, sy, sz));
                    bmin = bmin.min(wp);
                    bmax = bmax.max(wp);
                }
            }
        }
        let center = (bmin + bmax) * 0.5;
        let radius = ((bmax - bmin) * 0.5).length().max(0.1);
        casters.push((center, radius));
        union_min = union_min.min(bmin);
        union_max = union_max.max(bmax);
    }

    if casters.is_empty() {
        return (Vec::new(), 0, 0);
    }

    let mut slots = Vec::with_capacity(MAX_VOL_SHADOW_SLOTS);
    let mut max_res = 0u32;
    let atlas_w = VOL_SHADOW_ATLAS_W as f32;
    let atlas_h = VOL_SHADOW_ATLAS_H as f32;

    // 1. Directional Sun tight Orthographic Volume Shadow Slot (256x256 at (0, 0))
    let sun_strength = settings.sun_intensity.max(0.0);
    if sun_strength > 1e-4 {
        let sun_dir = settings.sun_direction().normalize_or_zero();
        let sun_dir = if sun_dir.length_squared() > 1e-4 {
            sun_dir
        } else {
            Vec3::new(0.4, 0.8, 0.4).normalize()
        };
        let union_center = (union_min + union_max) * 0.5;
        let union_radius = ((union_max - union_min) * 0.5).length().max(1.0);
        let half_xy = (union_radius * 1.28).max(2.0);
        // Extend depth generously backward & forward along sun_dir so both clouds AND distant ground receivers fit in [0, 1]
        let depth_near_off = (union_radius * 1.4 + 4.0).max(6.0);
        let depth_far = (depth_near_off + union_radius * 1.4 + 18.0).max(28.0);
        let eye = union_center + sun_dir * depth_near_off;
        let up = if sun_dir.y.abs() > 0.96 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let view = Mat4::look_at_rh(eye, union_center, up);
        let proj = Mat4::orthographic_rh(-half_xy, half_xy, -half_xy, half_xy, 0.1, depth_far);
        let vp = proj * view;
        let inv_vp = vp.inverse();

        let res = 256u32;
        max_res = max_res.max(res);
        slots.push(VolShadowSlotGpu {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            atlas_rect: [0.0, 0.0, res as f32 / atlas_w, res as f32 / atlas_h],
            light_pos_range: [sun_dir.x, sun_dir.y, sun_dir.z, depth_far],
            meta: [0xFFFF, 0, 1, res],
        });
    }

    // 2. Local Lights (Light-vs-Volume sphere intersection culling -> Spot Perspective or Single-Pass Omni Octahedral!)
    let mut local_slot_k = 0u32;
    let n_local = (local_light_count as usize).min(gpu_lights.len());
    for (li, l) in gpu_lights.iter().take(n_local).enumerate() {
        if slots.len() >= MAX_VOL_SHADOW_SLOTS {
            break;
        }
        let inv_r = l.pos_inv_radius[3];
        if inv_r <= 1e-4 {
            continue;
        }
        let range = (1.0 / inv_r).clamp(0.25, 120.0);
        let lpos = Vec3::new(l.pos_inv_radius[0], l.pos_inv_radius[1], l.pos_inv_radius[2]);
        let packed = l.dir_type_flags[3].to_bits();
        let kind = packed & 0xFu32;
        if kind > 1 {
            // Skip Rect area lights for volumetric shadow maps
            continue;
        }
        // Light-vs-Volume Culling (Smolder Slide 39): skip lights that touch NO shadow-casting volume!
        let touches_any = casters
            .iter()
            .any(|(c, r)| c.distance_squared(lpos) <= (range + *r) * (range + *r));
        if !touches_any {
            continue;
        }

        let res = 128u32;
        let (px, py) = if local_slot_k < 12 {
            let col = local_slot_k % 6;
            let row = local_slot_k / 6;
            (256 + col * 128, row * 128)
        } else {
            ((local_slot_k - 12) * 128, 256)
        };
        local_slot_k += 1;
        max_res = max_res.max(res);
        let atlas_rect = [
            px as f32 / atlas_w,
            py as f32 / atlas_h,
            res as f32 / atlas_w,
            res as f32 / atlas_h,
        ];

        if kind == 1 {
            // Spot light perspective volumetric shadow
            let dir = Vec3::new(
                l.dir_type_flags[0],
                l.dir_type_flags[1],
                l.dir_type_flags[2],
            )
            .normalize_or_zero();
            let dir = if dir.length_squared() > 1e-4 {
                dir
            } else {
                Vec3::NEG_Y
            };
            let cos_outer = l.spot_params[0].clamp(-0.99, 0.99);
            let fov_y = (2.0 * cos_outer.acos()).clamp(0.25, 2.75);
            let up = if dir.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
            let view = Mat4::look_at_rh(lpos, lpos + dir, up);
            let proj = Mat4::perspective_rh(fov_y, 1.0, 0.1, range);
            let vp = proj * view;
            slots.push(VolShadowSlotGpu {
                view_proj: vp.to_cols_array_2d(),
                inv_view_proj: vp.inverse().to_cols_array_2d(),
                atlas_rect,
                light_pos_range: [lpos.x, lpos.y, lpos.z, range],
                meta: [li as u32, 1, 1, res],
            });
        } else {
            // Omni Point light -> Single-Pass Octahedral Shadow Map (Smolder Slide 45)
            slots.push(VolShadowSlotGpu {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                atlas_rect,
                light_pos_range: [lpos.x, lpos.y, lpos.z, range],
                meta: [li as u32, 2, 1, res],
            });
        }
    }

    let mut hasher = DefaultHasher::new();
    volume_sig.hash(&mut hasher);
    slots.len().hash(&mut hasher);
    for sl in &slots {
        sl.meta.hash(&mut hasher);
        for row in sl.view_proj {
            for f in row {
                ((f * 100.0) as i32).hash(&mut hasher);
            }
        }
        for f in sl.light_pos_range {
            ((f * 100.0) as i32).hash(&mut hasher);
        }
    }
    if is_animated {
        ((elapsed_time * 60.0) as u64).hash(&mut hasher);
    }
    let sig = hasher.finish();

    (slots, max_res, sig)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_volume_structs_match_wgsl_16byte_alignment() {
        assert_eq!(std::mem::size_of::<VolumeInstanceGpu>(), 368);
        assert_eq!(std::mem::size_of::<TileSegmentGpu>(), 32);
        assert_eq!(std::mem::size_of::<VolumePassUniform>(), 80);
        assert_eq!(std::mem::size_of::<VolShadowSlotGpu>(), 176);
        assert_eq!(std::mem::size_of::<VolFogUniform>(), 80);
        assert_eq!(std::mem::size_of::<VolSplatUniform>(), 48);
        assert_eq!(std::mem::size_of::<VolSplatShadowUniform>(), 32);
    }
}
