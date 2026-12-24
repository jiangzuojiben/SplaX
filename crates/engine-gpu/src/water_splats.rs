//! Unified GPU Water Surface Splat Emitter (`GpuWaterSplats`).
//!
//! Replaces traditional water mesh rasterization & `WaveParticles` completely.
//! Writes Track A (`SHADING_CLEAR_COAT`) world-space 3D Gaussian Splats zero-copy into
//! `GpuSplatPool::live_splats_buf` for:
//! - `WaterSplatMode::Ocean`: camera-snapped concentric clipmap rings reading 3-Cascade `GpuOceanFft`
//! - `WaterSplatMode::Lake`: bounded XZ/circular surface grid with Beer-Lambert & shoreline foam
//! - `WaterSplatMode::River`: 3D sloping spline ribbon sampled from GPU river LUT
//!
//! Uses strictly 2/8 Storage Buffers & 4/16 Sampled Textures (100% WebGPU Core compliant).

use crate::ocean_fft::GpuOceanFft;
use crate::splat_pool::GpuSplatPool;
use crate::terrain_field::GpuTerrainField;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const MAX_WATER_SPLAT_DISPATCHES: usize = 16;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum WaterSplatMode {
    Ocean = 0,
    Lake = 1,
    River = 2,
}

/// Pair of `vec4<f32>` entries per spline sample in `river_lut`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RiverLutSampleGpu {
    /// `[world_x, world_y, world_z, half_width]`
    pub pos_half_width: [f32; 4],
    /// `[tan_x, tan_y, tan_z, flow_speed]`
    pub tangent_speed: [f32; 4],
}

/// 256-byte aligned uniform block for a single water body dispatch.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct WaterSplatsUniform {
    cam_time: [f32; 4],
    body_origin_y: [f32; 4],
    extents_step: [f32; 4],
    terrain_min_size: [f32; 4],
    fft_lengths_scale: [f32; 4],
    shallow_rgb_clarity: [f32; 4],
    deep_rgb_scale: [f32; 4],
    foam_rgb_strength: [f32; 4],
    absorption_ripple: [f32; 4],
    layout_a: [u32; 4],
    layout_b: [u32; 4],
    kind_mat: [u32; 4],
    _pad: [[u32; 4]; 4],
}

impl Default for WaterSplatsUniform {
    fn default() -> Self {
        Self {
            cam_time: [0.0; 4],
            body_origin_y: [0.0, 0.0, 0.0, 4.0],
            extents_step: [24.0, 24.0, 0.45, 1.5],
            terrain_min_size: [-1.0, -1.0, 2.0, 2.0],
            fft_lengths_scale: [250.0, 45.0, 7.0, 1.0],
            shallow_rgb_clarity: [34.0, 178.0, 186.0, 1.0],
            deep_rgb_scale: [8.0, 42.0, 86.0, 1.0],
            foam_rgb_strength: [242.0, 248.0, 255.0, 1.0],
            absorption_ripple: [0.38, 0.14, 0.08, 0.65],
            layout_a: [0, 0, 0, 48],
            layout_b: [6, 0, 0, 0],
            kind_mat: [0, 0, 0, 0],
            _pad: [[0; 4]; 4],
        }
    }
}

/// CPU dispatch descriptor for a single surface water body writing into `GpuSplatPool`.
#[derive(Clone, Debug)]
pub struct WaterSplatBodyDispatch {
    pub mode: WaterSplatMode,
    pub slice_offset: u32,
    pub slice_capacity: u32,
    pub center_xz: [f32; 2],
    pub water_y: f32,
    pub default_depth: f32,
    /// `[width_or_river_length, depth]`
    pub size_xz: [f32; 2],
    /// Ocean inner ring step (m), or `1.0` for Lake/River.
    pub inner_step: f32,
    pub flow_speed: f32,
    /// Ocean: `ring_grid`; Lake: `grid_x`; River: `segs_along`.
    pub grid_primary: u32,
    /// Ocean: `rings`; Lake: `grid_z`; River: `segs_across`.
    pub grid_secondary: u32,
    pub circular: bool,
    pub cull_under_terrain: bool,
    pub enable_foam: bool,
    pub shallow_rgb_255: [f32; 3],
    pub deep_rgb_255: [f32; 3],
    pub foam_rgb_255: [f32; 3],
    pub absorption_rgb: [f32; 3],
    pub clarity: f32,
    pub foam_strength: f32,
    pub wave_scale: f32,
    pub ripple_strength: f32,
    pub splat_scale: f32,
    pub fft_cascade_lengths: [f32; 3],
    pub kind_id: u16,
    pub footprint: u8,
    pub mat_slot: u16,
    pub river_lut: Vec<RiverLutSampleGpu>,
}

/// Shared per-frame inputs across all water bodies dispatched in one encoder.
#[derive(Clone, Debug)]
pub struct WaterSplatsFrameContext {
    pub camera_pos: [f32; 3],
    pub elapsed_time: f32,
    pub use_fft: bool,
}

pub struct GpuWaterSplats {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    uniform_stride: usize,
    staging_bytes: Vec<u8>,
    river_lut_buf: wgpu::Buffer,
    river_lut_cap: usize,
    repeat_sampler: wgpu::Sampler,
    clamp_sampler: wgpu::Sampler,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,
    bound_fft_gen: u64,
    bound_field_gen: u64,
    bound_lut_gen: u64,
    lut_gen: u64,
    dispatch_count: u64,
}

impl GpuWaterSplats {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water_splats_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/water_splats.wgsl").into()),
        });

        let uniform_stride = device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(std::mem::size_of::<WaterSplatsUniform>() as u32) as usize;

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water_splats_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<WaterSplatsUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water_splats_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("water_splats_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_water_splats"),
            compilation_options: Default::default(),
            cache: None,
        });

        let staging_bytes = vec![0u8; MAX_WATER_SPLAT_DISPATCHES * uniform_stride];
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water_splats_uniform_ring"),
            contents: &staging_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let initial_lut_cap = 256usize;
        let river_lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water_splats_river_lut"),
            contents: bytemuck::cast_slice(&vec![RiverLutSampleGpu::default(); initial_lut_cap]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water_splats_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water_splats_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            uniform_stride,
            staging_bytes,
            river_lut_buf,
            river_lut_cap: initial_lut_cap,
            repeat_sampler,
            clamp_sampler,
            bg: None,
            bound_pool_gen: 0,
            bound_fft_gen: 0,
            bound_field_gen: 0,
            bound_lut_gen: 0,
            lut_gen: 1,
            dispatch_count: 0,
        }
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn dispatch_all(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
        fft: &GpuOceanFft,
        field: &GpuTerrainField,
        frame: &WaterSplatsFrameContext,
        bodies: &[WaterSplatBodyDispatch],
    ) {
        if bodies.is_empty() {
            return;
        }
        let live_buf = &pool.live_splats_buf;

        let count = bodies.len().min(MAX_WATER_SPLAT_DISPATCHES);
        let tu = field.uniform_data();
        let has_terrain = field.is_valid();
        let fft_cas = fft.cascades().clamp(1, 3);
        let field_mips = field.mip_count().clamp(1, 16);

        // Concatenate all river spline LUT entries into a single upload buffer
        let mut all_lut: Vec<RiverLutSampleGpu> = Vec::new();
        let mut lut_offsets: Vec<(u32, u32)> = Vec::with_capacity(count);
        for b in &bodies[..count] {
            if b.mode == WaterSplatMode::River && !b.river_lut.is_empty() {
                let off_vec4 = (all_lut.len() * 2) as u32;
                let len_samples = b.river_lut.len() as u32;
                all_lut.extend_from_slice(&b.river_lut);
                lut_offsets.push((off_vec4, len_samples));
            } else {
                lut_offsets.push((0, 0));
            }
        }
        if !all_lut.is_empty() {
            if all_lut.len() > self.river_lut_cap {
                self.river_lut_cap = all_lut.len().next_power_of_two().max(256);
                self.river_lut_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("water_splats_river_lut"),
                    size: (self.river_lut_cap * std::mem::size_of::<RiverLutSampleGpu>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.lut_gen = self.lut_gen.wrapping_add(1);
            }
            queue.write_buffer(&self.river_lut_buf, 0, bytemuck::cast_slice(&all_lut));
        }

        // Pack all uniforms into aligned dynamic slots
        let u_size = std::mem::size_of::<WaterSplatsUniform>();
        for (i, b) in bodies[..count].iter().enumerate() {
            if b.slice_capacity == 0 {
                continue;
            }
            let mut flags = 0u32;
            if has_terrain {
                flags |= 1 << 0;
            }
            if frame.use_fft && b.wave_scale > 1e-4 {
                flags |= 1 << 1;
            }
            if b.circular {
                flags |= 1 << 2;
            }
            if b.cull_under_terrain {
                flags |= 1 << 3;
            }
            if b.enable_foam {
                flags |= 1 << 4;
            }
            flags |= (fft_cas & 0xFF) << 8;
            flags |= (field_mips & 0xFF) << 16;
            flags |= ((b.footprint as u32) & 0x7) << 24;

            let (lut_off, lut_len) = lut_offsets[i];
            let uni = WaterSplatsUniform {
                cam_time: [
                    frame.camera_pos[0],
                    frame.camera_pos[1],
                    frame.camera_pos[2],
                    frame.elapsed_time,
                ],
                body_origin_y: [
                    b.center_xz[0],
                    b.water_y,
                    b.center_xz[1],
                    b.default_depth.max(0.1),
                ],
                extents_step: [
                    b.size_xz[0].max(0.5),
                    b.size_xz[1].max(0.5),
                    b.inner_step.max(0.08),
                    b.flow_speed,
                ],
                terrain_min_size: tu.world_min_size,
                fft_lengths_scale: [
                    b.fft_cascade_lengths[0].max(4.0),
                    b.fft_cascade_lengths[1].max(2.0),
                    b.fft_cascade_lengths[2].max(1.0),
                    b.wave_scale.max(0.0),
                ],
                shallow_rgb_clarity: [
                    b.shallow_rgb_255[0],
                    b.shallow_rgb_255[1],
                    b.shallow_rgb_255[2],
                    b.clarity.max(0.05),
                ],
                deep_rgb_scale: [
                    b.deep_rgb_255[0],
                    b.deep_rgb_255[1],
                    b.deep_rgb_255[2],
                    b.splat_scale.clamp(0.25, 4.0),
                ],
                foam_rgb_strength: [
                    b.foam_rgb_255[0],
                    b.foam_rgb_255[1],
                    b.foam_rgb_255[2],
                    b.foam_strength.clamp(0.0, 2.5),
                ],
                absorption_ripple: [
                    b.absorption_rgb[0].max(0.0),
                    b.absorption_rgb[1].max(0.0),
                    b.absorption_rgb[2].max(0.0),
                    b.ripple_strength.clamp(0.0, 2.5),
                ],
                layout_a: [
                    b.slice_offset,
                    b.slice_capacity,
                    b.mode as u32,
                    b.grid_primary.max(4),
                ],
                layout_b: [b.grid_secondary.max(1), lut_off, lut_len, flags],
                kind_mat: [b.kind_id as u32, b.mat_slot as u32, 0, 0],
                _pad: [[0; 4]; 4],
            };
            let dst = i * self.uniform_stride;
            self.staging_bytes[dst..dst + u_size].copy_from_slice(bytemuck::bytes_of(&uni));
        }
        queue.write_buffer(
            &self.uniform_buf,
            0,
            &self.staging_bytes[..count * self.uniform_stride],
        );

        let need_rebind = self.bg.is_none()
            || self.bound_pool_gen != pool.generation
            || self.bound_fft_gen != fft.generation()
            || self.bound_field_gen != field.generation()
            || self.bound_lut_gen != self.lut_gen;
        if need_rebind {
            self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water_splats_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.uniform_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(u_size as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(fft.disp_fold_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(fft.normal_foam_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(field.height_normal_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(field.biome_flow_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.repeat_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.clamp_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.river_lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: live_buf.as_entire_binding(),
                    },
                ],
            }));
            self.bound_pool_gen = pool.generation;
            self.bound_fft_gen = fft.generation();
            self.bound_field_gen = field.generation();
            self.bound_lut_gen = self.lut_gen;
        }

        let Some(ref bg) = self.bg else {
            return;
        };

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("water_splats_compute_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        for (i, b) in bodies[..count].iter().enumerate() {
            if b.slice_capacity == 0 {
                continue;
            }
            let dyn_off = (i * self.uniform_stride) as u32;
            cpass.set_bind_group(0, bg, &[dyn_off]);
            cpass.dispatch_workgroups(b.slice_capacity.div_ceil(64), 1, 1);
            self.dispatch_count = self.dispatch_count.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use crate::ocean_fft::OceanFftParams;
    use crate::terrain_field::TerrainFieldUpload;
    use engine_splat::types::SplatGpu;

    #[test]
    fn gpu_water_splats_emit_ocean_lake_and_river_into_pool() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut fft = GpuOceanFft::new(&gpu.device, 64, 2);
        let mut field = GpuTerrainField::new(&gpu.device);
        let mut water_splats = GpuWaterSplats::new(&gpu.device);

        // Simple sloping terrain: left side x < 0 is underwater (-3m), right side x > 8 is cliff (+4m)
        let gx = 32u32;
        let gz = 32u32;
        let mut hn = vec![[0.0f32; 4]; (gx * gz) as usize];
        let bf = vec![[0.0, 0.5, 0.0, 0.0]; (gx * gz) as usize];
        for iz in 0..gz {
            for ix in 0..gx {
                let wx = -32.0 + (ix as f32 / (gx - 1) as f32) * 64.0;
                let h = if wx > 8.0 { 4.0 } else { -3.0 };
                hn[(iz * gx + ix) as usize] = [h, 0.0, 1.0, 0.0];
            }
        }
        field.upload_full(
            &gpu.device,
            &gpu.queue,
            &TerrainFieldUpload {
                grid_x: gx,
                grid_z: gz,
                world_min_x: -32.0,
                world_min_z: -32.0,
                world_size_x: 64.0,
                world_size_z: 64.0,
                min_y: -4.0,
                max_y: 4.0,
                water_level: Some(0.0),
                height_normal_rgba: &hn,
                biome_flow_rgba: &bf,
            },
        );

        let ocean_cap = 4 * 16 * 16; // 1024
        let lake_cap = 16 * 16; // 256
        let river_cap = 16 * 6; // 96
        let total = ocean_cap + lake_cap + river_cap;

        let mut pool = GpuSplatPool::new(&gpu.device, total);
        let zeros = vec![SplatGpu::zeroed(); total];
        pool.upload_rest(&gpu.device, &gpu.queue, &zeros);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("water_splats_test_enc"),
            });
        fft.dispatch(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &OceanFftParams::default(),
            1.25,
            1.0 / 60.0,
        );

        let bodies = vec![
            WaterSplatBodyDispatch {
                mode: WaterSplatMode::Ocean,
                slice_offset: 0,
                slice_capacity: ocean_cap as u32,
                center_xz: [0.0, 0.0],
                water_y: 0.0,
                default_depth: 6.0,
                size_xz: [100.0, 100.0],
                inner_step: 0.5,
                flow_speed: 0.0,
                grid_primary: 16,
                grid_secondary: 4,
                circular: false,
                cull_under_terrain: true,
                enable_foam: true,
                shallow_rgb_255: [42.0, 188.0, 192.0],
                deep_rgb_255: [10.0, 44.0, 92.0],
                foam_rgb_255: [242.0, 248.0, 255.0],
                absorption_rgb: [0.35, 0.14, 0.09],
                clarity: 1.0,
                foam_strength: 1.0,
                wave_scale: 1.0,
                ripple_strength: 0.8,
                splat_scale: 1.0,
                fft_cascade_lengths: [250.0, 45.0, 7.0],
                kind_id: 1,
                footprint: 0,
                mat_slot: 0,
                river_lut: Vec::new(),
            },
            WaterSplatBodyDispatch {
                mode: WaterSplatMode::Lake,
                slice_offset: ocean_cap as u32,
                slice_capacity: lake_cap as u32,
                center_xz: [-12.0, 0.0],
                water_y: 0.5,
                default_depth: 3.5,
                size_xz: [16.0, 16.0],
                inner_step: 1.0,
                flow_speed: 0.3,
                grid_primary: 16,
                grid_secondary: 16,
                circular: true,
                cull_under_terrain: false,
                enable_foam: true,
                shallow_rgb_255: [42.0, 188.0, 192.0],
                deep_rgb_255: [10.0, 44.0, 92.0],
                foam_rgb_255: [242.0, 248.0, 255.0],
                absorption_rgb: [0.35, 0.14, 0.09],
                clarity: 1.0,
                foam_strength: 1.0,
                wave_scale: 0.3,
                ripple_strength: 0.5,
                splat_scale: 1.0,
                fft_cascade_lengths: [250.0, 45.0, 7.0],
                kind_id: 2,
                footprint: 0,
                mat_slot: 0,
                river_lut: Vec::new(),
            },
            WaterSplatBodyDispatch {
                mode: WaterSplatMode::River,
                slice_offset: (ocean_cap + lake_cap) as u32,
                slice_capacity: river_cap as u32,
                center_xz: [0.0, 0.0],
                water_y: 4.0,
                default_depth: 1.8,
                size_xz: [20.0, 4.0],
                inner_step: 1.0,
                flow_speed: 2.0,
                grid_primary: 16,
                grid_secondary: 6,
                circular: false,
                cull_under_terrain: false,
                enable_foam: true,
                shallow_rgb_255: [60.0, 195.0, 200.0],
                deep_rgb_255: [18.0, 74.0, 118.0],
                foam_rgb_255: [245.0, 250.0, 255.0],
                absorption_rgb: [0.30, 0.12, 0.08],
                clarity: 1.0,
                foam_strength: 1.0,
                wave_scale: 0.2,
                ripple_strength: 0.6,
                splat_scale: 1.0,
                fft_cascade_lengths: [250.0, 45.0, 7.0],
                kind_id: 3,
                footprint: 0,
                mat_slot: 0,
                river_lut: vec![
                    RiverLutSampleGpu {
                        pos_half_width: [0.0, 8.0, -10.0, 2.0],
                        tangent_speed: [0.0, -0.35, 0.94, 2.2],
                    },
                    RiverLutSampleGpu {
                        pos_half_width: [0.0, 1.0, 10.0, 2.5],
                        tangent_speed: [0.0, -0.35, 0.94, 2.6],
                    },
                ],
            },
        ];

        water_splats.dispatch_all(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &pool,
            &fft,
            &field,
            &WaterSplatsFrameContext {
                camera_pos: [0.0, 4.0, 0.0],
                elapsed_time: 1.25,
                use_fft: true,
            },
            &bodies,
        );
        assert_eq!(water_splats.dispatch_count(), 3);

        let read_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water_splats_readback"),
            size: (total * std::mem::size_of::<SplatGpu>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(
            &pool.live_splats_buf,
            0,
            &read_buf,
            0,
            read_buf.size(),
        );
        gpu.queue.submit(Some(encoder.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let splats: &[SplatGpu] = bytemuck::cast_slice(&data);

        let ocean_live: Vec<&SplatGpu> = splats[0..ocean_cap]
            .iter()
            .filter(|s| s.pos_density[3] > 0.05)
            .collect();
        let lake_live: Vec<&SplatGpu> = splats[ocean_cap..ocean_cap + lake_cap]
            .iter()
            .filter(|s| s.pos_density[3] > 0.05)
            .collect();
        let river_live: Vec<&SplatGpu> = splats[ocean_cap + lake_cap..total]
            .iter()
            .filter(|s| s.pos_density[3] > 0.05)
            .collect();

        assert!(ocean_live.len() > 200, "ocean must emit live splats");
        assert!(
            ocean_live.iter().all(|s| s.pos_density[0] < 9.5),
            "ocean splats over +4m cliff at x > 8 must be culled"
        );
        assert!(lake_live.len() > 140 && lake_live.len() < 230, "circular lake must mask corners");
        assert_eq!(river_live.len(), river_cap, "all river ribbon slots should be active");
        assert!(
            river_live
                .iter()
                .all(|s| s.pos_density.iter().all(|v| v.is_finite())),
            "all river splat positions/densities must be finite"
        );
    }

    #[test]
    fn gpu_water_splats_shoreline_alignment_and_stable_cull_on_coarse_terrain() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut fft = GpuOceanFft::new(&gpu.device, 64, 2);
        let mut field = GpuTerrainField::new(&gpu.device);
        let mut water_splats = GpuWaterSplats::new(&gpu.device);

        // Coarse 65x65 grid (cell_size = 3.0m -> [-96, 96]), underwater <= 45m, cliff >= 48m
        let gx = 65u32;
        let gz = 65u32;
        let cell = 3.0f32;
        let world_size = (gx - 1) as f32 * cell;
        let world_min = -0.5 * world_size;
        let mut hn = vec![[0.0f32; 4]; (gx * gz) as usize];
        let bf = vec![[0.0, 0.5, 0.0, 0.0]; (gx * gz) as usize];
        for iz in 0..gz {
            for ix in 0..gx {
                let wx = world_min + ix as f32 * cell;
                let h = if wx >= 48.0 { 3.0 } else { -3.0 };
                hn[(iz * gx + ix) as usize] = [h, 0.0, 1.0, 0.0];
            }
        }
        field.upload_full(
            &gpu.device,
            &gpu.queue,
            &TerrainFieldUpload {
                grid_x: gx,
                grid_z: gz,
                world_min_x: world_min,
                world_min_z: world_min,
                world_size_x: world_size,
                world_size_z: world_size,
                min_y: -3.0,
                max_y: 3.0,
                water_level: Some(0.0),
                height_normal_rgba: &hn,
                biome_flow_rgba: &bf,
            },
        );

        let rings = 5u32;
        let rg = 32u32;
        let ocean_cap = (rings * rg * rg) as usize;
        let mut pool = GpuSplatPool::new(&gpu.device, ocean_cap);
        pool.upload_rest(&gpu.device, &gpu.queue, &vec![SplatGpu::zeroed(); ocean_cap]);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);

        let body = WaterSplatBodyDispatch {
            mode: WaterSplatMode::Ocean,
            slice_offset: 0,
            slice_capacity: ocean_cap as u32,
            center_xz: [0.0, 0.0],
            water_y: 0.0,
            default_depth: 6.0,
            size_xz: [192.0, 192.0],
            inner_step: 0.25,
            flow_speed: 0.0,
            grid_primary: rg,
            grid_secondary: rings,
            circular: false,
            cull_under_terrain: true,
            enable_foam: true,
            shallow_rgb_255: [42.0, 188.0, 192.0],
            deep_rgb_255: [10.0, 44.0, 92.0],
            foam_rgb_255: [242.0, 248.0, 255.0],
            absorption_rgb: [0.35, 0.14, 0.09],
            clarity: 1.0,
            foam_strength: 1.0,
            wave_scale: 0.0,
            ripple_strength: 0.0,
            splat_scale: 1.0,
            fft_cascade_lengths: [250.0, 45.0, 7.0],
            kind_id: 1,
            footprint: 0,
            mat_slot: 0,
            river_lut: Vec::new(),
        };

        for cam in [[42.0, 5.0, 0.0], [30.0, 5.0, 0.0]] {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("water_shoreline_test_enc"),
                });
            fft.dispatch(&gpu.device, &gpu.queue, &mut enc, &OceanFftParams::default(), 0.0, 1.0 / 60.0);
            water_splats.dispatch_all(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &pool,
                &fft,
                &field,
                &WaterSplatsFrameContext {
                    camera_pos: cam,
                    elapsed_time: 0.0,
                    use_fft: false,
                },
                std::slice::from_ref(&body),
            );
            let read_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("water_shoreline_readback"),
                size: (ocean_cap * std::mem::size_of::<SplatGpu>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &read_buf, 0, read_buf.size());
            gpu.queue.submit(Some(enc.finish()));

            let slice = read_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let data = slice.get_mapped_range();
            let splats: &[SplatGpu] = bytemuck::cast_slice(&data);

            let mut near_shore_live = 0usize;
            for sp in splats {
                if sp.pos_density[3] <= 0.05 {
                    continue;
                }
                let wx = sp.pos_density[0];
                let wz = sp.pos_density[2];
                if wx >= world_min && wx <= world_min + world_size && wz >= world_min && wz <= world_min + world_size {
                    assert!(
                        wx < 47.0,
                        "water splat inside terrain at wx={wx} (cam={cam:?}) should be culled on +3m cliff"
                    );
                }
                if (43.0..=45.0).contains(&wx) && wz.abs() <= 10.0 {
                    near_shore_live += 1;
                }
            }
            assert!(
                near_shore_live > 20,
                "shoreline band [43..45] must keep live water splats at cam={cam:?} (got {near_shore_live})"
            );
        }
    }
}
