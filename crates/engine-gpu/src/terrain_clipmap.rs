//! Camera-Following GPU Clipmap Concentric-Ring Terrain Splat Emitter (`GpuTerrainClipmap`).
//!
//! Writes active terrain splats zero-copy into a reserved slice of `GpuSplatPool::live_splats_buf`
//! reading the shared `GpuTerrainField` textures (`height_normal_tex` + `biome_flow_tex`).
//! Uses strictly 1/8 Storage Buffers & 2/16 Sampled Textures (100% WebGPU Core compliant).

use crate::splat_pool::GpuSplatPool;
use crate::terrain_field::GpuTerrainField;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const MAX_CLIPMAP_BIOMES: usize = 16;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ClipmapBiomeGpu {
    /// `xyz = sRGB 0..255`, `w = color_noise`
    pub rgb_noise: [f32; 4],
    /// `x = ramp_id`, `y = footprint`, `z = mat_slot`, `w = pad`
    pub meta: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ClipmapUniform {
    cam_step: [f32; 4],
    world_min_size: [f32; 4],
    style_params: [f32; 4],
    layout_a: [u32; 4],
    layout_b: [u32; 4],
    biomes: [ClipmapBiomeGpu; MAX_CLIPMAP_BIOMES],
}

impl Default for ClipmapUniform {
    fn default() -> Self {
        Self {
            cam_step: [0.0, 0.0, 0.0, 0.35],
            world_min_size: [-10.0, -10.0, 20.0, 20.0],
            style_params: [0.96, 0.22, 0.45, -100_000.0],
            layout_a: [0, 0, 5, 64],
            layout_b: [1, 1, 1, 1],
            biomes: [ClipmapBiomeGpu::default(); MAX_CLIPMAP_BIOMES],
        }
    }
}

/// Per-frame dispatch parameters for `GpuTerrainClipmap`.
#[derive(Clone, Debug)]
pub struct TerrainClipmapDispatchParams {
    pub camera_pos: [f32; 3],
    pub slice_offset: u32,
    pub slice_capacity: u32,
    pub rings: u32,
    pub ring_grid: u32,
    pub inner_step: f32,
    pub splat_scale: f32,
    pub macro_detail_strength: f32,
    pub contour_enabled: bool,
    pub contour_step: f32,
    pub cliff_fill: bool,
    pub outline_group_id: u16,
    pub biomes: Vec<ClipmapBiomeGpu>,
}

pub struct GpuTerrainClipmap {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,
    bound_field_gen: u64,
    dispatch_count: u64,
}

impl GpuTerrainClipmap {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_clipmap_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/terrain_clipmap.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_clipmap_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
            label: Some("terrain_clipmap_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain_clipmap_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_terrain_clipmap"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_clipmap_uniform"),
            contents: bytemuck::bytes_of(&ClipmapUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain_clipmap_linear_sampler"),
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
            linear_sampler,
            bg: None,
            bound_pool_gen: 0,
            bound_field_gen: 0,
            dispatch_count: 0,
        }
    }

    #[inline]
    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn invalidate_bindings(&mut self) {
        self.bg = None;
        self.bound_pool_gen = 0;
        self.bound_field_gen = 0;
    }

    /// Dispatch concentric-ring clipmap splat generation into `pool.live_splats_buf`.
    pub fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
        field: &GpuTerrainField,
        params: &TerrainClipmapDispatchParams,
    ) {
        if !field.is_valid() || params.slice_capacity == 0 || !pool.is_live_allocated() {
            return;
        }
        let live_buf = &pool.live_splats_buf;

        let fu = field.uniform_data();
        let rings = params.rings.clamp(1, 8);
        let rg = ((params.ring_grid.clamp(16, 128)) / 2) * 2;
        let needed = (rings * rg * rg).min(params.slice_capacity);
        if needed == 0 {
            return;
        }

        let mut biomes = [ClipmapBiomeGpu::default(); MAX_CLIPMAP_BIOMES];
        let bcount = params.biomes.len().clamp(1, MAX_CLIPMAP_BIOMES);
        for (i, b) in params.biomes.iter().take(MAX_CLIPMAP_BIOMES).enumerate() {
            biomes[i] = *b;
        }
        if params.biomes.is_empty() {
            biomes[0] = ClipmapBiomeGpu {
                rgb_noise: [110.0, 165.0, 92.0, 0.08],
                meta: [0, 0, 0, 0],
            };
        }

        let mut flags = 0u32;
        if params.cliff_fill {
            flags |= 1;
        }
        if params.contour_enabled {
            flags |= 2;
        }
        if fu.height_water[3] > 0.5 {
            flags |= 4;
        }

        let u_data = ClipmapUniform {
            cam_step: [
                params.camera_pos[0],
                params.camera_pos[1],
                params.camera_pos[2],
                params.inner_step.clamp(0.06, 8.0),
            ],
            world_min_size: fu.world_min_size,
            style_params: [
                params.splat_scale.clamp(0.35, 2.5),
                params.macro_detail_strength.clamp(0.0, 1.0),
                params.contour_step.clamp(0.08, 25.0),
                fu.height_water[2],
            ],
            layout_a: [params.slice_offset, params.slice_capacity, rings, rg],
            layout_b: [
                params.outline_group_id as u32,
                bcount as u32,
                flags,
                field.mip_count(),
            ],
            biomes,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u_data));

        let need_rebind = self.bg.is_none()
            || self.bound_pool_gen != pool.generation
            || self.bound_field_gen != field.generation();
        if need_rebind {
            self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain_clipmap_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(field.height_normal_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(field.biome_flow_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: live_buf.as_entire_binding(),
                    },
                ],
            }));
            self.bound_pool_gen = pool.generation;
            self.bound_field_gen = field.generation();
        }

        let Some(ref bg) = self.bg else {
            return;
        };
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("terrain_clipmap_compute_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, bg, &[]);
        cpass.dispatch_workgroups(params.slice_capacity.div_ceil(64), 1, 1);
        self.dispatch_count = self.dispatch_count.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use crate::terrain_field::TerrainFieldUpload;
    use engine_splat::types::SplatGpu;

    #[test]
    fn gpu_terrain_field_and_clipmap_emit_valid_splats_and_dirty_rect() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut field = GpuTerrainField::new(&gpu.device);
        let mut clipmap = GpuTerrainClipmap::new(&gpu.device);

        // 64x64 world terrain covering [-64, 64] x [-64, 64]
        let gx = 64u32;
        let gz = 64u32;
        let mut hn = vec![[0.0f32; 4]; (gx * gz) as usize];
        let mut bf = vec![[0.0f32; 4]; (gx * gz) as usize];
        for iz in 0..gz {
            for ix in 0..gx {
                let i = (iz * gx + ix) as usize;
                let h = ((ix as f32) * 0.15).sin() * 2.5 + ((iz as f32) * 0.12).cos() * 1.5;
                hn[i] = [h, 0.0, 1.0, 0.0];
                bf[i] = [0.0, 0.5, 1.0, 0.0];
            }
        }
        field.upload_full(
            &gpu.device,
            &gpu.queue,
            &TerrainFieldUpload {
                grid_x: gx,
                grid_z: gz,
                world_min_x: -64.0,
                world_min_z: -64.0,
                world_size_x: 128.0,
                world_size_z: 128.0,
                min_y: -4.0,
                max_y: 4.0,
                water_level: Some(-0.5),
                height_normal_rgba: &hn,
                biome_flow_rgba: &bf,
            },
        );
        assert!(field.is_valid());
        assert!(field.mip_count() >= 6);

        // Exercise incremental DirtyRect sub-rect update
        let sub_hn = vec![[5.0f32, 0.0, 1.0, 0.0]; 16];
        let sub_bf = vec![[2.0f32, 0.9, 0.5, -0.5]; 16];
        field.upload_dirty_rect(&gpu.device, &gpu.queue, 30, 30, 4, 4, &sub_hn, &sub_bf);

        let capacity = 4 * 32 * 32; // 4096 clipmap slots
        let mut pool = GpuSplatPool::new(&gpu.device, capacity as usize);
        let init_splats = vec![SplatGpu::zeroed(); capacity as usize];
        pool.upload_rest(&gpu.device, &gpu.queue, &init_splats);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_clipmap_enc"),
            });
        clipmap.dispatch(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &pool,
            &field,
            &TerrainClipmapDispatchParams {
                camera_pos: [0.0, 12.0, 0.0],
                slice_offset: 0,
                slice_capacity: capacity,
                rings: 4,
                ring_grid: 32,
                inner_step: 0.5,
                splat_scale: 1.0,
                macro_detail_strength: 0.25,
                contour_enabled: true,
                contour_step: 1.0,
                cliff_fill: true,
                outline_group_id: 1,
                biomes: vec![
                    ClipmapBiomeGpu {
                        rgb_noise: [96.0, 178.0, 88.0, 0.08],
                        meta: [0, 0, 0, 0],
                    },
                    ClipmapBiomeGpu {
                        rgb_noise: [148.0, 134.0, 118.0, 0.12],
                        meta: [1, 0, 0, 0],
                    },
                    ClipmapBiomeGpu {
                        rgb_noise: [128.0, 124.0, 130.0, 0.10],
                        meta: [2, 0, 0, 0],
                    },
                ],
            },
        );

        // Read back emitted live_splats and verify finite active splats
        let byte_len = (capacity as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clipmap_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(
            &pool.live_splats_buf,
            0,
            &staging,
            0,
            byte_len,
        );
        gpu.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let splats: &[SplatGpu] = bytemuck::cast_slice(&data);

        let mut active_count = 0usize;
        let mut saw_dirty_elev = false;
        for sp in splats {
            assert!(
                sp.pos_density[0].is_finite()
                    && sp.pos_density[1].is_finite()
                    && sp.pos_density[2].is_finite()
                    && sp.pos_density[3].is_finite()
            );
            if sp.pos_density[3] > 0.5 {
                active_count += 1;
                if sp.pos_density[1] > 4.2 {
                    saw_dirty_elev = true;
                }
            }
        }
        // Ring 0 has 1024 active; outer 3 rings each have 768 active => up to 3328 active splats
        assert!(
            active_count >= 2500 && active_count <= 3328,
            "Unexpected active clipmap splat count: {active_count}"
        );
        assert!(saw_dirty_elev, "DirtyRect raised patch must appear in emitted clipmap splats");
        assert_eq!(clipmap.dispatch_count(), 1);
    }
}
