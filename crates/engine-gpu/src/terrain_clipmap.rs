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

    fn dispatch_and_readback(
        gpu: &GpuContext,
        clipmap: &mut GpuTerrainClipmap,
        pool: &GpuSplatPool,
        field: &GpuTerrainField,
        params: &TerrainClipmapDispatchParams,
    ) -> Vec<SplatGpu> {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_clipmap_readback_enc"),
            });
        clipmap.dispatch(&gpu.device, &gpu.queue, &mut enc, pool, field, params);
        let byte_len = (params.slice_capacity as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clipmap_readback_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &staging, 0, byte_len);
        gpu.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let out: Vec<SplatGpu> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    #[inline]
    fn unpack_ramp_id(sp: &SplatGpu) -> u32 {
        sp.cov0_color[3].to_bits() >> 24
    }

    #[test]
    fn gpu_terrain_clipmap_discrete_biome_no_interpolation_and_permutation_invariance() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut field = GpuTerrainField::new(&gpu.device);
        let mut clipmap = GpuTerrainClipmap::new(&gpu.device);

        let gx = 193u32;
        let gz = 193u32;
        let cell = 3.0f32;
        let world_size = (gx - 1) as f32 * cell; // 576.0
        let world_min = -0.5 * world_size; // -288.0

        let hn = vec![[2.76f32, 0.0, 1.0, 0.0]; (gx * gz) as usize];
        let mut bf = vec![[0.0f32; 4]; (gx * gz) as usize];
        let mut bf_swapped = vec![[0.0f32; 4]; (gx * gz) as usize];
        for iz in 0..gz {
            for ix in 0..gx {
                let i = (iz * gx + ix) as usize;
                let (b, bs) = if ix >= 109 { (6.0, 1.0) } else { (2.0, 5.0) };
                bf[i] = [b, 0.0, 0.0, 0.0];
                bf_swapped[i] = [bs, 0.0, 0.0, 0.0];
            }
        }

        let upload = TerrainFieldUpload {
            grid_x: gx,
            grid_z: gz,
            world_min_x: world_min,
            world_min_z: world_min,
            world_size_x: world_size,
            world_size_z: world_size,
            min_y: 2.0,
            max_y: 3.0,
            water_level: None,
            height_normal_rgba: &hn,
            biome_flow_rgba: &bf,
        };
        field.upload_full(&gpu.device, &gpu.queue, &upload);

        let rings = 7u32;
        let rg = 96u32;
        let capacity = rings * rg * rg;
        let mut pool = GpuSplatPool::new(&gpu.device, capacity as usize);
        pool.upload_rest(&gpu.device, &gpu.queue, &vec![SplatGpu::zeroed(); capacity as usize]);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);

        let mut biomes = (0..8u32)
            .map(|id| ClipmapBiomeGpu {
                rgb_noise: [100.0, 120.0, 140.0, 0.0],
                meta: [id, 0, 0, 0],
            })
            .collect::<Vec<_>>();
        let params = TerrainClipmapDispatchParams {
            camera_pos: [41.973, 4.97, -1.99],
            slice_offset: 0,
            slice_capacity: capacity,
            rings,
            ring_grid: rg,
            inner_step: 0.23,
            splat_scale: 1.07,
            macro_detail_strength: 0.0,
            contour_enabled: false,
            contour_step: 1.0,
            cliff_fill: true,
            outline_group_id: 1,
            biomes: biomes.clone(),
        };

        let splats_a = dispatch_and_readback(&gpu, &mut clipmap, &pool, &field, &params);
        let mut active_a = 0usize;
        let mut saw_2 = 0usize;
        let mut saw_6 = 0usize;
        for sp in &splats_a {
            if sp.pos_density[3] <= 0.5 {
                continue;
            }
            active_a += 1;
            let wx = sp.pos_density[0];
            let ix = ((wx - world_min) / cell).clamp(0.0, (gx - 1) as f32).round() as u32;
            let expected = if ix >= 109 { 6u32 } else { 2u32 };
            let got = unpack_ramp_id(sp);
            assert!(
                got == 2 || got == 6,
                "interpolated phantom biome {got} at wx={wx} (expected {expected})"
            );
            assert_eq!(got, expected, "biome mismatch vs CPU nearest-vertex at wx={wx}");
            if got == 2 {
                saw_2 += 1;
            } else {
                saw_6 += 1;
            }
        }
        assert!(active_a > 30_000 && saw_2 > 1000 && saw_6 > 1000);

        // Permute biome IDs (2 -> 5, 6 -> 1) and map their palette ramp tags back to 2 and 6.
        biomes[5].meta[0] = 2;
        biomes[1].meta[0] = 6;
        let upload_swapped = TerrainFieldUpload {
            biome_flow_rgba: &bf_swapped,
            ..upload
        };
        field.upload_full(&gpu.device, &gpu.queue, &upload_swapped);
        let params_swapped = TerrainClipmapDispatchParams { biomes, ..params };
        let splats_b = dispatch_and_readback(&gpu, &mut clipmap, &pool, &field, &params_swapped);

        for (a, b) in splats_a.iter().zip(splats_b.iter()) {
            assert_eq!(a.pos_density[3] > 0.5, b.pos_density[3] > 0.5);
            if a.pos_density[3] > 0.5 {
                assert_eq!(
                    unpack_ramp_id(a),
                    unpack_ramp_id(b),
                    "biome permutation must keep world-space material assignment invariant at ({}, {})",
                    a.pos_density[0],
                    a.pos_density[2]
                );
            }
        }
    }

    #[test]
    fn gpu_terrain_clipmap_vertex_alignment_non_square_edges_and_dirty_rect() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut field = GpuTerrainField::new(&gpu.device);
        let mut clipmap = GpuTerrainClipmap::new(&gpu.device);

        // Non-square odd grid: 65 x 33, cell_size = 2.0m -> [-64, 64] x [-32, 32]
        let gx = 65u32;
        let gz = 33u32;
        let cell = 2.0f32;
        let world_size_x = (gx - 1) as f32 * cell;
        let world_size_z = (gz - 1) as f32 * cell;
        let world_min_x = -0.5 * world_size_x;
        let world_min_z = -0.5 * world_size_z;
        let plane_h = |x: f32, z: f32| 1.25 + 0.35 * x - 0.25 * z;

        let mut hn = vec![[0.0f32; 4]; (gx * gz) as usize];
        let mut bf = vec![[0.0f32; 4]; (gx * gz) as usize];
        for iz in 0..gz {
            for ix in 0..gx {
                let wx = world_min_x + ix as f32 * cell;
                let wz = world_min_z + iz as f32 * cell;
                let i = (iz * gx + ix) as usize;
                hn[i] = [plane_h(wx, wz), 0.0, 1.0, 0.0];
                let bid = ((ix % 4) + (iz % 2) * 4) as f32;
                bf[i] = [bid, 0.5, 0.0, 0.0];
            }
        }
        field.upload_full(
            &gpu.device,
            &gpu.queue,
            &TerrainFieldUpload {
                grid_x: gx,
                grid_z: gz,
                world_min_x,
                world_min_z,
                world_size_x,
                world_size_z,
                min_y: -30.0,
                max_y: 40.0,
                water_level: None,
                height_normal_rgba: &hn,
                biome_flow_rgba: &bf,
            },
        );

        let rings = 3u32;
        let rg = 32u32;
        let capacity = rings * rg * rg;
        let mut pool = GpuSplatPool::new(&gpu.device, capacity as usize);
        pool.upload_rest(&gpu.device, &gpu.queue, &vec![SplatGpu::zeroed(); capacity as usize]);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);

        let biomes = (0..8u32)
            .map(|id| ClipmapBiomeGpu {
                rgb_noise: [110.0, 130.0, 120.0, 0.0],
                meta: [id, 0, 0, 0],
            })
            .collect::<Vec<_>>();
        let params = TerrainClipmapDispatchParams {
            camera_pos: [61.5, 25.0, 29.5], // right near the +X/+Z corner (64, 32)
            slice_offset: 0,
            slice_capacity: capacity,
            rings,
            ring_grid: rg,
            inner_step: 0.5, // ring 0..2 steps = 0.5, 1.0, 2.0 <= cell_size (2.0) -> mip 0
            splat_scale: 1.0,
            macro_detail_strength: 0.0,
            contour_enabled: false,
            contour_step: 1.0,
            cliff_fill: false,
            outline_group_id: 1,
            biomes,
        };

        let splats = dispatch_and_readback(&gpu, &mut clipmap, &pool, &field, &params);
        let mut checked = 0usize;
        let mut hit_last_col_or_row = false;
        let mut max_h_err = 0.0f32;
        for sp in &splats {
            if sp.pos_density[3] <= 0.5 {
                continue;
            }
            checked += 1;
            let wx = sp.pos_density[0];
            let wy = sp.pos_density[1];
            let wz = sp.pos_density[2];
            let expected_h = plane_h(wx, wz);
            let h_err = (wy - expected_h).abs();
            max_h_err = max_h_err.max(h_err);
            // f16 quantization around y ~= 20 is ~0.015; old half-texel bug was ~0.35m at x=64
            assert!(
                h_err < 0.03,
                "height misaligned at ({wx}, {wz}): got {wy}, expected {expected_h} (err={h_err})"
            );
            let ix = ((wx - world_min_x) / cell).clamp(0.0, (gx - 1) as f32).round() as u32;
            let iz = ((wz - world_min_z) / cell).clamp(0.0, (gz - 1) as f32).round() as u32;
            if ix == gx - 1 || iz == gz - 1 {
                hit_last_col_or_row = true;
            }
            let expected_bid = (ix % 4) + (iz % 2) * 4;
            assert_eq!(
                unpack_ramp_id(sp),
                expected_bid,
                "biome mismatch at ({wx}, {wz}) -> vertex ({ix}, {iz})"
            );
        }
        assert!(checked > 400, "expected active splats near corner, got {checked}");
        assert!(hit_last_col_or_row, "test must cover last column/row edge vertices");
        assert!(max_h_err < 0.03);

        // Incremental DirtyRect update touching the very last column & row [61..=64, 29..=32]
        let (dx0, dz0, dw, dh) = (61u32, 29u32, 4u32, 4u32);
        let mut sub_hn = Vec::with_capacity((dw * dh) as usize);
        let mut sub_bf = Vec::with_capacity((dw * dh) as usize);
        for iz in dz0..(dz0 + dh) {
            for ix in dx0..(dx0 + dw) {
                let wx = world_min_x + ix as f32 * cell;
                let wz = world_min_z + iz as f32 * cell;
                let h = plane_h(wx, wz) + 5.0;
                sub_hn.push([h, 0.0, 1.0, 0.0]);
                sub_bf.push([7.0, 0.9, 0.0, 0.0]);
                let i = (iz * gx + ix) as usize;
                hn[i] = [h, 0.0, 1.0, 0.0];
                bf[i] = [7.0, 0.9, 0.0, 0.0];
            }
        }
        field.upload_dirty_rect(&gpu.device, &gpu.queue, dx0, dz0, dw, dh, &sub_hn, &sub_bf);
        let splats_dirty = dispatch_and_readback(&gpu, &mut clipmap, &pool, &field, &params);
        let mut saw_updated_edge = 0usize;
        for sp in &splats_dirty {
            if sp.pos_density[3] <= 0.5 {
                continue;
            }
            let wx = sp.pos_density[0];
            let wy = sp.pos_density[1];
            let wz = sp.pos_density[2];
            let ix = ((wx - world_min_x) / cell).clamp(0.0, (gx - 1) as f32).round() as u32;
            let iz = ((wz - world_min_z) / cell).clamp(0.0, (gz - 1) as f32).round() as u32;
            let expected_bid = bf[(iz * gx + ix) as usize][0] as u32;
            assert_eq!(unpack_ramp_id(sp), expected_bid);
            if ix >= dx0 + 1 && iz >= dz0 + 1 {
                saw_updated_edge += 1;
                let expected_h = plane_h(wx, wz) + 5.0;
                assert!(
                    (wy - expected_h).abs() < 0.04,
                    "dirty rect height mismatch at ({wx}, {wz}): got {wy}, expected {expected_h}"
                );
            }
        }
        assert!(saw_updated_edge > 20, "expected active splats inside dirty edge patch");
    }

    #[test]
    fn gpu_terrain_clipmap_height_stability_across_camera_sweep_and_cliff() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut field = GpuTerrainField::new(&gpu.device);
        let mut clipmap = GpuTerrainClipmap::new(&gpu.device);

        // Harbor-like 193x193 grid (cell_size = 3.0m) with flat promenade (2.76m) beside coastal drop (-3.31m)
        let gx = 193u32;
        let gz = 193u32;
        let cell = 3.0f32;
        let world_size = (gx - 1) as f32 * cell;
        let world_min = -0.5 * world_size;

        let mut hn = vec![[0.0f32; 4]; (gx * gz) as usize];
        let mut bf = vec![[0.0f32; 4]; (gx * gz) as usize];
        for iz in 0..gz {
            for ix in 0..gx {
                let wx = world_min + ix as f32 * cell;
                let i = (iz * gx + ix) as usize;
                let (h, bid) = if wx <= 48.0 {
                    (2.76, if wx < 37.0 { 2.0 } else { 6.0 })
                } else if wx >= 54.0 {
                    (-3.31, 7.0)
                } else {
                    let t = (wx - 48.0) / 6.0;
                    (2.76 + (-3.31 - 2.76) * t, 3.0)
                };
                hn[i] = [h, 0.0, 1.0, 0.0];
                bf[i] = [bid, 0.5, 0.0, 0.0];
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
                min_y: -3.5,
                max_y: 3.0,
                water_level: Some(0.0),
                height_normal_rgba: &hn,
                biome_flow_rgba: &bf,
            },
        );

        let rings = 7u32;
        let rg = 96u32;
        let capacity = rings * rg * rg;
        let mut pool = GpuSplatPool::new(&gpu.device, capacity as usize);
        pool.upload_rest(&gpu.device, &gpu.queue, &vec![SplatGpu::zeroed(); capacity as usize]);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);

        let biomes = (0..8u32)
            .map(|id| ClipmapBiomeGpu {
                rgb_noise: [120.0, 130.0, 125.0, 0.0],
                meta: [id, 0, 0, 0],
            })
            .collect::<Vec<_>>();

        let mut per_xz: std::collections::HashMap<(i32, i32), (f32, f32)> =
            std::collections::HashMap::new();
        let mut roi_count = 0usize;
        let mut max_abs_err = 0.0f32;
        for step in 0..15 {
            let cam = [
                41.973 + step as f32 * 0.05,
                4.97,
                -1.99 - step as f32 * 0.75,
            ];
            let splats = dispatch_and_readback(
                &gpu,
                &mut clipmap,
                &pool,
                &field,
                &TerrainClipmapDispatchParams {
                    camera_pos: cam,
                    slice_offset: 0,
                    slice_capacity: capacity,
                    rings,
                    ring_grid: rg,
                    inner_step: 0.23,
                    splat_scale: 1.07,
                    macro_detail_strength: 0.0,
                    contour_enabled: false,
                    contour_step: 1.0,
                    cliff_fill: true,
                    outline_group_id: 1,
                    biomes: biomes.clone(),
                },
            );
            for sp in &splats {
                if sp.pos_density[3] <= 0.5 {
                    continue;
                }
                let wx = sp.pos_density[0];
                let wy = sp.pos_density[1];
                let wz = sp.pos_density[2];
                if (39.0..=47.0).contains(&wx) && (-32.0..=-8.0).contains(&wz) {
                    roi_count += 1;
                    assert_eq!(
                        unpack_ramp_id(sp),
                        6,
                        "promenade ROI must strictly sample biome 6 at ({wx}, {wz})"
                    );
                    max_abs_err = max_abs_err.max((wy - 2.76).abs());
                    let key = ((wx * 1000.0).round() as i32, (wz * 1000.0).round() as i32);
                    per_xz
                        .entry(key)
                        .and_modify(|(lo, hi)| {
                            *lo = lo.min(wy);
                            *hi = hi.max(wy);
                        })
                        .or_insert((wy, wy));
                }
            }
        }
        let max_delta = per_xz
            .values()
            .map(|(lo, hi)| hi - lo)
            .fold(0.0f32, f32::max);
        assert!(roi_count > 10_000, "expected dense ROI coverage across sweep, got {roi_count}");
        assert!(
            max_abs_err < 0.005,
            "promenade height error must stay < 5mm (got {max_abs_err}m)"
        );
        assert!(
            max_delta < 0.005,
            "same-XZ height drift across camera sweep must stay < 5mm (got {max_delta}m)"
        );
    }

    #[test]
    fn gpu_terrain_field_odd_mip_polyphase_preserves_last_row_col_and_linear_ramp() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut field = GpuTerrainField::new(&gpu.device);
        let mut clipmap = GpuTerrainClipmap::new(&gpu.device);

        // 193 x 193 odd grid (cell_size = 1.0m): mip 1 is 96x96, mip 2 is 48x48
        let gx = 193u32;
        let gz = 193u32;
        let world_size = (gx - 1) as f32; // 192.0
        let world_min = -0.5 * world_size; // -96.0

        // 1) Spike ONLY on the very last column ix = 192: old naive 2x2 mip dropped ix=192 completely.
        let mut hn = vec![[0.0f32, 0.0, 1.0, 0.0]; (gx * gz) as usize];
        let bf = vec![[0.0f32, 0.5, 0.0, 0.0]; (gx * gz) as usize];
        for iz in 0..gz {
            hn[(iz * gx + (gx - 1)) as usize] = [32.0, 0.0, 1.0, 0.0];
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
                min_y: 0.0,
                max_y: 32.0,
                water_level: None,
                height_normal_rgba: &hn,
                biome_flow_rgba: &bf,
            },
        );

        let rings = 2u32;
        let rg = 32u32;
        let capacity = rings * rg * rg;
        let mut pool = GpuSplatPool::new(&gpu.device, capacity as usize);
        pool.upload_rest(&gpu.device, &gpu.queue, &vec![SplatGpu::zeroed(); capacity as usize]);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);

        let biomes = vec![ClipmapBiomeGpu {
            rgb_noise: [120.0, 120.0, 120.0, 0.0],
            meta: [0, 0, 0, 0],
        }];
        let splats = dispatch_and_readback(
            &gpu,
            &mut clipmap,
            &pool,
            &field,
            &TerrainClipmapDispatchParams {
                camera_pos: [94.0, 10.0, 0.0],
                slice_offset: 0,
                slice_capacity: capacity,
                rings,
                ring_grid: rg,
                inner_step: 2.0, // span = 2.0 -> mip_level = 1.0 (96x96)
                splat_scale: 1.0,
                macro_detail_strength: 0.0,
                contour_enabled: false,
                contour_step: 1.0,
                cliff_fill: false,
                outline_group_id: 1,
                biomes: biomes.clone(),
            },
        );
        let max_edge_h = splats
            .iter()
            .filter(|s| s.pos_density[3] > 0.5 && s.pos_density[0] >= 94.0)
            .map(|s| s.pos_density[1])
            .fold(0.0f32, f32::max);
        assert!(
            max_edge_h > 4.0,
            "193->96 polyphase mip must include last column ix=192 (got max_edge_h={max_edge_h})"
        );

        // 2) Linear ramp across 193x193 sampled at mip 2 (inner_step = 4.0) near +X/+Z corner
        for iz in 0..gz {
            for ix in 0..gx {
                let h = 0.25 * ix as f32 + 0.15 * iz as f32;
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
                min_y: 0.0,
                max_y: 80.0,
                water_level: None,
                height_normal_rgba: &hn,
                biome_flow_rgba: &bf,
            },
        );
        let splats_ramp = dispatch_and_readback(
            &gpu,
            &mut clipmap,
            &pool,
            &field,
            &TerrainClipmapDispatchParams {
                camera_pos: [76.0, 40.0, 76.0],
                slice_offset: 0,
                slice_capacity: capacity,
                rings: 1,
                ring_grid: rg,
                inner_step: 4.0, // span = 4.0 -> mip_level = 2.0 (48x48)
                splat_scale: 1.0,
                macro_detail_strength: 0.0,
                contour_enabled: false,
                contour_step: 1.0,
                cliff_fill: false,
                outline_group_id: 1,
                biomes,
            },
        );
        let mut ramp_checked = 0usize;
        let mut max_ramp_err = 0.0f32;
        for sp in &splats_ramp {
            if sp.pos_density[3] <= 0.5 {
                continue;
            }
            let wx = sp.pos_density[0];
            let wz = sp.pos_density[2];
            // Stay 4m inside outer clamp border so mip-2 4x4 support lies inside the domain
            if wx <= 90.0 && wz <= 90.0 && wx >= 50.0 && wz >= 50.0 {
                ramp_checked += 1;
                let expected = 0.25 * (wx - world_min) + 0.15 * (wz - world_min);
                max_ramp_err = max_ramp_err.max((sp.pos_density[1] - expected).abs());
            }
        }
        assert!(ramp_checked > 30);
        assert!(
            max_ramp_err < 0.35,
            "odd-dimension mip-2 ramp must remain spatially unbiased (max_ramp_err={max_ramp_err})"
        );
    }
}
