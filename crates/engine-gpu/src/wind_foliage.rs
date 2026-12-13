use crate::splat_pool::GpuSplatPool;
use crate::wind_field::GpuWindField;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct WindFoliageUniformGpu {
    counts: [u32; 4],
    wind_origin_voxel: [f32; 4],
    wind_dims_dt: [f32; 4],
    global_dir_speed: [f32; 4],
    time_gust: [f32; 4],
}

impl Default for WindFoliageUniformGpu {
    fn default() -> Self {
        Self {
            counts: [0, 0, 0, 0],
            wind_origin_voxel: [-12.0, -3.0, -12.0, 0.75],
            wind_dims_dt: [32.0, 16.0, 32.0, 1.0 / 60.0],
            global_dir_speed: [1.0, 0.0, 0.0, 0.0],
            time_gust: [0.0, 0.0, 0.55, 9.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WindFoliageEntityGpu {
    pub model: [[f32; 4]; 4],
    pub inv_model: [[f32; 4]; 4],
    /// `x = pivot_y_local`, `y = height_extent`, `z = stiffness`, `w = damping`.
    pub spring_params: [f32; 4],
    /// `x = bend_scale`, `y = flutter_scale`, `z = height_exp`, `w = bitcast(flags)`.
    pub bend_params: [f32; 4],
}

impl Default for WindFoliageEntityGpu {
    fn default() -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            inv_model: Mat4::IDENTITY.to_cols_array_2d(),
            spring_params: [0.0, 1.0, 14.0, 3.2],
            bend_params: [0.35, 0.12, 1.8, f32::from_bits(1)],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct WindSwayStateGpu {
    sway_pos_turb: [f32; 4],
    sway_vel_phase: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct WindFoliageSplatMetaGpu {
    pub splat_idx: u32,
    pub entity_slot: u32,
    pub flags: u32,
    pub pad: u32,
}

/// CPU-side binding input per wind-responsive entity.
#[derive(Clone, Debug)]
pub struct WindFoliageEntityBinding {
    pub entity_id: u64,
    pub model: Mat4,
    pub pivot_y_local: f32,
    pub height_extent: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub bend_scale: f32,
    pub flutter_scale: f32,
    pub height_exp: f32,
    pub preserve_length: bool,
    pub splat_start: u32,
    pub splat_count: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct WindFoliageFrameParams {
    pub origin_min: [f32; 3],
    pub voxel_size: f32,
    pub grid_dims: [u32; 3],
    pub dt: f32,
    pub global_direction: [f32; 3],
    pub global_speed: f32,
    pub sim_time: f32,
    pub gust_strength: f32,
    pub gust_frequency: f32,
    pub gust_wavelength: f32,
}

/// Independent GPU Pre-Pass deforming wind-responsive foliage/splats in `live_splats_buf`
/// using God-of-War Spring-Damper sway + Length-Preserving Arc Bending (5/8 storage buffers).
pub struct GpuWindFoliage {
    bgl: wgpu::BindGroupLayout,
    update_sway_pipe: wgpu::ComputePipeline,
    deform_pipe: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    entities_buf: wgpu::Buffer,
    sway_buf: wgpu::Buffer,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,
    bound_wind_gen: u64,

    entities_cpu: Vec<WindFoliageEntityGpu>,
    entity_ids: Vec<u64>,
    total_splats: u32,
    entities_dirty: bool,
    active: bool,
    needs_restore: bool,
    dispatch_count: u64,
}

impl GpuWindFoliage {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wind_foliage_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/wind_foliage.wgsl").into()),
        });

        let s_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wind_foliage_bgl"),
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
                s_entry(1, true),  // rest_splats
                s_entry(2, false), // live_splats
                s_entry(3, true),  // splat_meta
                s_entry(4, true),  // entities
                s_entry(5, false), // sway_states
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wind_foliage_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let update_sway_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wind_foliage_update_sway"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_wind_foliage_update_sway"),
            compilation_options: Default::default(),
            cache: None,
        });
        let deform_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wind_foliage_deform"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_wind_foliage_deform"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_foliage_uniform"),
            contents: bytemuck::bytes_of(&WindFoliageUniformGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_foliage_meta"),
            contents: bytemuck::bytes_of(&WindFoliageSplatMetaGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let entities_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_foliage_entities"),
            contents: bytemuck::bytes_of(&WindFoliageEntityGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let sway_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_foliage_sway"),
            contents: bytemuck::bytes_of(&WindSwayStateGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            bgl,
            update_sway_pipe,
            deform_pipe,
            uniform_buf,
            meta_buf,
            entities_buf,
            sway_buf,
            bg: None,
            bound_pool_gen: 0,
            bound_wind_gen: 0,
            entities_cpu: Vec::new(),
            entity_ids: Vec::new(),
            total_splats: 0,
            entities_dirty: false,
            active: false,
            needs_restore: false,
            dispatch_count: 0,
        }
    }

    pub fn entity_count(&self) -> u32 {
        self.entities_cpu.len() as u32
    }

    pub fn total_splats(&self) -> u32 {
        self.total_splats
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn has_foliage(&self) -> bool {
        self.total_splats > 0 && !self.entities_cpu.is_empty()
    }

    pub fn needs_pass(&self) -> bool {
        self.has_foliage() && (self.active || self.needs_restore)
    }

    pub fn clear(&mut self) {
        self.entities_cpu.clear();
        self.entity_ids.clear();
        self.total_splats = 0;
        self.active = false;
        self.needs_restore = false;
        self.entities_dirty = false;
        self.bg = None;
    }

    pub fn set_active(&mut self, active: bool) {
        if self.active && !active && self.has_foliage() {
            self.needs_restore = true;
        }
        self.active = active;
    }

    pub fn deactivate_and_restore(&mut self) {
        if self.has_foliage() {
            self.needs_restore = true;
        }
        self.active = false;
    }

    pub fn upload_bindings(&mut self, device: &wgpu::Device, bindings: &[WindFoliageEntityBinding]) {
        self.upload_bindings_inner(device, bindings, None);
    }

    /// Optimized binding upload that skips static trunk/base splats (`flex <= 1e-4` with no legacy
    /// sine animation mode) from `splat_meta`, avoiding wasted GPU invocations on rigid bases.
    pub fn upload_bindings_filtered(
        &mut self,
        device: &wgpu::Device,
        bindings: &[WindFoliageEntityBinding],
        rest_splats: &[engine_splat::types::SplatGpu],
    ) {
        self.upload_bindings_inner(device, bindings, Some(rest_splats));
    }

    fn upload_bindings_inner(
        &mut self,
        device: &wgpu::Device,
        bindings: &[WindFoliageEntityBinding],
        rest_splats: Option<&[engine_splat::types::SplatGpu]>,
    ) {
        self.entities_cpu.clear();
        self.entity_ids.clear();
        if bindings.is_empty() {
            self.total_splats = 0;
            self.bg = None;
            return;
        }

        let total_cap: usize = bindings.iter().map(|b| b.splat_count as usize).sum();
        let mut meta = Vec::with_capacity(total_cap);
        let mut sways = Vec::with_capacity(bindings.len());

        for (slot, b) in bindings.iter().enumerate() {
            let inv = b.model.inverse();
            let flags = if b.preserve_length { 1u32 } else { 0u32 };
            let height_extent = b.height_extent.max(0.15);
            let height_exp = b.height_exp.clamp(0.5, 5.0);
            self.entities_cpu.push(WindFoliageEntityGpu {
                model: b.model.to_cols_array_2d(),
                inv_model: inv.to_cols_array_2d(),
                spring_params: [
                    b.pivot_y_local,
                    height_extent,
                    b.stiffness.clamp(1.0, 120.0),
                    b.damping.clamp(0.2, 30.0),
                ],
                bend_params: [
                    b.bend_scale.clamp(0.0, 3.0),
                    b.flutter_scale.clamp(0.0, 1.5),
                    height_exp,
                    f32::from_bits(flags),
                ],
            });
            self.entity_ids.push(b.entity_id);
            let phase = ((b.entity_id.wrapping_mul(2654435761) & 0xFFFF) as f32 / 65535.0)
                * std::f32::consts::TAU;
            sways.push(WindSwayStateGpu {
                sway_pos_turb: [0.0; 4],
                sway_vel_phase: [0.0, 0.0, 0.0, phase],
            });

            for offset in 0..b.splat_count {
                let splat_idx = b.splat_start + offset;
                if let Some(rest) = rest_splats {
                    if let Some(sp) = rest.get(splat_idx as usize) {
                        let h_above = (sp.pos_density[1] - b.pivot_y_local).max(0.0);
                        let h_norm = (h_above / height_extent).clamp(0.0, 1.25);
                        let flex = h_norm.powf(height_exp);
                        let legacy_anim_mode = sp.anim_extra[3].to_bits() & 0xFF00_0000;
                        if flex <= 1e-4 && legacy_anim_mode == 0 {
                            continue;
                        }
                    }
                }
                meta.push(WindFoliageSplatMetaGpu {
                    splat_idx,
                    entity_slot: slot as u32,
                    flags,
                    pad: 0,
                });
            }
        }

        self.total_splats = meta.len() as u32;
        if meta.is_empty() {
            meta.push(WindFoliageSplatMetaGpu::default());
        }
        self.meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_foliage_meta"),
            contents: bytemuck::cast_slice(&meta),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.entities_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_foliage_entities"),
            contents: bytemuck::cast_slice(&self.entities_cpu),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.sway_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_foliage_sway"),
            contents: bytemuck::cast_slice(&sways),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.entities_dirty = false;
        self.bg = None;
    }

    pub fn update_entity_model(&mut self, entity_id: u64, model: Mat4) {
        let model_cols = model.to_cols_array_2d();
        for (i, &id) in self.entity_ids.iter().enumerate() {
            if id == entity_id && self.entities_cpu[i].model != model_cols {
                self.entities_cpu[i].model = model_cols;
                self.entities_cpu[i].inv_model = model.inverse().to_cols_array_2d();
                self.entities_dirty = true;
            }
        }
    }

    /// Encode spring-damper update + foliage splat bend pass into `encoder`.
    pub fn encode_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
        wind: &GpuWindField,
        params: &WindFoliageFrameParams,
    ) -> bool {
        if !self.needs_pass() {
            return false;
        }
        if self.entities_dirty && !self.entities_cpu.is_empty() {
            queue.write_buffer(
                &self.entities_buf,
                0,
                bytemuck::cast_slice(&self.entities_cpu),
            );
            self.entities_dirty = false;
        }

        let is_active = self.active;
        let uniform = WindFoliageUniformGpu {
            counts: [
                self.total_splats,
                self.entities_cpu.len() as u32,
                if is_active { 1 } else { 0 },
                0,
            ],
            wind_origin_voxel: [
                params.origin_min[0],
                params.origin_min[1],
                params.origin_min[2],
                params.voxel_size.max(0.1),
            ],
            wind_dims_dt: [
                params.grid_dims[0] as f32,
                params.grid_dims[1] as f32,
                params.grid_dims[2] as f32,
                params.dt.clamp(0.001, 0.05),
            ],
            global_dir_speed: [
                params.global_direction[0],
                params.global_direction[1],
                params.global_direction[2],
                params.global_speed,
            ],
            time_gust: [
                params.sim_time,
                params.gust_strength,
                params.gust_frequency,
                params.gust_wavelength.max(1.0),
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        let wind_gen = wind.view_generation();
        if self.bg.is_none()
            || self.bound_pool_gen != pool.generation
            || self.bound_wind_gen != wind_gen
        {
            self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wind_foliage_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pool.rest_splats_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pool.live_splats_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.entities_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.sway_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(wind.current_vel_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(wind.linear_sampler()),
                    },
                ],
            }));
            self.bound_pool_gen = pool.generation;
            self.bound_wind_gen = wind_gen;
        }

        let Some(ref bg) = self.bg else {
            return false;
        };

        // Pass 1: Spring-Damper sway ODE per entity
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wind_foliage_sway_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.update_sway_pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups((self.entities_cpu.len() as u32).div_ceil(64), 1, 1);
        }

        // Pass 2: Pivot-root arc bend + flutter per splat
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wind_foliage_deform_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.deform_pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.total_splats.div_ceil(64), 1, 1);
        }

        if !is_active {
            self.needs_restore = false;
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wind_field::{GpuWindStepInput, WindMotorGpu};
    use engine_splat::types::SplatGpu;

    #[test]
    fn gpu_wind_foliage_bends_crown_preserves_length_and_restores_cleanly() {
        let Ok(ctx) = crate::context::GpuContext::new_headless() else {
            return;
        };
        let mut pool = GpuSplatPool::new(&ctx.device, 2);
        let mut root_s = SplatGpu::zeroed();
        root_s.pos_density = [0.0, 0.0, 0.0, 1.0];
        let mut tip_s = SplatGpu::zeroed();
        tip_s.pos_density = [0.0, 2.0, 0.0, 1.0];
        pool.upload_rest(&ctx.device, &ctx.queue, &[root_s, tip_s]);
        let mut init_enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        pool.copy_rest_to_live(&mut init_enc);
        ctx.queue.submit(Some(init_enc.finish()));

        let mut wind = GpuWindField::new(&ctx.device);
        let mut foliage = GpuWindFoliage::new(&ctx.device);
        foliage.upload_bindings(
            &ctx.device,
            &[WindFoliageEntityBinding {
                entity_id: 1,
                model: Mat4::IDENTITY,
                pivot_y_local: 0.0,
                height_extent: 2.0,
                stiffness: 12.0,
                damping: 2.8,
                bend_scale: 0.65,
                flutter_scale: 0.0,
                height_exp: 1.5,
                preserve_length: true,
                splat_start: 0,
                splat_count: 2,
            }],
        );
        foliage.set_active(true);

        for i in 0..35 {
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("foliage_test_enc"),
                });
            let step_in = GpuWindStepInput {
                grid_dims: [32, 16, 32],
                origin_min: [-12.0, -2.0, -12.0],
                voxel_size: 0.75,
                scroll_delta: [0, 0, 0],
                global_direction: [1.0, 0.0, 0.0],
                global_speed: 12.0,
                gust_strength: 0.0,
                gust_frequency: 0.5,
                gust_wavelength: 8.0,
                sim_time: i as f32 / 60.0,
                turbulence_strength: 0.0,
                turbulence_scale: 0.4,
                dt: 1.0 / 60.0,
                dissipation: 0.96,
                guiding_target: None,
                guiding_weight: 0.0,
                advection_rate: 1.0,
                vorticity: 0.0,
                jacobi_iterations: 2,
                analytical_only: false,
            };
            wind.encode_step(&ctx.device, &ctx.queue, &mut enc, &step_in, &[] as &[WindMotorGpu], &[]);
            foliage.encode_pass(
                &ctx.device,
                &ctx.queue,
                &mut enc,
                &pool,
                &wind,
                &WindFoliageFrameParams {
                    origin_min: step_in.origin_min,
                    voxel_size: step_in.voxel_size,
                    grid_dims: step_in.grid_dims,
                    dt: step_in.dt,
                    global_direction: step_in.global_direction,
                    global_speed: step_in.global_speed,
                    sim_time: step_in.sim_time,
                    gust_strength: 0.0,
                    gust_frequency: 0.5,
                    gust_wavelength: 8.0,
                },
            );
            ctx.queue.submit(Some(enc.finish()));
        }

        // Read back live_splats_buf
        let size = (2 * std::mem::size_of::<SplatGpu>()) as u64;
        let rb = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("foliage_rb"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &rb, 0, size);
        ctx.queue.submit(Some(enc.finish()));
        let sl = rb.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device.poll(wgpu::Maintain::Wait);
        let mapped = sl.get_mapped_range();
        let splats: &[SplatGpu] = bytemuck::cast_slice(&mapped);
        let root_p = glam::Vec3::from_slice(&splats[0].pos_density[0..3]);
        let tip_p = glam::Vec3::from_slice(&splats[1].pos_density[0..3]);
        drop(mapped);
        rb.unmap();

        assert!(root_p.length() < 1e-4, "root pivot splat must stay pinned: {root_p:?}");
        assert!(tip_p.x > 0.25, "tip splat must lean downwind (+X): {tip_p:?}");
        assert!(tip_p.y < 2.0, "length-preserving arc bend must lower Y slightly: {tip_p:?}");
        let arc_len = tip_p.length();
        assert!((arc_len - 2.0).abs() < 0.05, "arc length should stay ~2.0, got {arc_len}");

        // Now deactivate and verify clean restoration to rest_splats
        foliage.deactivate_and_restore();
        let mut enc2 = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        foliage.encode_pass(
            &ctx.device,
            &ctx.queue,
            &mut enc2,
            &pool,
            &wind,
            &WindFoliageFrameParams {
                origin_min: [-12.0, -2.0, -12.0],
                voxel_size: 0.75,
                grid_dims: [32, 16, 32],
                dt: 1.0 / 60.0,
                global_direction: [1.0, 0.0, 0.0],
                global_speed: 0.0,
                sim_time: 1.0,
                gust_strength: 0.0,
                gust_frequency: 0.5,
                gust_wavelength: 8.0,
            },
        );
        enc2.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &rb, 0, size);
        ctx.queue.submit(Some(enc2.finish()));
        let sl2 = rb.slice(..);
        sl2.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device.poll(wgpu::Maintain::Wait);
        let mapped2 = sl2.get_mapped_range();
        let splats2: &[SplatGpu] = bytemuck::cast_slice(&mapped2);
        let tip_restored = glam::Vec3::from_slice(&splats2[1].pos_density[0..3]);
        assert!((tip_restored - glam::Vec3::new(0.0, 2.0, 0.0)).length() < 1e-4);
    }
}
