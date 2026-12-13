use crate::splat_pool::GpuSplatPool;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

pub const MAX_GPU_CHEM_MODELS: usize = 16;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ChemSplatMetaGpu {
    pub splat_idx: u32,
    /// Bit 0 = is_world_space
    pub flags: u32,
    /// Model matrix slot (`0..MAX_GPU_CHEM_MODELS`)
    pub slot_idx: u32,
    /// Reactivity bitmask: bit 0 = burn/char, bit 1 = frost, bit 2 = charge
    pub reactivity: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ChemSurfaceUniform {
    counts: [u32; 4],
    field_bounds: [f32; 4],
    time_params: [f32; 4],
    models: [[[f32; 4]; 4]; MAX_GPU_CHEM_MODELS],
}

impl Default for ChemSurfaceUniform {
    fn default() -> Self {
        Self {
            counts: [0, 1, 1, 0],
            field_bounds: [-1.0, -1.0, 0.5, 0.5],
            time_params: [0.0, 1.0, 0.85, 0.85],
            models: [Mat4::IDENTITY.to_cols_array_2d(); MAX_GPU_CHEM_MODELS],
        }
    }
}

/// Independent GPU Compute Pass overlaying persistent EnvironmentField channels
/// (`burn`, `char_ash`, `frost`, `charge`) onto `live_splats_buf` via `Rgba32Float` `texture_2d<f32>`.
/// Uses strictly 3/8 storage buffers + 1 sampled texture, leaving `project_splats.wgsl` and `mpm_sim.wgsl`
/// untouched at 8/8 WebGPU storage buffer limits!
pub struct GpuChemistrySurface {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    chem_tex: wgpu::Texture,
    chem_tex_view: wgpu::TextureView,
    chem_tex_dims: (u32, u32),
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,

    total_meta: u32,
    models: [[[f32; 4]; 4]; MAX_GPU_CHEM_MODELS],
    slot_entity_ids: [u64; MAX_GPU_CHEM_MODELS],
    slot_count: u32,
    field_bounds: [f32; 4],
    sim_time: f32,
    active: bool,
    dirty: bool,
    dispatch_count: u64,
}

impl GpuChemistrySurface {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("chemistry_surface_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/chemistry_surface.wgsl").into(),
            ),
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
            label: Some("chemistry_surface_bgl"),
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
                s_entry(3, true),  // chem_meta
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("chemistry_surface_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("chemistry_surface_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_chemistry_surface"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chemistry_surface_uniform"),
            contents: bytemuck::bytes_of(&ChemSurfaceUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chemistry_surface_meta"),
            contents: bytemuck::bytes_of(&ChemSplatMetaGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let (chem_tex, chem_tex_view) = create_chem_texture(device, 1, 1);

        Self {
            bgl,
            pipeline,
            uniform_buf,
            meta_buf,
            chem_tex,
            chem_tex_view,
            chem_tex_dims: (1, 1),
            bg: None,
            bound_pool_gen: 0,
            total_meta: 0,
            models: [Mat4::IDENTITY.to_cols_array_2d(); MAX_GPU_CHEM_MODELS],
            slot_entity_ids: [0; MAX_GPU_CHEM_MODELS],
            slot_count: 0,
            field_bounds: [-1.0, -1.0, 0.5, 0.5],
            sim_time: 0.0,
            active: false,
            dirty: false,
            dispatch_count: 0,
        }
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn total_meta(&self) -> u32 {
        self.total_meta
    }

    pub fn is_active(&self) -> bool {
        self.active && self.total_meta > 0
    }

    /// True when the chemistry compute pass should be encoded (either actively tinting, or
    /// performing a one-shot restore pass after `deactivate_and_restore()`).
    pub fn needs_pass(&self) -> bool {
        (self.active || self.dirty) && self.total_meta > 0
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub fn clear(&mut self) {
        self.total_meta = 0;
        self.slot_count = 0;
        self.slot_entity_ids = [0; MAX_GPU_CHEM_MODELS];
        self.models = [Mat4::IDENTITY.to_cols_array_2d(); MAX_GPU_CHEM_MODELS];
        self.active = false;
        self.dirty = false;
        self.bg = None;
    }

    /// Upload per-splat reactivity metadata and entity model slots.
    pub fn upload_bindings(
        &mut self,
        device: &wgpu::Device,
        meta: &[ChemSplatMetaGpu],
        entity_models: &[(u64, Mat4)],
    ) {
        self.total_meta = meta.len() as u32;
        self.slot_entity_ids = [0; MAX_GPU_CHEM_MODELS];
        self.models = [Mat4::IDENTITY.to_cols_array_2d(); MAX_GPU_CHEM_MODELS];
        self.slot_count = entity_models.len().min(MAX_GPU_CHEM_MODELS) as u32;
        for (i, &(eid, m)) in entity_models.iter().take(MAX_GPU_CHEM_MODELS).enumerate() {
            self.slot_entity_ids[i] = eid;
            self.models[i] = if m.is_finite() {
                m.to_cols_array_2d()
            } else {
                Mat4::IDENTITY.to_cols_array_2d()
            };
        }

        let dummy = [ChemSplatMetaGpu::default()];
        let slice = if meta.is_empty() { &dummy[..] } else { meta };
        self.meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chemistry_surface_meta"),
            contents: bytemuck::cast_slice(slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.bg = None;
        if self.active && self.total_meta > 0 {
            self.dirty = true;
        }
    }

    /// Update a bound entity's model matrix during O(1) transform sync.
    pub fn update_entity_model(&mut self, entity_id: u64, model: Mat4) {
        let new_cols = if model.is_finite() {
            model.to_cols_array_2d()
        } else {
            Mat4::IDENTITY.to_cols_array_2d()
        };
        for i in 0..(self.slot_count as usize) {
            if self.slot_entity_ids[i] == entity_id {
                if self.models[i] != new_cols {
                    self.models[i] = new_cols;
                    if self.active {
                        self.dirty = true;
                    }
                }
                break;
            }
        }
    }

    /// Advance animation clock for active fire/charge/frost flicker without re-uploading an unchanged texture.
    pub fn set_sim_time(&mut self, sim_time: f32) {
        if sim_time.is_finite() && (sim_time - self.sim_time).abs() > 1e-6 {
            self.sim_time = sim_time;
            if self.active {
                self.dirty = true;
            }
        }
    }

    /// Upload packed `Rgba32Float` chemistry field data (`[burn, char_ash, frost, charge]`) and world bounds.
    pub fn upload_field_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grid_x: u32,
        grid_z: u32,
        origin_x: f32,
        origin_z: f32,
        world_size_x: f32,
        world_size_z: f32,
        rgba32f: &[[f32; 4]],
        sim_time: f32,
    ) {
        let gx = grid_x.max(1);
        let gz = grid_z.max(1);
        let expected = (gx as usize) * (gz as usize);
        if rgba32f.len() != expected {
            return;
        }

        if self.chem_tex_dims != (gx, gz) {
            let (tex, view) = create_chem_texture(device, gx, gz);
            self.chem_tex = tex;
            self.chem_tex_view = view;
            self.chem_tex_dims = (gx, gz);
            self.bg = None;
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.chem_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(rgba32f),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(gx * 16),
                rows_per_image: Some(gz),
            },
            wgpu::Extent3d {
                width: gx,
                height: gz,
                depth_or_array_layers: 1,
            },
        );

        let inv_sx = if world_size_x.is_finite() && world_size_x > 1e-4 {
            1.0 / world_size_x
        } else {
            1.0
        };
        let inv_sz = if world_size_z.is_finite() && world_size_z > 1e-4 {
            1.0 / world_size_z
        } else {
            1.0
        };
        self.field_bounds = [
            if origin_x.is_finite() { origin_x } else { 0.0 },
            if origin_z.is_finite() { origin_z } else { 0.0 },
            inv_sx,
            inv_sz,
        ];
        self.sim_time = if sim_time.is_finite() { sim_time } else { 0.0 };
        self.active = true;
        self.dirty = true;
    }

    /// Disable chemistry overlay and restore rest colors on next pass (e.g. on Stop rollback).
    pub fn deactivate_and_restore(&mut self) {
        if self.active {
            self.active = false;
            self.dirty = true;
        }
    }

    /// Encode the chemistry surface compute pass into `encoder` when dirty or active.
    pub fn encode_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
        force_dispatch: bool,
    ) {
        if self.total_meta == 0 || pool.splat_count == 0 {
            self.dirty = false;
            return;
        }
        if !self.dirty && !force_dispatch {
            return;
        }

        if self.bg.is_none() || self.bound_pool_gen != pool.generation {
            self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("chemistry_surface_bg"),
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
                        resource: wgpu::BindingResource::TextureView(&self.chem_tex_view),
                    },
                ],
            }));
            self.bound_pool_gen = pool.generation;
        }

        let uniform = ChemSurfaceUniform {
            counts: [
                self.total_meta,
                self.chem_tex_dims.0,
                self.chem_tex_dims.1,
                u32::from(self.active),
            ],
            field_bounds: self.field_bounds,
            time_params: [self.sim_time, 1.0, 0.85, 0.85],
            models: self.models,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        let groups = self.total_meta.div_ceil(64);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("chemistry_surface_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.bg.as_ref().unwrap(), &[]);
        pass.dispatch_workgroups(groups, 1, 1);

        self.dirty = false;
        self.dispatch_count = self.dispatch_count.saturating_add(1);
    }
}

fn create_chem_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("chemistry_surface_rgba32f"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use engine_core::render_settings::{AnimMode, FootprintShape};
    use engine_splat::types::{SplatGpu, covariance_from_basis, unpack_rgb_ramp};
    use glam::Vec3;

    #[test]
    fn gpu_chemistry_surface_tints_burn_char_frost_charge_and_restores_cleanly() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let cov = covariance_from_basis(Vec3::X, Vec3::Z, Vec3::Y, 0.1, 0.1, 0.05);
        let mk = |pos: Vec3| {
            SplatGpu::new(
                pos,
                0.98,
                cov,
                [80, 160, 80],
                2,
                1,
                FootprintShape::Square,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )
        };

        // 4 reactive splats at 4 corners of a 2x2 field + 1 untagged splat
        let splats = vec![
            mk(Vec3::new(0.0, 0.0, 0.0)), // cell (0,0): burn
            mk(Vec3::new(2.0, 0.0, 0.0)), // cell (1,0): char_ash
            mk(Vec3::new(0.0, 0.0, 2.0)), // cell (0,1): frost
            mk(Vec3::new(2.0, 0.0, 2.0)), // cell (1,1): charge
            mk(Vec3::new(1.0, 0.0, 1.0)), // untagged
        ];

        let mut pool = GpuSplatPool::new(&gpu.device, 16);
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);
        pool.set_use_live(true);

        let mut chem = GpuChemistrySurface::new(&gpu.device);
        let meta = vec![
            ChemSplatMetaGpu { splat_idx: 0, flags: 1, slot_idx: 0, reactivity: 0b111 },
            ChemSplatMetaGpu { splat_idx: 1, flags: 1, slot_idx: 0, reactivity: 0b111 },
            ChemSplatMetaGpu { splat_idx: 2, flags: 1, slot_idx: 0, reactivity: 0b111 },
            ChemSplatMetaGpu { splat_idx: 3, flags: 1, slot_idx: 0, reactivity: 0b111 },
        ];
        chem.upload_bindings(&gpu.device, &meta, &[(1, Mat4::IDENTITY)]);

        // 2x2 texture: (0,0)=burn, (1,0)=char, (0,1)=frost, (1,1)=charge
        let tex_data = vec![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        chem.upload_field_texture(
            &gpu.device,
            &gpu.queue,
            2,
            2,
            0.0,
            0.0,
            2.0,
            2.0,
            &tex_data,
            0.5,
        );

        let read_live = |device: &wgpu::Device, queue: &wgpu::Queue, pool: &GpuSplatPool| -> Vec<SplatGpu> {
            let bytes = (splats.len() * std::mem::size_of::<SplatGpu>()) as u64;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chem_readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &staging, 0, bytes);
            queue.submit(Some(enc.finish()));
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let view = slice.get_mapped_range();
            let out: Vec<SplatGpu> = bytemuck::cast_slice(&view).to_vec();
            drop(view);
            staging.unmap();
            out
        };

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        chem.encode_pass(&gpu.device, &gpu.queue, &mut enc, &pool, false);
        gpu.queue.submit(Some(enc.finish()));

        let out = read_live(&gpu.device, &gpu.queue, &pool);
        let (c0, r0) = unpack_rgb_ramp(out[0].cov0_color[3]);
        let (c1, r1) = unpack_rgb_ramp(out[1].cov0_color[3]);
        let (c2, r2) = unpack_rgb_ramp(out[2].cov0_color[3]);
        let (c3, r3) = unpack_rgb_ramp(out[3].cov0_color[3]);
        let (c4, r4) = unpack_rgb_ramp(out[4].cov0_color[3]);

        // Affected elemental splats switch to ramp=0 (OKLab exact matching) so fire/ice/electric
        // tints are not remapped through the underlying grass/stone 4-step ramp; untagged splat 4 stays ramp=2.
        assert_eq!(
            (r0, r1, r2, r3, r4),
            (0, 0, 0, 0, 2),
            "Active chemistry splats must override ramp to 0 while untagged splat preserves ramp 2"
        );
        assert!(c0[0] > 200 && c0[2] < 110, "Burn splat must glow warm orange-gold: {c0:?}");
        assert!(c1[0] < 60 && c1[1] < 60 && c1[2] < 60, "Char splat must darken to soot: {c1:?}");
        assert!(c2[2] > 210 && c2[1] > 210, "Frost splat must brighten to ice cyan-white: {c2:?}");
        assert!(
            c3[2] > 140 && c3[1] > 175 && c3[2] > c3[0] + 50,
            "Charge splat must flash electric cyan: {c3:?}"
        );
        assert_eq!(c4, [80, 160, 80], "Untagged splat must stay completely untouched");

        // Deactivate & restore -> exact original base RGB & palette ramp!
        chem.deactivate_and_restore();
        let mut enc2 = gpu.device.create_command_encoder(&Default::default());
        chem.encode_pass(&gpu.device, &gpu.queue, &mut enc2, &pool, false);
        gpu.queue.submit(Some(enc2.finish()));
        let restored = read_live(&gpu.device, &gpu.queue, &pool);
        for i in 0..4 {
            let (ci, ri) = unpack_rgb_ramp(restored[i].cov0_color[3]);
            assert_eq!(ci, [80, 160, 80], "Deactivate must restore exact rest color on splat {i}");
            assert_eq!(ri, 2, "Deactivate must restore exact rest palette ramp on splat {i}");
        }
    }
}
