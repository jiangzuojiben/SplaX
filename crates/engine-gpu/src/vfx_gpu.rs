//! Niagara-Style Zero-Copy GPU Compute VFX Simulator (`GpuVfxSim`).
//! Drives `SimTarget::GpuCompute` emitters completely on GPU (4/8 WebGPU Core storage buffers),
//! writing 3D floating dust mote splats directly into `GpuSplatPool::live_splats_buf` and
//! exact world-space motion deltas into `GpuSplatPool::motion_delta_buf`.

use crate::splat_pool::GpuSplatPool;
use crate::wind_field::GpuWindField;
use bytemuck::{Pod, Zeroable};
use engine_splat::types::{FootprintShape, pack_kind_footprint_mat};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct VfxGpuUniform {
    counts: [u32; 4],
    wind_origin_voxel: [f32; 4],
    wind_dims_dt: [f32; 4],
    global_dir_speed: [f32; 4],
    time_gust: [f32; 4],
}

impl Default for VfxGpuUniform {
    fn default() -> Self {
        Self {
            counts: [0, 0, 0, 0],
            wind_origin_voxel: [-12.0, -3.0, -12.0, 0.75],
            wind_dims_dt: [32.0, 16.0, 32.0, 1.0 / 60.0],
            global_dir_speed: [1.0, 0.0, 0.2, 0.8],
            time_gust: [0.0, 0.35, 0.4, 8.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct VfxGpuEmitter {
    origin_scale: [f32; 4],
    box_fade: [f32; 4],
    life_speed: [f32; 4],
    forces_a: [f32; 4],
    forces_b: [f32; 4],
    color_minr: [f32; 4],
    layout_info: [u32; 4],
    render_info: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct GpuVfxParticle {
    pos_age: [f32; 4],
    vel_life: [f32; 4],
    state_bits: [u32; 4],
    params: [f32; 4],
}

/// CPU descriptor for one GPU-simulated VFX emitter bound to a reserved tail slice of `live_splats_buf`.
#[derive(Clone, Debug)]
pub struct GpuVfxEmitterBinding {
    pub origin: [f32; 3],
    pub scale: f32,
    pub half_extents: [f32; 3],
    pub edge_fade_frac: f32,
    pub lifetime_range: [f32; 2],
    pub speed_range: [f32; 2],
    pub gravity_scale: f32,
    pub drag: f32,
    pub wind_coupling: f32,
    pub curl_strength: f32,
    pub curl_freq: f32,
    pub twinkle_min: f32,
    pub twinkle_hz: f32,
    pub base_size: f32,
    pub min_world_radius: f32,
    pub color_rgb: [f32; 3],
    pub trail_color: [u8; 3],
    pub box_wrap: bool,
    pub footprint: FootprintShape,
    pub outline_group_id: u16,
    pub material_slot: u16,
    pub splat_offset: u32,
    pub particle_count: u32,
    pub prewarm_steps: u32,
    pub seed_base: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuVfxFrameParams {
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

impl Default for GpuVfxFrameParams {
    fn default() -> Self {
        Self {
            origin_min: [-12.0, -3.0, -12.0],
            voxel_size: 0.75,
            grid_dims: [32, 16, 32],
            dt: 1.0 / 60.0,
            global_direction: [1.0, 0.0, 0.25],
            global_speed: 0.85,
            sim_time: 0.0,
            gust_strength: 0.35,
            gust_frequency: 0.4,
            gust_wavelength: 8.0,
        }
    }
}

pub struct GpuVfxSim {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    emitters_buf: wgpu::Buffer,
    particles_buf: wgpu::Buffer,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,
    bound_wind_gen: u64,

    total_particles: u32,
    emitter_count: u32,
    pending_init: bool,
    pending_prewarm_steps: u32,
    active: bool,
    dispatch_count: u64,
    structure_sig: u64,
    cached_emitters_bytes: Vec<u8>,
}

impl GpuVfxSim {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vfx_sim_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/vfx_sim.wgsl").into()),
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
            label: Some("vfx_sim_bgl"),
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
                s_entry(1, true),  // emitters
                s_entry(2, false), // particles
                s_entry(3, false), // live_splats
                s_entry(4, false), // splat_motion_delta
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vfx_sim_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vfx_sim_pipe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_vfx_sim"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vfx_sim_uniform"),
            contents: bytemuck::bytes_of(&VfxGpuUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let emitters_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vfx_sim_emitters"),
            contents: bytemuck::bytes_of(&VfxGpuEmitter {
                origin_scale: [0.0, 0.0, 0.0, 1.0],
                box_fade: [1.0, 1.0, 1.0, 0.16],
                life_speed: [4.0, 8.0, 0.1, 0.3],
                forces_a: [0.0, 0.5, 0.8, 0.4],
                forces_b: [0.8, 0.4, 1.8, 0.025],
                color_minr: [1.0, 0.9, 0.65, 0.012],
                layout_info: [0; 4],
                render_info: [0; 4],
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let particles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vfx_sim_particles"),
            contents: bytemuck::bytes_of(&GpuVfxParticle::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            emitters_buf,
            particles_buf,
            bg: None,
            bound_pool_gen: 0,
            bound_wind_gen: 0,
            total_particles: 0,
            emitter_count: 0,
            pending_init: false,
            pending_prewarm_steps: 0,
            active: false,
            dispatch_count: 0,
            structure_sig: 0,
            cached_emitters_bytes: Vec::new(),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active && self.total_particles > 0
    }

    pub fn total_particles(&self) -> u32 {
        self.total_particles
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn clear(&mut self) {
        self.total_particles = 0;
        self.emitter_count = 0;
        self.active = false;
        self.pending_init = false;
        self.pending_prewarm_steps = 0;
        self.structure_sig = 0;
        self.cached_emitters_bytes.clear();
    }

    fn build_emitter_gpu(b: &GpuVfxEmitterBinding, p_start: u32) -> VfxGpuEmitter {
        let packed_meta = pack_kind_footprint_mat(
            b.outline_group_id & 0x7FFF,
            b.footprint,
            (b.seed_base & 3) as u8,
            b.material_slot,
        )
        .to_bits();
        let packed_trail = (b.trail_color[0] as u32)
            | ((b.trail_color[1] as u32) << 8)
            | ((b.trail_color[2] as u32) << 16)
            | (1u32 << 24);
        let flags = if b.box_wrap { 1u32 } else { 0u32 };

        VfxGpuEmitter {
            origin_scale: [b.origin[0], b.origin[1], b.origin[2], b.scale.max(0.05)],
            box_fade: [
                b.half_extents[0].max(0.1),
                b.half_extents[1].max(0.1),
                b.half_extents[2].max(0.1),
                b.edge_fade_frac.clamp(0.02, 0.48),
            ],
            life_speed: [
                b.lifetime_range[0].max(0.1),
                b.lifetime_range[1].max(b.lifetime_range[0].max(0.1)),
                b.speed_range[0].max(0.0),
                b.speed_range[1].max(b.speed_range[0].max(0.0)),
            ],
            forces_a: [b.gravity_scale, b.drag, b.wind_coupling, b.curl_strength],
            forces_b: [b.curl_freq, b.twinkle_min, b.twinkle_hz, b.base_size.max(0.004)],
            color_minr: [
                b.color_rgb[0],
                b.color_rgb[1],
                b.color_rgb[2],
                b.min_world_radius.max(0.004),
            ],
            layout_info: [b.splat_offset, p_start, b.particle_count, packed_meta],
            render_info: [packed_trail, flags, 0, b.seed_base],
        }
    }

    fn compute_structure_sig(bindings: &[GpuVfxEmitterBinding]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, bindings.len() as u64);
        for b in bindings {
            mix(&mut h, b.particle_count as u64);
            mix(&mut h, b.seed_base as u64);
        }
        h
    }

    /// Update GPU emitters in place when particle counts & seeds are unchanged (preserving GPU particle state
    /// across emitter movement or CPU overlay shifts), or re-initialize + prewarm when layout changes.
    pub fn sync_emitters(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &[GpuVfxEmitterBinding],
    ) {
        if bindings.is_empty() {
            self.clear();
            return;
        }
        let sig = Self::compute_structure_sig(bindings);
        if self.active && self.structure_sig == sig {
            let mut em_gpu: Vec<VfxGpuEmitter> = Vec::with_capacity(bindings.len());
            let mut p_start = 0u32;
            for b in bindings {
                if b.particle_count == 0 {
                    continue;
                }
                em_gpu.push(Self::build_emitter_gpu(b, p_start));
                p_start += b.particle_count;
            }
            if !em_gpu.is_empty() {
                let bytes: &[u8] = bytemuck::cast_slice(&em_gpu);
                if self.cached_emitters_bytes.as_slice() != bytes {
                    self.cached_emitters_bytes.clear();
                    self.cached_emitters_bytes.extend_from_slice(bytes);
                    queue.write_buffer(&self.emitters_buf, 0, bytes);
                }
                return;
            }
        }
        self.set_emitters(device, bindings);
        self.structure_sig = sig;
    }

    pub fn set_emitters(&mut self, device: &wgpu::Device, bindings: &[GpuVfxEmitterBinding]) {
        if bindings.is_empty() {
            self.clear();
            return;
        }
        let mut em_gpu: Vec<VfxGpuEmitter> = Vec::with_capacity(bindings.len());
        let mut p_init: Vec<GpuVfxParticle> = Vec::new();
        let mut max_prewarm = 0u32;

        for b in bindings {
            if b.particle_count == 0 {
                continue;
            }
            let em_idx = em_gpu.len() as u32;
            let p_start = p_init.len() as u32;
            em_gpu.push(Self::build_emitter_gpu(b, p_start));
            for k in 0..b.particle_count {
                p_init.push(GpuVfxParticle {
                    pos_age: [0.0; 4],
                    vel_life: [0.0; 4],
                    state_bits: [
                        em_idx,
                        k.wrapping_mul(1664525).wrapping_add(1013904223),
                        k & 0xFF,
                        0,
                    ],
                    params: [b.base_size, 0.0, 0.0, 0.0],
                });
            }
            max_prewarm = max_prewarm.max(b.prewarm_steps.min(32));
        }

        if p_init.is_empty() {
            self.clear();
            return;
        }
        let em_bytes: &[u8] = bytemuck::cast_slice(&em_gpu);
        self.cached_emitters_bytes.clear();
        self.cached_emitters_bytes.extend_from_slice(em_bytes);
        self.emitters_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vfx_sim_emitters"),
            contents: em_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.particles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vfx_sim_particles"),
            contents: bytemuck::cast_slice(&p_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.total_particles = p_init.len() as u32;
        self.emitter_count = em_gpu.len() as u32;
        self.pending_init = true;
        self.pending_prewarm_steps = max_prewarm;
        self.active = true;
        self.bg = None;
    }

    fn ensure_bind_group(
        &mut self,
        device: &wgpu::Device,
        pool: &GpuSplatPool,
        wind: &GpuWindField,
    ) {
        if self.bg.is_some()
            && self.bound_pool_gen == pool.generation
            && self.bound_wind_gen == wind.view_generation()
        {
            return;
        }
        self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vfx_sim_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.emitters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pool.live_splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pool.motion_delta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(wind.current_vel_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(wind.linear_sampler()),
                },
            ],
        }));
        self.bound_pool_gen = pool.generation;
        self.bound_wind_gen = wind.view_generation();
    }

    pub fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
        wind: &GpuWindField,
        params: &GpuVfxFrameParams,
    ) {
        if !self.is_active() || !pool.is_live_allocated() {
            return;
        }
        self.ensure_bind_group(device, pool, wind);
        let wg = self.total_particles.div_ceil(64).max(1);

        // Encode all deterministic prewarm sub-steps + current frame step into the single caller
        // `encoder` via staged `copy_buffer_to_buffer` (0 extra CommandEncoders / 0 extra queue.submits!).
        if self.pending_init && self.pending_prewarm_steps > 0 {
            let steps = self.pending_prewarm_steps;
            self.pending_prewarm_steps = 0;
            self.pending_init = false;

            let mut staged: Vec<VfxGpuUniform> = Vec::with_capacity(steps as usize + 1);
            for step in 0..steps {
                staged.push(VfxGpuUniform {
                    counts: [
                        self.total_particles,
                        self.emitter_count,
                        if step == 0 { 1 } else { 0 },
                        1,
                    ],
                    wind_origin_voxel: [
                        params.origin_min[0],
                        params.origin_min[1],
                        params.origin_min[2],
                        params.voxel_size,
                    ],
                    wind_dims_dt: [
                        params.grid_dims[0] as f32,
                        params.grid_dims[1] as f32,
                        params.grid_dims[2] as f32,
                        0.08,
                    ],
                    global_dir_speed: [
                        params.global_direction[0],
                        params.global_direction[1],
                        params.global_direction[2],
                        params.global_speed,
                    ],
                    time_gust: [
                        (step as f32) * 0.08,
                        params.gust_strength,
                        params.gust_frequency,
                        params.gust_wavelength,
                    ],
                });
            }
            staged.push(VfxGpuUniform {
                counts: [self.total_particles, self.emitter_count, 0, 1],
                wind_origin_voxel: [
                    params.origin_min[0],
                    params.origin_min[1],
                    params.origin_min[2],
                    params.voxel_size,
                ],
                wind_dims_dt: [
                    params.grid_dims[0] as f32,
                    params.grid_dims[1] as f32,
                    params.grid_dims[2] as f32,
                    params.dt.clamp(1e-4, 0.1),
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
                    params.gust_wavelength,
                ],
            });

            let u_size = std::mem::size_of::<VfxGpuUniform>() as u64;
            let stage_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vfx_sim_prewarm_uniform_stage"),
                contents: bytemuck::cast_slice(&staged),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
            let bg = self.bg.as_ref().unwrap();
            for step in 0..=steps {
                encoder.copy_buffer_to_buffer(
                    &stage_buf,
                    (step as u64) * u_size,
                    &self.uniform_buf,
                    0,
                    u_size,
                );
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(if step < steps {
                        "vfx_sim_prewarm_pass"
                    } else {
                        "vfx_sim_pass"
                    }),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
            }
            self.dispatch_count = self.dispatch_count.saturating_add(1);
            return;
        }

        let u = VfxGpuUniform {
            counts: [
                self.total_particles,
                self.emitter_count,
                if self.pending_init { 1 } else { 0 },
                1,
            ],
            wind_origin_voxel: [
                params.origin_min[0],
                params.origin_min[1],
                params.origin_min[2],
                params.voxel_size,
            ],
            wind_dims_dt: [
                params.grid_dims[0] as f32,
                params.grid_dims[1] as f32,
                params.grid_dims[2] as f32,
                params.dt.clamp(1e-4, 0.1),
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
                params.gust_wavelength,
            ],
        };
        self.pending_init = false;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("vfx_sim_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.bg.as_ref().unwrap(), &[]);
        pass.dispatch_workgroups(wg, 1, 1);
        drop(pass);
        self.dispatch_count = self.dispatch_count.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use engine_splat::types::SplatGpu;

    #[test]
    fn gpu_vfx_sim_prewarm_and_zero_copy_dust_motes() {
        let Ok(gpu) = GpuContext::new_headless() else {
            eprintln!("Skipping GpuVfxSim test (no GPU adapter)");
            return;
        };
        let n = 128u32;
        let mut pool = GpuSplatPool::new(&gpu.device, n as usize);
        pool.upload_rest(&gpu.device, &gpu.queue, &vec![bytemuck::Zeroable::zeroed(); n as usize]);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);
        pool.use_live = true;

        let wind = GpuWindField::new(&gpu.device);
        let mut sim = GpuVfxSim::new(&gpu.device);
        sim.set_emitters(
            &gpu.device,
            &[GpuVfxEmitterBinding {
                origin: [0.0, 1.0, 0.0],
                scale: 1.0,
                half_extents: [2.0, 1.5, 2.0],
                edge_fade_frac: 0.15,
                lifetime_range: [4.0, 8.0],
                speed_range: [0.1, 0.3],
                gravity_scale: 0.0,
                drag: 0.5,
                wind_coupling: 0.9,
                curl_strength: 0.45,
                curl_freq: 0.8,
                twinkle_min: 0.4,
                twinkle_hz: 1.6,
                base_size: 0.025,
                min_world_radius: 0.014,
                color_rgb: [1.0, 0.88, 0.55],
                trail_color: [252, 206, 110],
                box_wrap: true,
                footprint: FootprintShape::HardDisc,
                outline_group_id: 248,
                material_slot: 0,
                splat_offset: 0,
                particle_count: n,
                prewarm_steps: 4,
                seed_base: 42,
            }],
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        sim.dispatch(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            &pool,
            &wind,
            &GpuVfxFrameParams {
                sim_time: 1.0,
                dt: 1.0 / 60.0,
                ..Default::default()
            },
        );
        let rb_s = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_vfx_splats"),
            size: (n as usize * std::mem::size_of::<SplatGpu>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_d = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_vfx_deltas"),
            size: (n as usize * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &rb_s, 0, rb_s.size());
        enc.copy_buffer_to_buffer(&pool.motion_delta_buf, 0, &rb_d, 0, rb_d.size());
        gpu.queue.submit(Some(enc.finish()));

        let s_sl = rb_s.slice(..);
        let d_sl = rb_d.slice(..);
        s_sl.map_async(wgpu::MapMode::Read, |_| {});
        d_sl.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);
        let s_raw = s_sl.get_mapped_range();
        let d_raw = d_sl.get_mapped_range();
        let splats: &[SplatGpu] = bytemuck::cast_slice(&s_raw);
        let deltas: &[[f32; 4]] = bytemuck::cast_slice(&d_raw);

        let visible = splats.iter().filter(|s| s.pos_density[3] > 0.05).count();
        let moving = deltas
            .iter()
            .filter(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > 1e-8)
            .count();
        assert!(visible >= 60, "expected >=60 visible prewarmed GPU dust motes, got {visible}");
        assert!(moving >= 60, "expected >=60 moving GPU dust motes emitting motion_delta, got {moving}");
    }
}
