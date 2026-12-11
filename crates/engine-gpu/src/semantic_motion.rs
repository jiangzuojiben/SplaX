//! Independent GPU Semantic Multi-Mode Micro-Motion Pre-Pass (`GpuSemanticMotion`).
//! Evaluates up to 16 distinct semantic motion primitives per entity (CurlCanopy, GustWave,
//! Pendulum, RadialBreath, HoverBob, AxisRotate, ClothFlutter) directly on `live_splats_buf`
//! while writing exact world-space frame deltas `(prev_wp - cur_wp, trail_color_packed)` into
//! `GpuSplatPool::motion_delta_buf` (strictly 6/8 WebGPU Core storage buffers!).

use crate::splat_pool::GpuSplatPool;
use crate::wind_field::GpuWindField;
use bytemuck::{Pod, Zeroable};
use engine_splat::components::SemanticMotionRule;
use glam::Mat4;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SemanticMotionUniformGpu {
    counts: [u32; 4],
    wind_origin_voxel: [f32; 4],
    wind_dims_dt: [f32; 4],
    global_dir_speed: [f32; 4],
    time_gust: [f32; 4],
}

impl Default for SemanticMotionUniformGpu {
    fn default() -> Self {
        Self {
            counts: [0, 0, 0, 0],
            wind_origin_voxel: [-12.0, -3.0, -12.0, 0.75],
            wind_dims_dt: [32.0, 16.0, 32.0, 1.0 / 60.0],
            global_dir_speed: [1.0, 0.0, 0.0, 1.2],
            time_gust: [0.0, 0.4, 0.45, 8.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SemanticEntityGpu {
    model: [[f32; 4]; 4],
    inv_model: [[f32; 4]; 4],
    meta: [u32; 4], // [rule_offset, rule_count, flags, seed]
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SemanticRuleGpu {
    header: [u32; 4],      // [kind, slot, trail_rgb24 | (1<<24), 0]
    motion_a: [f32; 4],    // [amplitude, frequency, wind_coupling, curl_scale]
    anchor_tilt: [f32; 4], // [anchor.x, anchor.y, anchor.z, normal_tilt]
    axis_pad: [f32; 4],    // [axis.x, axis.y, axis.z, 0.0]
}

/// CPU binding descriptor for one entity carrying `SemanticMotionComp`.
#[derive(Clone, Debug)]
pub struct SemanticMotionEntityBinding {
    pub entity_id: u64,
    pub model: Mat4,
    pub splat_start: u32,
    pub splat_count: u32,
    pub rules: Vec<SemanticMotionRule>,
}

/// Per-frame parameters for `GpuSemanticMotion::dispatch`.
#[derive(Clone, Copy, Debug)]
pub struct SemanticMotionFrameParams {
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

impl Default for SemanticMotionFrameParams {
    fn default() -> Self {
        Self {
            origin_min: [-12.0, -3.0, -12.0],
            voxel_size: 0.75,
            grid_dims: [32, 16, 32],
            dt: 1.0 / 60.0,
            global_direction: [1.0, 0.0, 0.3],
            global_speed: 1.2,
            sim_time: 0.0,
            gust_strength: 0.45,
            gust_frequency: 0.4,
            gust_wavelength: 8.0,
        }
    }
}

pub struct GpuSemanticMotion {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    bound_splats_buf: wgpu::Buffer,
    entities_buf: wgpu::Buffer,
    rules_buf: wgpu::Buffer,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,
    bound_wind_gen: u64,

    total_bound_splats: u32,
    entity_count: u32,
    active: bool,
    needs_restore: bool,
    dispatch_count: u64,
}

impl GpuSemanticMotion {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("semantic_motion_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/semantic_motion.wgsl").into(),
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
            label: Some("semantic_motion_bgl"),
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
                s_entry(3, false), // splat_motion_delta
                s_entry(4, true),  // bound_splats
                s_entry(5, true),  // entities
                s_entry(6, true),  // rules
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("semantic_motion_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("semantic_motion_pipe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_semantic_motion"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("semantic_motion_uniform"),
            contents: bytemuck::bytes_of(&SemanticMotionUniformGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bound_splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("semantic_motion_bound_splats"),
            contents: bytemuck::bytes_of(&[0u32; 2]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let entities_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("semantic_motion_entities"),
            contents: bytemuck::bytes_of(&SemanticEntityGpu {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                inv_model: Mat4::IDENTITY.to_cols_array_2d(),
                meta: [0; 4],
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let rules_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("semantic_motion_rules"),
            contents: bytemuck::bytes_of(&SemanticRuleGpu {
                header: [0; 4],
                motion_a: [0.0; 4],
                anchor_tilt: [0.0; 4],
                axis_pad: [0.0, 0.0, 1.0, 0.0],
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            bound_splats_buf,
            entities_buf,
            rules_buf,
            bg: None,
            bound_pool_gen: 0,
            bound_wind_gen: 0,
            total_bound_splats: 0,
            entity_count: 0,
            active: false,
            needs_restore: false,
            dispatch_count: 0,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active && self.total_bound_splats > 0
    }

    pub fn needs_dispatch(&self) -> bool {
        (self.active || self.needs_restore) && self.total_bound_splats > 0
    }

    pub fn bound_splat_count(&self) -> u32 {
        self.total_bound_splats
    }

    pub fn entity_count(&self) -> u32 {
        self.entity_count
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn deactivate(&mut self) {
        if self.active && self.total_bound_splats > 0 {
            self.needs_restore = true;
        }
        self.active = false;
    }

    pub fn clear(&mut self) {
        self.total_bound_splats = 0;
        self.entity_count = 0;
        self.active = false;
        self.needs_restore = false;
    }

    pub fn set_bindings(&mut self, device: &wgpu::Device, bindings: &[SemanticMotionEntityBinding]) {
        if bindings.is_empty() {
            self.clear();
            return;
        }
        let mut bound_pairs: Vec<[u32; 2]> = Vec::new();
        let mut ents_gpu: Vec<SemanticEntityGpu> = Vec::with_capacity(bindings.len());
        let mut rules_gpu: Vec<SemanticRuleGpu> = Vec::new();

        for b in bindings {
            if b.splat_count == 0 || b.rules.is_empty() {
                continue;
            }
            let eslot = ents_gpu.len() as u32;
            let rule_offset = rules_gpu.len() as u32;
            let mut rule_count = 0u32;
            for r in &b.rules {
                let packed_rgb = (r.trail_color[0] as u32)
                    | ((r.trail_color[1] as u32) << 8)
                    | ((r.trail_color[2] as u32) << 16)
                    | (1u32 << 24);
                rules_gpu.push(SemanticRuleGpu {
                    header: [r.kind as u32, (r.slot as u32) & 0xF, packed_rgb, 0],
                    motion_a: [r.amplitude, r.frequency, r.wind_coupling, r.curl_scale],
                    anchor_tilt: [
                        r.local_anchor[0],
                        r.local_anchor[1],
                        r.local_anchor[2],
                        r.normal_tilt,
                    ],
                    axis_pad: [r.axis[0], r.axis[1], r.axis[2], 0.0],
                });
                rule_count += 1;
            }
            ents_gpu.push(SemanticEntityGpu {
                model: b.model.to_cols_array_2d(),
                inv_model: b.model.inverse().to_cols_array_2d(),
                meta: [rule_offset, rule_count, 0, (b.entity_id & 0xFFFF_FFFF) as u32],
            });
            for k in 0..b.splat_count {
                bound_pairs.push([b.splat_start + k, eslot]);
            }
        }

        if bound_pairs.is_empty() || ents_gpu.is_empty() || rules_gpu.is_empty() {
            self.clear();
            return;
        }

        self.bound_splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("semantic_motion_bound_splats"),
            contents: bytemuck::cast_slice(&bound_pairs),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.entities_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("semantic_motion_entities"),
            contents: bytemuck::cast_slice(&ents_gpu),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.rules_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("semantic_motion_rules"),
            contents: bytemuck::cast_slice(&rules_gpu),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.total_bound_splats = bound_pairs.len() as u32;
        self.entity_count = ents_gpu.len() as u32;
        self.active = true;
        self.needs_restore = false;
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
            label: Some("semantic_motion_bg"),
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
                    resource: pool.motion_delta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.bound_splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.entities_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.rules_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(wind.current_vel_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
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
        params: &SemanticMotionFrameParams,
    ) {
        if !self.needs_dispatch() || !pool.is_live_allocated() {
            return;
        }
        self.ensure_bind_group(device, pool, wind);
        let active_flag = if self.active { 1u32 } else { 0u32 };
        let u = SemanticMotionUniformGpu {
            counts: [self.total_bound_splats, self.entity_count, active_flag, 0],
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
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let wg = self.total_bound_splats.div_ceil(64).max(1);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("semantic_motion_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.bg.as_ref().unwrap(), &[]);
        pass.dispatch_workgroups(wg, 1, 1);
        drop(pass);

        self.dispatch_count = self.dispatch_count.saturating_add(1);
        if !self.active {
            self.needs_restore = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use engine_core::render_settings::{SemanticMotionKind, encode_semantic_motion_slot};
    use engine_splat::types::{
        AnimMode, FootprintShape, SplatGpu, covariance_from_basis, tangent_basis,
    };
    use glam::Vec3;

    fn make_sem_splat(pos: Vec3, slot: u8, weight: f32) -> SplatGpu {
        let n = Vec3::Z;
        let (t1, t2) = tangent_basis(n);
        let cov = covariance_from_basis(t1, t2, n, 0.08, 0.08, 0.02);
        let mut s = SplatGpu::new(
            pos,
            1.0,
            cov,
            [200, 200, 200],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            n,
            AnimMode::Static,
            0.25,
            1.0,
            weight,
        );
        if slot > 0 {
            let bits = (s.anim_extra[3].to_bits() & 0x00FF_FFFF)
                | ((encode_semantic_motion_slot(slot) as u32) << 24);
            s.anim_extra[3] = f32::from_bits(bits);
        }
        s
    }

    #[test]
    fn semantic_motion_multi_primitive_and_velocity_delta() {
        let Ok(gpu) = GpuContext::new_headless() else {
            eprintln!("Skipping GpuSemanticMotion test (no GPU adapter)");
            return;
        };
        let splats = vec![
            make_sem_splat(Vec3::new(0.0, 0.0, 0.0), 0, 1.0), // 0: rigid static
            make_sem_splat(Vec3::new(1.0, 0.5, 0.0), 1, 1.0), // 1: CurlCanopy
            make_sem_splat(Vec3::new(0.0, -0.5, 0.0), 2, 1.0), // 2: Pendulum (anchor 0,0,0)
            make_sem_splat(Vec3::new(0.5, 0.0, 0.0), 3, 1.0), // 3: AxisRotate around Z
            make_sem_splat(Vec3::new(0.0, 1.0, 0.0), 4, 1.0), // 4: HoverBob
        ];
        let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);
        pool.use_live = true;

        let wind = GpuWindField::new(&gpu.device);
        let mut sem = GpuSemanticMotion::new(&gpu.device);
        let mut r_pend = SemanticMotionRule::preset_for(2, "Pear", SemanticMotionKind::Pendulum);
        r_pend.local_anchor = [0.0, 0.0, 0.0];
        let mut r_rot = SemanticMotionRule::preset_for(3, "ClockHand", SemanticMotionKind::AxisRotate);
        r_rot.amplitude = 1.5;
        r_rot.local_anchor = [0.0, 0.0, 0.0];
        r_rot.axis = [0.0, 0.0, 1.0];

        sem.set_bindings(
            &gpu.device,
            &[SemanticMotionEntityBinding {
                entity_id: 1,
                model: Mat4::IDENTITY,
                splat_start: 0,
                splat_count: splats.len() as u32,
                rules: vec![
                    SemanticMotionRule::preset_for(1, "Canopy", SemanticMotionKind::CurlCanopy),
                    r_pend,
                    r_rot,
                    SemanticMotionRule::preset_for(4, "Halo", SemanticMotionKind::HoverBob),
                ],
            }],
        );

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let params = SemanticMotionFrameParams {
            sim_time: 1.0,
            dt: 1.0 / 60.0,
            ..Default::default()
        };
        sem.dispatch(&gpu.device, &gpu.queue, &mut enc, &pool, &wind, &params);

        let rb_splats = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_sem_splats"),
            size: (splats.len() * std::mem::size_of::<SplatGpu>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_deltas = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_sem_deltas"),
            size: (splats.len() * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &rb_splats, 0, rb_splats.size());
        enc.copy_buffer_to_buffer(&pool.motion_delta_buf, 0, &rb_deltas, 0, rb_deltas.size());
        gpu.queue.submit(Some(enc.finish()));

        let s_slice = rb_splats.slice(..);
        let d_slice = rb_deltas.slice(..);
        s_slice.map_async(wgpu::MapMode::Read, |_| {});
        d_slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);
        let s_raw = s_slice.get_mapped_range();
        let d_raw = d_slice.get_mapped_range();
        let out_splats: &[SplatGpu] = bytemuck::cast_slice(&s_raw);
        let out_deltas: &[[f32; 4]] = bytemuck::cast_slice(&d_raw);

        // 0: Static stays strictly at rest
        assert!((out_splats[0].position() - Vec3::ZERO).length() < 1e-5);
        assert!(Vec3::new(out_deltas[0][0], out_deltas[0][1], out_deltas[0][2]).length() < 1e-5);

        // 1..4: Each semantic primitive moves and emits non-zero world motion delta!
        for i in 1..5 {
            let moved = (out_splats[i].position() - splats[i].position()).length();
            let dlen = Vec3::new(out_deltas[i][0], out_deltas[i][1], out_deltas[i][2]).length();
            assert!(moved > 1e-3, "splat {i} should move under semantic motion (moved={moved})");
            assert!(dlen > 1e-5, "splat {i} should emit non-zero motion_delta (dlen={dlen})");
        }
        // 3: AxisRotate preserves exact radius 0.5 around Z anchor!
        let r3 = out_splats[3].position().length();
        assert!((r3 - 0.5).abs() < 1e-3, "AxisRotate must preserve orbit radius 0.5, got {r3}");
    }
}
