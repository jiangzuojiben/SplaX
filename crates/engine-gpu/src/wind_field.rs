use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const MAX_GPU_WIND_MOTORS: usize = 64;
pub const MAX_GPU_WIND_OBSTACLES: usize = 32;

/// 128-byte uniform block for `wind_sim.wgsl` (8 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WindSimUniformGpu {
    pub origin_voxel: [f32; 4],
    pub dims_motors: [u32; 4],
    pub scroll_obs: [i32; 4],
    pub global_dir_speed: [f32; 4],
    pub gust_params: [f32; 4],
    pub turb_sim: [f32; 4],
    pub guiding_pos_weight: [f32; 4],
    pub fluid_params: [f32; 4],
}

impl Default for WindSimUniformGpu {
    fn default() -> Self {
        Self {
            origin_voxel: [-12.0, -3.0, -12.0, 0.75],
            dims_motors: [32, 16, 32, 0],
            scroll_obs: [0, 0, 0, 0],
            global_dir_speed: [1.0, 0.0, 0.0, 4.5],
            gust_params: [2.2, 0.55, 9.0, 0.0],
            turb_sim: [1.1, 0.45, 1.0 / 60.0, 0.965],
            guiding_pos_weight: [0.0, 0.0, 0.0, 0.0],
            fluid_params: [1.0, 1.6, 0.0, 0.0],
        }
    }
}

/// 80-byte GPU wind motor descriptor (5 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct WindMotorGpu {
    pub pos_strength: [f32; 4],
    pub dir_falloff: [f32; 4],
    pub shape_turb: [f32; 4],
    pub vel_inward: [f32; 4],
    pub extra_meta: [f32; 4],
}

impl WindMotorGpu {
    #[inline]
    pub fn pack_kind_shape(kind: u32, shape: u32) -> f32 {
        f32::from_bits((kind & 0xFF) | ((shape & 0xFF) << 8))
    }
}

/// 48-byte GPU obstacle SDF descriptor for wind flow deflection around buildings/walls.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct WindObstacleGpu {
    pub pos_shape: [f32; 4],
    pub extents_pad: [f32; 4],
    pub vel_pad: [f32; 4],
}

/// Step parameters submitted by `EngineHost` each frame to advance `GpuWindField`.
#[derive(Clone, Debug)]
pub struct GpuWindStepInput {
    pub grid_dims: [u32; 3],
    pub origin_min: [f32; 3],
    pub voxel_size: f32,
    pub scroll_delta: [i32; 3],
    pub global_direction: [f32; 3],
    pub global_speed: f32,
    pub gust_strength: f32,
    pub gust_frequency: f32,
    pub gust_wavelength: f32,
    pub sim_time: f32,
    pub turbulence_strength: f32,
    pub turbulence_scale: f32,
    pub dt: f32,
    pub dissipation: f32,
    pub guiding_target: Option<[f32; 3]>,
    pub guiding_weight: f32,
    pub advection_rate: f32,
    pub vorticity: f32,
    pub jacobi_iterations: u32,
    pub analytical_only: bool,
}

/// Real-Time God-of-War 3D GPU Wind Field Solver (`32x16x32` `Rgba16Float` ping-pong volume).
/// Strictly uses 2/8 storage buffers, outputting a hardware-filterable 3D velocity+turbulence texture
/// shared by `GpuWindFoliage` and `MpmSolver` with zero storage-buffer overhead on downstream passes.
pub struct GpuWindField {
    dims: [u32; 3],
    bgl: wgpu::BindGroupLayout,
    clear_pipe: wgpu::ComputePipeline,
    analytical_pipe: wgpu::ComputePipeline,
    scroll_inject_pipe: wgpu::ComputePipeline,
    divergence_pipe: wgpu::ComputePipeline,
    jacobi_pipe: wgpu::ComputePipeline,
    project_advect_pipe: wgpu::ComputePipeline,

    uniform_buf: wgpu::Buffer,
    motors_buf: wgpu::Buffer,
    obstacles_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,

    vel_a: wgpu::Texture,
    vel_a_view: wgpu::TextureView,
    vel_b: wgpu::Texture,
    vel_b_view: wgpu::TextureView,
    aux_a: wgpu::Texture,
    aux_a_view: wgpu::TextureView,
    aux_b: wgpu::Texture,
    aux_b_view: wgpu::TextureView,

    /// 1x1x1 zero-velocity 3D fallback texture bound when wind is inactive.
    _fallback_zero_tex: wgpu::Texture,
    fallback_zero_view: wgpu::TextureView,

    /// Cached `[vel_idx][aux_idx]` bind groups (4 combinations) for zero-allocation per-frame stepping.
    bgs: [[wgpu::BindGroup; 2]; 2],
    cur_vel_idx: usize,
    cur_aux_idx: usize,
    initialized: bool,
    active: bool,
    dispatch_count: u64,
    volume_generation: u64,
    /// Last uploaded raw bytes for motors/obstacles to skip redundant `queue.write_buffer` calls.
    cached_motors_bytes: Vec<u8>,
    cached_obstacles_bytes: Vec<u8>,
}

fn create_wind_3d_tex(
    device: &wgpu::Device,
    label: &str,
    dims: [u32; 3],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: dims[0].max(1),
            height: dims[1].max(1),
            depth_or_array_layers: dims[2].max(1),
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

fn build_wind_bgs(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    motors_buf: &wgpu::Buffer,
    obstacles_buf: &wgpu::Buffer,
    linear_sampler: &wgpu::Sampler,
    vel_views: [&wgpu::TextureView; 2],
    aux_views: [&wgpu::TextureView; 2],
) -> [[wgpu::BindGroup; 2]; 2] {
    let make = |vi: usize, ai: usize| {
        let vo = 1 - vi;
        let ao = 1 - ai;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wind_sim_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: motors_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: obstacles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(vel_views[vi]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(aux_views[ai]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(vel_views[vo]),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(aux_views[ao]),
                },
            ],
        })
    };
    [[make(0, 0), make(0, 1)], [make(1, 0), make(1, 1)]]
}

impl GpuWindField {
    pub fn new(device: &wgpu::Device) -> Self {
        let dims = [32, 16, 32];
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wind_sim_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/wind_sim.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wind_sim_bgl"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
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
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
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

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wind_sim_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let clear_pipe = make_pipe("cs_wind_clear");
        let analytical_pipe = make_pipe("cs_wind_analytical_bake");
        let scroll_inject_pipe = make_pipe("cs_wind_scroll_inject");
        let divergence_pipe = make_pipe("cs_wind_divergence");
        let jacobi_pipe = make_pipe("cs_wind_jacobi");
        let project_advect_pipe = make_pipe("cs_wind_project_advect");

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_sim_uniform_buf"),
            contents: bytemuck::bytes_of(&WindSimUniformGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let motors_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_sim_motors_buf"),
            contents: bytemuck::cast_slice(&[WindMotorGpu::default(); MAX_GPU_WIND_MOTORS]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let obstacles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind_sim_obstacles_buf"),
            contents: bytemuck::cast_slice(&[WindObstacleGpu::default(); MAX_GPU_WIND_OBSTACLES]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wind_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let (vel_a, vel_a_view) = create_wind_3d_tex(device, "wind_vel_a", dims);
        let (vel_b, vel_b_view) = create_wind_3d_tex(device, "wind_vel_b", dims);
        let (aux_a, aux_a_view) = create_wind_3d_tex(device, "wind_aux_a", dims);
        let (aux_b, aux_b_view) = create_wind_3d_tex(device, "wind_aux_b", dims);
        let (fallback_zero_tex, fallback_zero_view) =
            create_wind_3d_tex(device, "wind_fallback_zero", [1, 1, 1]);

        let bgs = build_wind_bgs(
            device,
            &bgl,
            &uniform_buf,
            &motors_buf,
            &obstacles_buf,
            &linear_sampler,
            [&vel_a_view, &vel_b_view],
            [&aux_a_view, &aux_b_view],
        );

        Self {
            dims,
            bgl,
            clear_pipe,
            analytical_pipe,
            scroll_inject_pipe,
            divergence_pipe,
            jacobi_pipe,
            project_advect_pipe,
            uniform_buf,
            motors_buf,
            obstacles_buf,
            linear_sampler,
            vel_a,
            vel_a_view,
            vel_b,
            vel_b_view,
            aux_a,
            aux_a_view,
            aux_b,
            aux_b_view,
            _fallback_zero_tex: fallback_zero_tex,
            fallback_zero_view,
            bgs,
            cur_vel_idx: 0,
            cur_aux_idx: 0,
            initialized: false,
            active: false,
            dispatch_count: 0,
            volume_generation: 1,
            cached_motors_bytes: Vec::new(),
            cached_obstacles_bytes: Vec::new(),
        }
    }

    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    /// Monotonically incremented whenever the underlying 3D textures or active output view index change.
    pub fn view_generation(&self) -> u64 {
        self.volume_generation
    }

    pub fn linear_sampler(&self) -> &wgpu::Sampler {
        &self.linear_sampler
    }

    /// Active 3D wind velocity+turbulence texture view (`fallback_zero_view` when inactive).
    pub fn current_vel_view(&self) -> &wgpu::TextureView {
        if !self.active {
            return &self.fallback_zero_view;
        }
        if self.cur_vel_idx == 0 {
            &self.vel_a_view
        } else {
            &self.vel_b_view
        }
    }

    pub fn current_vel_texture(&self) -> &wgpu::Texture {
        if self.cur_vel_idx == 0 {
            &self.vel_a
        } else {
            &self.vel_b
        }
    }

    pub fn reset(&mut self) {
        self.initialized = false;
        self.active = false;
        self.cur_vel_idx = 0;
        self.cur_aux_idx = 0;
        self.volume_generation = self.volume_generation.wrapping_add(1);
    }

    fn ensure_dims(&mut self, device: &wgpu::Device, target_dims: [u32; 3]) {
        let clamped = [
            target_dims[0].clamp(8, 64),
            target_dims[1].clamp(8, 32),
            target_dims[2].clamp(8, 64),
        ];
        if clamped == self.dims {
            return;
        }
        self.dims = clamped;
        let (vel_a, vel_a_view) = create_wind_3d_tex(device, "wind_vel_a", clamped);
        let (vel_b, vel_b_view) = create_wind_3d_tex(device, "wind_vel_b", clamped);
        let (aux_a, aux_a_view) = create_wind_3d_tex(device, "wind_aux_a", clamped);
        let (aux_b, aux_b_view) = create_wind_3d_tex(device, "wind_aux_b", clamped);
        self.bgs = build_wind_bgs(
            device,
            &self.bgl,
            &self.uniform_buf,
            &self.motors_buf,
            &self.obstacles_buf,
            &self.linear_sampler,
            [&vel_a_view, &vel_b_view],
            [&aux_a_view, &aux_b_view],
        );
        self.vel_a = vel_a;
        self.vel_a_view = vel_a_view;
        self.vel_b = vel_b;
        self.vel_b_view = vel_b_view;
        self.aux_a = aux_a;
        self.aux_a_view = aux_a_view;
        self.aux_b = aux_b;
        self.aux_b_view = aux_b_view;
        self.cur_vel_idx = 0;
        self.cur_aux_idx = 0;
        self.initialized = false;
        self.volume_generation = self.volume_generation.wrapping_add(1);
    }

    /// Encode one full GPU 3D wind step into `encoder`.
    pub fn encode_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &GpuWindStepInput,
        motors: &[WindMotorGpu],
        obstacles: &[WindObstacleGpu],
    ) {
        self.ensure_dims(device, input.grid_dims);
        let mcount = motors.len().min(MAX_GPU_WIND_MOTORS);
        let ocount = obstacles.len().min(MAX_GPU_WIND_OBSTACLES);

        if mcount > 0 {
            let bytes: &[u8] = bytemuck::cast_slice(&motors[..mcount]);
            let unchanged = self.cached_motors_bytes.len() >= bytes.len()
                && &self.cached_motors_bytes[..bytes.len()] == bytes;
            if !unchanged {
                if self.cached_motors_bytes.len() < bytes.len() {
                    self.cached_motors_bytes.resize(bytes.len(), 0);
                }
                self.cached_motors_bytes[..bytes.len()].copy_from_slice(bytes);
                queue.write_buffer(&self.motors_buf, 0, bytes);
            }
        }

        if ocount > 0 {
            let bytes: &[u8] = bytemuck::cast_slice(&obstacles[..ocount]);
            let unchanged = self.cached_obstacles_bytes.len() >= bytes.len()
                && &self.cached_obstacles_bytes[..bytes.len()] == bytes;
            if !unchanged {
                if self.cached_obstacles_bytes.len() < bytes.len() {
                    self.cached_obstacles_bytes.resize(bytes.len(), 0);
                }
                self.cached_obstacles_bytes[..bytes.len()].copy_from_slice(bytes);
                queue.write_buffer(&self.obstacles_buf, 0, bytes);
            }
        }

        let (gt, gw) = match input.guiding_target {
            Some(p) => (p, input.guiding_weight.clamp(0.0, 1.0)),
            None => ([0.0; 3], 0.0),
        };
        let uniform = WindSimUniformGpu {
            origin_voxel: [
                input.origin_min[0],
                input.origin_min[1],
                input.origin_min[2],
                input.voxel_size.max(0.1),
            ],
            dims_motors: [self.dims[0], self.dims[1], self.dims[2], mcount as u32],
            scroll_obs: [
                input.scroll_delta[0],
                input.scroll_delta[1],
                input.scroll_delta[2],
                ocount as i32,
            ],
            global_dir_speed: [
                input.global_direction[0],
                input.global_direction[1],
                input.global_direction[2],
                input.global_speed,
            ],
            gust_params: [
                input.gust_strength,
                input.gust_frequency,
                input.gust_wavelength.max(1.0),
                input.sim_time,
            ],
            turb_sim: [
                input.turbulence_strength,
                input.turbulence_scale,
                input.dt.clamp(0.002, 0.06),
                input.dissipation.clamp(0.80, 0.999),
            ],
            guiding_pos_weight: [gt[0], gt[1], gt[2], gw],
            fluid_params: [
                input.advection_rate.clamp(0.0, 3.0),
                input.vorticity.clamp(0.0, 8.0),
                if self.initialized { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        let wg_x = self.dims[0].div_ceil(4);
        let wg_y = self.dims[1].div_ceil(4);
        let wg_z = self.dims[2].div_ceil(4);

        let prev_vel_idx = self.cur_vel_idx;

        if !self.initialized {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wind_clear_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipe);
            pass.set_bind_group(0, &self.bgs[self.cur_vel_idx][self.cur_aux_idx], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            drop(pass);
            self.cur_vel_idx = 1 - self.cur_vel_idx;
            self.cur_aux_idx = 1 - self.cur_aux_idx;
        }

        if input.analytical_only {
            // `cs_wind_analytical_bake` never reads `vel_in`; write directly into `vel_views[cur_vel_idx]`
            // via `bgs[1 - cur_vel_idx][cur_aux_idx]` so `cur_vel_idx` and `volume_generation` stay stable!
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wind_analytical_bake_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.analytical_pipe);
            pass.set_bind_group(0, &self.bgs[1 - self.cur_vel_idx][self.cur_aux_idx], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            drop(pass);
            self.cur_aux_idx = 1 - self.cur_aux_idx;
        } else {
            // 1. Scroll + Global Wind Relax + Wind Motors + Obstacle Deflection
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wind_scroll_inject_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.scroll_inject_pipe);
                pass.set_bind_group(0, &self.bgs[self.cur_vel_idx][self.cur_aux_idx], &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
            self.cur_vel_idx = 1 - self.cur_vel_idx;
            self.cur_aux_idx = 1 - self.cur_aux_idx;

            // 2. Divergence + Jacobi Pressure Projection (only writes `aux_out`, never flips `cur_vel_idx`!)
            let j_iters = input.jacobi_iterations.min(12);
            if j_iters > 0 {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("wind_divergence_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.divergence_pipe);
                    pass.set_bind_group(0, &self.bgs[self.cur_vel_idx][self.cur_aux_idx], &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                }
                self.cur_aux_idx = 1 - self.cur_aux_idx;

                for _ in 0..j_iters {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("wind_jacobi_pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.jacobi_pipe);
                        pass.set_bind_group(0, &self.bgs[self.cur_vel_idx][self.cur_aux_idx], &[]);
                        pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                    }
                    self.cur_aux_idx = 1 - self.cur_aux_idx;
                }
            }

            // 3. Pressure Gradient Projection + Vorticity Confinement + Semi-Lagrangian Advection
            // Even second flip of `cur_vel_idx` keeps output texture view stable across frames!
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wind_project_advect_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.project_advect_pipe);
                pass.set_bind_group(0, &self.bgs[self.cur_vel_idx][self.cur_aux_idx], &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
            self.cur_vel_idx = 1 - self.cur_vel_idx;
        }

        self.initialized = true;
        if !self.active || prev_vel_idx != self.cur_vel_idx {
            self.active = true;
            self.volume_generation = self.volume_generation.wrapping_add(1);
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_wind_structs_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<WindSimUniformGpu>(), 128);
        assert_eq!(std::mem::size_of::<WindMotorGpu>(), 80);
        assert_eq!(std::mem::size_of::<WindObstacleGpu>(), 48);
    }

    #[test]
    fn headless_gpu_wind_field_runs_vortex_and_has_zero_nan() {
        let Ok(ctx) = crate::context::GpuContext::new_headless() else {
            return;
        };
        let mut wind = GpuWindField::new(&ctx.device);
        let motor = WindMotorGpu {
            pos_strength: [0.0, 2.0, 0.0, 18.0],
            dir_falloff: [0.0, 1.0, 0.0, 1.2],
            shape_turb: [4.5, 4.0, 0.0, 1.5],
            vel_inward: [0.0, 0.0, 0.0, 0.25],
            extra_meta: [0.35, 0.0, 0.0, WindMotorGpu::pack_kind_shape(2, 2)],
        };
        let obs = WindObstacleGpu {
            pos_shape: [2.5, 1.0, 0.0, 1.0], // Sphere
            extents_pad: [1.0, 0.0, 0.0, 0.0],
            vel_pad: [0.0; 4],
        };

        for step in 0..12 {
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("test_wind_enc"),
                });
            wind.encode_step(
                &ctx.device,
                &ctx.queue,
                &mut enc,
                &GpuWindStepInput {
                    grid_dims: [32, 16, 32],
                    origin_min: [-12.0, -2.0, -12.0],
                    voxel_size: 0.75,
                    scroll_delta: [0, 0, 0],
                    global_direction: [1.0, 0.0, 0.0],
                    global_speed: 3.5,
                    gust_strength: 1.5,
                    gust_frequency: 0.5,
                    gust_wavelength: 8.0,
                    sim_time: step as f32 / 60.0,
                    turbulence_strength: 0.8,
                    turbulence_scale: 0.4,
                    dt: 1.0 / 60.0,
                    dissipation: 0.96,
                    guiding_target: None,
                    guiding_weight: 0.0,
                    advection_rate: 1.0,
                    vorticity: 1.8,
                    jacobi_iterations: 4,
                    analytical_only: false,
                },
                &[motor],
                &[obs],
            );
            ctx.queue.submit(Some(enc.finish()));
        }
        assert!(wind.is_active());
        assert_eq!(wind.dispatch_count(), 12);

        // Read back the 32x16x32 Rgba16Float texture to verify zero NaNs & non-zero wind energy
        let bytes_per_row = 32 * 8; // 256 bytes (already 256-byte aligned!)
        let total_bytes = (bytes_per_row * 16 * 32) as u64;
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wind_readback"),
            size: total_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wind_copy_enc"),
            });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: wind.current_vel_texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(16),
                },
            },
            wgpu::Extent3d {
                width: 32,
                height: 16,
                depth_or_array_layers: 32,
            },
        );
        ctx.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device.poll(wgpu::Maintain::Wait);
        let raw = slice.get_mapped_range();
        let halfs: &[u16] = bytemuck::cast_slice(&raw);
        let mut nan_count = 0usize;
        let mut max_abs = 0.0f32;
        for &h in halfs {
            // Decode IEEE-754 binary16
            let exp = (h >> 10) & 0x1F;
            let mant = h & 0x3FF;
            if exp == 31 && mant != 0 {
                nan_count += 1;
            } else if exp != 0 && exp != 31 {
                let val = (1.0 + mant as f32 / 1024.0) * 2.0f32.powi(exp as i32 - 15);
                if val > max_abs {
                    max_abs = val;
                }
            }
        }
        assert_eq!(nan_count, 0, "GPU wind 3D texture must contain zero NaNs");
        assert!(max_abs > 1.5, "GPU wind 3D texture should contain active wind velocity, max={max_abs}");
    }
}
