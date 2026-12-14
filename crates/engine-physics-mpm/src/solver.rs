use crate::builder::{
    FluidEmitterGpu, FluidImpulseGpu, ForceFieldGpu, MAX_COLLIDERS, MAX_FLUID_EMITTERS,
    MAX_FLUID_IMPULSES, MAX_FORCE_FIELDS, MpmSimPayload, MpmTerrainField, SdfColliderGpu,
};
use bytemuck::{Pod, Zeroable};
use engine_gpu::splat_pool::GpuSplatPool;
use engine_gpu::wind_field::GpuWindField;
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

const GRID_RES: u32 = 64;
const GRID_TOTAL: u32 = GRID_RES * GRID_RES * GRID_RES;

/// Parameters binding a live `GpuWindField` 3D velocity texture into `MpmSolver`.
#[derive(Copy, Clone, Debug)]
pub struct MpmWindParams {
    pub origin_min: [f32; 3],
    pub voxel_size: f32,
    pub grid_dims: [u32; 3],
    pub drag_strength: f32,
    pub global_direction: [f32; 3],
    pub global_speed: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct MpmUniform {
    domain_min_dx: [f32; 4],
    step_params: [f32; 4],
    gravity_floor: [f32; 4],
    impulse_pos_rad: [f32; 4],
    impulse_vec_debug: [f32; 4],
    counts: [u32; 4],
    counts2: [u32; 4],
    terrain_bounds: [f32; 4],
    terrain_dims_params: [f32; 4],
    terrain_water_flow: [f32; 4],
    wind_origin_voxel: [f32; 4],
    wind_dims_drag: [f32; 4],
    wind_global_dir_spd: [f32; 4],
    fields: [ForceFieldGpu; MAX_FORCE_FIELDS],
    colliders: [SdfColliderGpu; MAX_COLLIDERS],
    fluid_emitters: [FluidEmitterGpu; MAX_FLUID_EMITTERS],
    fluid_impulses: [FluidImpulseGpu; MAX_FLUID_IMPULSES],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct RigidUniform {
    dt: f32,
    sim_time: f32,
    num_particles: u32,
    num_bodies: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ClothUniform {
    dt: f32,
    num_sheets: u32,
    total_cloth_verts: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SyncUniform {
    num_particles: u32,
    num_cloth_sheets: u32,
    debug_mode: u32,
    pad: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MpmStats {
    pub particle_count: u32,
    pub rigid_body_count: u32,
    pub cloth_sheet_count: u32,
    pub force_field_count: u32,
    pub collider_count: u32,
    pub nan_count: u32,
    pub avg_speed: f32,
    pub max_speed: f32,
    pub min_y: f32,
    pub max_y: f32,
}

/// Unified 6-Material WGSL MLS-MPM GPU Physics Solver.
/// Runs zero-copy against `GpuSplatPool::live_splats_buf`.
pub struct MpmSolver {
    pub gravity: [f32; 3],
    pub damping: f32,
    pub substeps_per_tick: u32,
    pub domain_min: [f32; 3],
    pub domain_size: f32,
    pub floor_y: f32,

    num_particles: u32,
    num_rigid_bodies: u32,
    num_cloth_sheets: u32,
    total_cloth_verts: u32,
    force_fields: [ForceFieldGpu; MAX_FORCE_FIELDS],
    num_force_fields: u32,
    colliders: [SdfColliderGpu; MAX_COLLIDERS],
    base_collider_count: u32,
    num_colliders: u32,
    fluid_emitters: [FluidEmitterGpu; MAX_FLUID_EMITTERS],
    num_fluid_emitters: u32,
    pending_impulse: Option<([f32; 3], [f32; 3], f32)>,
    pending_fluid_impulses: Vec<([f32; 3], [f32; 3], f32)>,

    // Cached CPU rest-state for instant reset on Enter Play
    rest_data: Option<MpmSimPayload>,

    // Uniform buffers
    mpm_uniform_buf: wgpu::Buffer,
    rigid_uniform_buf: wgpu::Buffer,
    cloth_uniform_buf: wgpu::Buffer,
    sync_uniform_buf: wgpu::Buffer,

    // Grid buffers (persistent 8MB total for 64^3)
    grid_atomic_buf: wgpu::Buffer,
    grid_vel_buf: wgpu::Buffer,

    // Particle / Rigid / Cloth storage buffers
    pos_mass_buf: wgpu::Buffer,
    vel_jp_buf: wgpu::Buffer,
    deform_f_buf: wgpu::Buffer,
    affine_c_buf: wgpu::Buffer,
    rest_cov_buf: wgpu::Buffer,
    rot_norm_buf: wgpu::Buffer,
    rigid_rest_offset_buf: wgpu::Buffer,
    rigid_bodies_buf: wgpu::Buffer,
    rigid_accum_buf: wgpu::Buffer,
    cloth_sheets_buf: wgpu::Buffer,
    cloth_corr_buf: wgpu::Buffer,
    cloth_tear_buf: wgpu::Buffer,

    // Zero-storage-buffer terrain height+normal & river flow textures (`Rgba32Float`)
    terrain_height_tex: wgpu::Texture,
    terrain_height_view: wgpu::TextureView,
    terrain_flow_tex: wgpu::Texture,
    terrain_flow_view: wgpu::TextureView,
    terrain_tex_dims: (u32, u32),
    terrain_bounds: [f32; 4],
    terrain_dims_params: [f32; 4],
    terrain_water_flow: [f32; 4],

    // Zero-storage-buffer 3D Wind Field texture & sampler (`Rgba16Float`)
    _fallback_wind_tex: wgpu::Texture,
    fallback_wind_view: wgpu::TextureView,
    wind_sampler: wgpu::Sampler,
    wind_origin_voxel: [f32; 4],
    wind_dims_drag: [f32; 4],
    wind_global_dir_spd: [f32; 4],
    bound_wind_gen: u64,

    // Pipelines & layouts
    sim_bgl: wgpu::BindGroupLayout,
    clear_pipe: wgpu::ComputePipeline,
    p2g_pipe: wgpu::ComputePipeline,
    grid_pipe: wgpu::ComputePipeline,
    g2p_pipe: wgpu::ComputePipeline,
    sim_bg: Option<wgpu::BindGroup>,

    rigid_bgl: wgpu::BindGroupLayout,
    rigid_clear_pipe: wgpu::ComputePipeline,
    rigid_accum_com_pipe: wgpu::ComputePipeline,
    rigid_update_com_pipe: wgpu::ComputePipeline,
    rigid_accum_cov_pipe: wgpu::ComputePipeline,
    rigid_solve_rot_pipe: wgpu::ComputePipeline,
    rigid_project_pipe: wgpu::ComputePipeline,
    rigid_bg: Option<wgpu::BindGroup>,

    cloth_bgl: wgpu::BindGroupLayout,
    cloth_gather_pipe: wgpu::ComputePipeline,
    cloth_apply_pipe: wgpu::ComputePipeline,
    cloth_bg: Option<wgpu::BindGroup>,

    sync_bgl: wgpu::BindGroupLayout,
    sync_pipe: wgpu::ComputePipeline,
    sync_bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,
    grid_needs_clear: bool,
    splats_synced: bool,
    last_sync_debug_mode: u32,
}

impl MpmSolver {
    pub fn new(device: &wgpu::Device) -> Self {
        let sim_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mpm_sim_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/mpm_sim.wgsl").into()),
        });
        let rigid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mpm_rigid_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/mpm_rigid.wgsl").into()),
        });
        let cloth_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mpm_cloth_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/mpm_cloth.wgsl").into()),
        });
        let sync_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mpm_sync_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/mpm_sync.wgsl").into()),
        });

        let sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mpm_sim_bgl"),
            entries: &[
                u_entry(0),
                s_entry(1, false),
                s_entry(2, false),
                s_entry(3, false),
                s_entry(4, false),
                s_entry(5, false),
                s_entry(6, false),
                s_entry(7, false),
                s_entry(8, false),
                t2d_entry(9),
                t2d_entry(10),
                t3d_entry(11),
                sampler_entry(12),
            ],
        });
        let sim_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mpm_sim_layout"),
            bind_group_layouts: &[&sim_bgl],
            push_constant_ranges: &[],
        });
        let make_c = |shader: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, ep: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(layout),
                module: shader,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let clear_pipe = make_c(&sim_shader, &sim_layout, "cs_clear_grid");
        let p2g_pipe = make_c(&sim_shader, &sim_layout, "cs_p2g");
        let grid_pipe = make_c(&sim_shader, &sim_layout, "cs_grid_update");
        let g2p_pipe = make_c(&sim_shader, &sim_layout, "cs_g2p");

        let rigid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mpm_rigid_bgl"),
            entries: &[
                u_entry(0),
                s_entry(1, false),
                s_entry(2, false),
                s_entry(3, false),
                s_entry(4, false),
                s_entry(5, true),
                s_entry(6, false),
                s_entry(7, false),
            ],
        });
        let rigid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mpm_rigid_layout"),
            bind_group_layouts: &[&rigid_bgl],
            push_constant_ranges: &[],
        });
        let rigid_clear_pipe = make_c(&rigid_shader, &rigid_layout, "cs_rigid_clear");
        let rigid_accum_com_pipe = make_c(&rigid_shader, &rigid_layout, "cs_rigid_accum_com");
        let rigid_update_com_pipe = make_c(&rigid_shader, &rigid_layout, "cs_rigid_update_com");
        let rigid_accum_cov_pipe = make_c(&rigid_shader, &rigid_layout, "cs_rigid_accum_cov");
        let rigid_solve_rot_pipe = make_c(&rigid_shader, &rigid_layout, "cs_rigid_solve_rot");
        let rigid_project_pipe = make_c(&rigid_shader, &rigid_layout, "cs_rigid_project");

        let cloth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mpm_cloth_bgl"),
            entries: &[
                u_entry(0),
                s_entry(1, false),
                s_entry(2, false),
                s_entry(3, true),
                s_entry(4, true),
                s_entry(5, false),
                s_entry(6, false),
            ],
        });
        let cloth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mpm_cloth_layout"),
            bind_group_layouts: &[&cloth_bgl],
            push_constant_ranges: &[],
        });
        let cloth_gather_pipe = make_c(&cloth_shader, &cloth_layout, "cs_cloth_jacobi_gather");
        let cloth_apply_pipe = make_c(&cloth_shader, &cloth_layout, "cs_cloth_jacobi_apply");

        let sync_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mpm_sync_bgl"),
            entries: &[
                u_entry(0),
                s_entry(1, true),
                s_entry(2, true),
                s_entry(3, true),
                s_entry(4, true),
                s_entry(5, true),
                s_entry(6, true),
                s_entry(7, true),
                s_entry(8, false),
            ],
        });
        let sync_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mpm_sync_layout"),
            bind_group_layouts: &[&sync_bgl],
            push_constant_ranges: &[],
        });
        let sync_pipe = make_c(&sync_shader, &sync_layout, "cs_sync_splats");

        let mk_u = |label: &str, sz: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: sz as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mk_s = |label: &str, sz: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: sz.max(64),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };

        let (terrain_height_tex, terrain_height_view) =
            create_rgba32f_tex(device, "mpm_terrain_height_tex", 1, 1);
        let (terrain_flow_tex, terrain_flow_view) =
            create_rgba32f_tex(device, "mpm_terrain_flow_tex", 1, 1);
        let (fallback_wind_tex, fallback_wind_view) =
            create_fallback_wind_3d_tex(device);
        let wind_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mpm_wind_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        Self {
            gravity: [0.0, -9.8, 0.0],
            damping: 0.45,
            substeps_per_tick: 8,
            domain_min: [-4.0, -1.2, -4.0],
            domain_size: 8.0,
            floor_y: 0.0,
            num_particles: 0,
            num_rigid_bodies: 0,
            num_cloth_sheets: 0,
            total_cloth_verts: 0,
            force_fields: [ForceFieldGpu::default(); MAX_FORCE_FIELDS],
            num_force_fields: 0,
            colliders: [SdfColliderGpu::default(); MAX_COLLIDERS],
            base_collider_count: 0,
            num_colliders: 0,
            fluid_emitters: [FluidEmitterGpu::default(); MAX_FLUID_EMITTERS],
            num_fluid_emitters: 0,
            pending_impulse: None,
            pending_fluid_impulses: Vec::new(),
            rest_data: None,
            mpm_uniform_buf: mk_u("mpm_u", std::mem::size_of::<MpmUniform>()),
            rigid_uniform_buf: mk_u("rigid_u", std::mem::size_of::<RigidUniform>()),
            cloth_uniform_buf: mk_u("cloth_u", std::mem::size_of::<ClothUniform>()),
            sync_uniform_buf: mk_u("sync_u", std::mem::size_of::<SyncUniform>()),
            grid_atomic_buf: mk_s("mpm_grid_atomic", (GRID_TOTAL as u64) * 16),
            grid_vel_buf: mk_s("mpm_grid_vel", (GRID_TOTAL as u64) * 16),
            pos_mass_buf: mk_s("mpm_pos_mass", 64),
            vel_jp_buf: mk_s("mpm_vel_jp", 64),
            deform_f_buf: mk_s("mpm_deform_f", 64),
            affine_c_buf: mk_s("mpm_affine_c", 64),
            rest_cov_buf: mk_s("mpm_rest_cov", 64),
            rot_norm_buf: mk_s("mpm_rot_norm", 64),
            rigid_rest_offset_buf: mk_s("mpm_rigid_off", 64),
            rigid_bodies_buf: mk_s("mpm_rigid_bodies", 128),
            rigid_accum_buf: mk_s("mpm_rigid_accum", 128),
            cloth_sheets_buf: mk_s("mpm_cloth_sheets", 64),
            cloth_corr_buf: mk_s("mpm_cloth_corr", 64),
            cloth_tear_buf: mk_s("mpm_cloth_tear", 64),
            terrain_height_tex,
            terrain_height_view,
            terrain_flow_tex,
            terrain_flow_view,
            terrain_tex_dims: (1, 1),
            terrain_bounds: [0.0, 0.0, 1.0, 1.0],
            terrain_dims_params: [1.0, 1.0, 0.35, 0.0],
            terrain_water_flow: [0.0, 0.0, 0.0, 0.0],
            _fallback_wind_tex: fallback_wind_tex,
            fallback_wind_view,
            wind_sampler,
            wind_origin_voxel: [-12.0, -3.0, -12.0, 0.75],
            wind_dims_drag: [32.0, 16.0, 32.0, 0.0],
            wind_global_dir_spd: [1.0, 0.0, 0.0, 0.0],
            bound_wind_gen: 0,
            sim_bgl,
            clear_pipe,
            p2g_pipe,
            grid_pipe,
            g2p_pipe,
            sim_bg: None,
            rigid_bgl,
            rigid_clear_pipe,
            rigid_accum_com_pipe,
            rigid_update_com_pipe,
            rigid_accum_cov_pipe,
            rigid_solve_rot_pipe,
            rigid_project_pipe,
            rigid_bg: None,
            cloth_bgl,
            cloth_gather_pipe,
            cloth_apply_pipe,
            cloth_bg: None,
            sync_bgl,
            sync_pipe,
            sync_bg: None,
            bound_pool_gen: 0,
            grid_needs_clear: true,
            splats_synced: false,
            last_sync_debug_mode: u32::MAX,
        }
    }

    pub fn particle_count(&self) -> u32 {
        self.num_particles
    }
    pub fn rigid_body_count(&self) -> u32 {
        self.num_rigid_bodies
    }
    pub fn cloth_sheet_count(&self) -> u32 {
        self.num_cloth_sheets
    }
    pub fn force_field_count(&self) -> u32 {
        self.num_force_fields
    }
    pub fn collider_count(&self) -> u32 {
        self.num_colliders
    }

    /// Upload or update the zero-storage-buffer terrain height+normal & river flow textures.
    /// Reuses existing textures via O(1) `queue.write_texture` when grid dimensions match (ideal
    /// for runtime Play-mode craters!).
    pub fn upload_terrain_field(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        field: Option<&MpmTerrainField>,
    ) {
        let Some(f) = field else {
            self.terrain_dims_params[3] = 0.0;
            self.terrain_water_flow = [0.0; 4];
            return;
        };
        let w = f.grid_x.max(1);
        let h = f.grid_z.max(1);
        let expected = (w as usize) * (h as usize);
        if f.height_normal_rgba.len() != expected || f.flow_rgba.len() != expected {
            self.terrain_dims_params[3] = 0.0;
            return;
        }
        let mut resized = false;
        if self.terrain_tex_dims != (w, h) {
            let (ht, hv) = create_rgba32f_tex(device, "mpm_terrain_height_tex", w, h);
            let (ft, fv) = create_rgba32f_tex(device, "mpm_terrain_flow_tex", w, h);
            self.terrain_height_tex = ht;
            self.terrain_height_view = hv;
            self.terrain_flow_tex = ft;
            self.terrain_flow_view = fv;
            self.terrain_tex_dims = (w, h);
            resized = true;
        }
        write_rgba32f_tex(queue, &self.terrain_height_tex, w, h, &f.height_normal_rgba);
        write_rgba32f_tex(queue, &self.terrain_flow_tex, w, h, &f.flow_rgba);

        self.terrain_bounds = [
            f.min_x,
            f.min_z,
            1.0 / f.size_x.max(1e-3),
            1.0 / f.size_z.max(1e-3),
        ];
        self.terrain_dims_params = [w as f32, h as f32, f.friction.clamp(0.0, 2.0), 1.0];
        self.terrain_water_flow = match f.water_level {
            Some(wl) => [wl, 1.0, f.flow_strength.clamp(0.0, 20.0), 0.0],
            None => [0.0, 0.0, 0.0, 0.0],
        };
        // Ensure global floor_y stays safely beneath deep runtime Play-mode craters
        self.floor_y = self.floor_y.min(f.min_y - 2.0);
        if resized && self.sim_bg.is_some() {
            self.rebuild_sim_bg(device);
        }
    }

    /// Update live moving kinematic SDF colliders (e.g. animated limbs/weapons) after static base colliders.
    pub fn set_kinematic_colliders(&mut self, dynamic: &[SdfColliderGpu]) {
        let base = (self.base_collider_count as usize).min(MAX_COLLIDERS);
        let avail = MAX_COLLIDERS.saturating_sub(base);
        let count = dynamic.len().min(avail);
        for i in 0..count {
            self.colliders[base + i] = dynamic[i];
        }
        for i in (base + count)..MAX_COLLIDERS {
            self.colliders[i] = SdfColliderGpu::default();
        }
        self.num_colliders = (base + count) as u32;
    }

    /// Clear dynamic kinematic colliders back to the static scene baseline.
    pub fn clear_kinematic_colliders(&mut self) {
        self.set_kinematic_colliders(&[]);
    }

    pub fn clear(&mut self) {
        self.num_particles = 0;
        self.num_rigid_bodies = 0;
        self.num_cloth_sheets = 0;
        self.total_cloth_verts = 0;
        self.num_force_fields = 0;
        self.base_collider_count = 0;
        self.num_colliders = 0;
        self.fluid_emitters = [FluidEmitterGpu::default(); MAX_FLUID_EMITTERS];
        self.num_fluid_emitters = 0;
        self.pending_impulse = None;
        self.pending_fluid_impulses.clear();
        self.terrain_dims_params[3] = 0.0;
        self.terrain_water_flow = [0.0; 4];
        self.rest_data = None;
        self.grid_needs_clear = true;
        self.splats_synced = false;
    }

    /// Force `cs_sync_splats` to run on the next `encode_step` even when `ticks == 0`
    /// (call after an external `pool.copy_rest_to_live()` on an unchanged pool generation).
    pub fn invalidate_splat_sync(&mut self) {
        self.splats_synced = false;
    }

    pub fn queue_impulse(&mut self, pos: [f32; 3], impulse: [f32; 3], radius: f32) {
        self.pending_impulse = Some((pos, impulse, radius.max(0.1)));
    }

    pub fn queue_fluid_impulse(&mut self, pos: [f32; 3], vel: [f32; 3], radius: f32) {
        if self.pending_fluid_impulses.len() < MAX_FLUID_IMPULSES {
            self.pending_fluid_impulses
                .push((pos, vel, radius.clamp(0.1, 16.0)));
        }
    }

    pub fn fluid_emitter_count(&self) -> u32 {
        self.num_fluid_emitters
    }

    pub fn clear_pending_impulse(&mut self) {
        self.pending_impulse = None;
        self.pending_fluid_impulses.clear();
    }

    /// Upload a scene-agnostic `MpmSimPayload` directly into GPU buffers and bind it to `pool`.
    pub fn upload_payload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        built: MpmSimPayload,
        pool: &GpuSplatPool,
    ) {
        self.num_particles = built.particle_count();
        self.num_rigid_bodies = built.rigid_bodies.len() as u32;
        self.num_cloth_sheets = built.cloth_sheets.len() as u32;
        self.total_cloth_verts = built.cloth_sheets.iter().map(|s| s.cols * s.rows).sum();
        self.domain_min = built.domain_min;
        self.domain_size = built.domain_size;
        self.floor_y = built.floor_y;

        self.force_fields = [ForceFieldGpu::default(); MAX_FORCE_FIELDS];
        self.num_force_fields = built.force_fields.len().min(MAX_FORCE_FIELDS) as u32;
        for (i, f) in built.force_fields.iter().take(MAX_FORCE_FIELDS).enumerate() {
            self.force_fields[i] = *f;
        }
        self.colliders = [SdfColliderGpu::default(); MAX_COLLIDERS];
        self.base_collider_count = built.colliders.len().min(MAX_COLLIDERS) as u32;
        self.num_colliders = self.base_collider_count;
        for (i, c) in built.colliders.iter().take(MAX_COLLIDERS).enumerate() {
            self.colliders[i] = *c;
        }
        self.fluid_emitters = [FluidEmitterGpu::default(); MAX_FLUID_EMITTERS];
        self.num_fluid_emitters = built.fluid_emitters.len().min(MAX_FLUID_EMITTERS) as u32;
        for (i, em) in built.fluid_emitters.iter().take(MAX_FLUID_EMITTERS).enumerate() {
            self.fluid_emitters[i] = *em;
        }

        let init_storage = |label: &str, bytes: &[u8]| {
            let content = if bytes.is_empty() { &[0u8; 64][..] } else { bytes };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: content,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
        };

        self.pos_mass_buf = init_storage("mpm_pos_mass", bytemuck::cast_slice(&built.pos_mass));
        self.vel_jp_buf = init_storage("mpm_vel_jp", bytemuck::cast_slice(&built.vel_jp));
        self.deform_f_buf = init_storage("mpm_deform_f", bytemuck::cast_slice(&built.deform_f));
        self.affine_c_buf = init_storage("mpm_affine_c", bytemuck::cast_slice(&built.affine_c));
        self.rest_cov_buf = init_storage("mpm_rest_cov", bytemuck::cast_slice(&built.rest_cov));
        self.rot_norm_buf = init_storage("mpm_rot_norm", bytemuck::cast_slice(&built.rot_norm));
        self.rigid_rest_offset_buf = init_storage(
            "mpm_rigid_off",
            bytemuck::cast_slice(&built.rigid_rest_offset),
        );
        self.rigid_bodies_buf =
            init_storage("mpm_rigid_bodies", bytemuck::cast_slice(&built.rigid_bodies));
        self.rigid_accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_rigid_accum"),
            size: ((self.num_rigid_bodies.max(1) as u64) * 64).max(64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.cloth_sheets_buf =
            init_storage("mpm_cloth_sheets", bytemuck::cast_slice(&built.cloth_sheets));
        self.cloth_corr_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_cloth_corr"),
            size: ((self.total_cloth_verts.max(1) as u64) * 16).max(64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let zeros_tear = vec![0u32; self.total_cloth_verts.max(1) as usize];
        self.cloth_tear_buf = init_storage("mpm_cloth_tear", bytemuck::cast_slice(&zeros_tear));

        self.upload_terrain_field(device, queue, built.terrain_field.as_ref());
        self.rebuild_bind_groups(device, pool);
        self.rest_data = Some(built);
        self.grid_needs_clear = true;
        self.splats_synced = false;
    }

    /// Instantly restore all GPU MPM particles, rigid bodies, cloth tear masks, and terrain height/flow
    /// textures to rest state.
    /// Does NOT wipe active kinematic colliders (managed explicitly by `enter_play`/`stop_play`/AnimationStage).
    pub fn reset_to_rest(&mut self, queue: &wgpu::Queue) {
        self.grid_needs_clear = true;
        self.splats_synced = false;
        let Some(ref rest) = self.rest_data else {
            return;
        };
        if !rest.pos_mass.is_empty() {
            queue.write_buffer(&self.pos_mass_buf, 0, bytemuck::cast_slice(&rest.pos_mass));
            queue.write_buffer(&self.vel_jp_buf, 0, bytemuck::cast_slice(&rest.vel_jp));
            queue.write_buffer(&self.deform_f_buf, 0, bytemuck::cast_slice(&rest.deform_f));
            queue.write_buffer(&self.affine_c_buf, 0, bytemuck::cast_slice(&rest.affine_c));
            queue.write_buffer(&self.rot_norm_buf, 0, bytemuck::cast_slice(&rest.rot_norm));
        }
        if !rest.rigid_bodies.is_empty() {
            queue.write_buffer(
                &self.rigid_bodies_buf,
                0,
                bytemuck::cast_slice(&rest.rigid_bodies),
            );
        }
        if self.total_cloth_verts > 0 {
            let zeros = vec![0u32; self.total_cloth_verts as usize];
            queue.write_buffer(&self.cloth_tear_buf, 0, bytemuck::cast_slice(&zeros));
        }
        if let Some(ref tf) = rest.terrain_field {
            if self.terrain_tex_dims == (tf.grid_x, tf.grid_z) {
                write_rgba32f_tex(
                    queue,
                    &self.terrain_height_tex,
                    tf.grid_x,
                    tf.grid_z,
                    &tf.height_normal_rgba,
                );
                write_rgba32f_tex(
                    queue,
                    &self.terrain_flow_tex,
                    tf.grid_x,
                    tf.grid_z,
                    &tf.flow_rgba,
                );
                self.terrain_bounds = [
                    tf.min_x,
                    tf.min_z,
                    1.0 / tf.size_x.max(1e-3),
                    1.0 / tf.size_z.max(1e-3),
                ];
                self.terrain_dims_params = [
                    tf.grid_x as f32,
                    tf.grid_z as f32,
                    tf.friction.clamp(0.0, 2.0),
                    1.0,
                ];
                self.terrain_water_flow = match tf.water_level {
                    Some(wl) => [wl, 1.0, tf.flow_strength.clamp(0.0, 20.0), 0.0],
                    None => [0.0, 0.0, 0.0, 0.0],
                };
            }
        } else {
            self.terrain_dims_params[3] = 0.0;
            self.terrain_water_flow = [0.0; 4];
        }
    }

    /// Bind an active `GpuWindField` 3D velocity texture into `MpmSolver` (zero storage buffer impact).
    pub fn bind_wind_field(
        &mut self,
        device: &wgpu::Device,
        wind: &GpuWindField,
        params: MpmWindParams,
    ) {
        self.wind_origin_voxel = [
            params.origin_min[0],
            params.origin_min[1],
            params.origin_min[2],
            params.voxel_size.max(0.1),
        ];
        self.wind_dims_drag = [
            params.grid_dims[0] as f32,
            params.grid_dims[1] as f32,
            params.grid_dims[2] as f32,
            params.drag_strength.clamp(0.0, 15.0),
        ];
        self.wind_global_dir_spd = [
            params.global_direction[0],
            params.global_direction[1],
            params.global_direction[2],
            params.global_speed,
        ];
        let wgen = wind.view_generation();
        if self.bound_wind_gen != wgen || self.sim_bg.is_none() {
            self.rebuild_sim_bg_with_wind(device, Some(wind.current_vel_view()));
            self.bound_wind_gen = wgen;
        }
    }

    /// Disable 3D wind coupling and revert binding to the 1x1x1 fallback zero texture.
    pub fn clear_wind_field(&mut self, device: &wgpu::Device) {
        self.wind_dims_drag[3] = 0.0;
        if self.bound_wind_gen != 0 {
            self.bound_wind_gen = 0;
            self.rebuild_sim_bg_with_wind(device, None);
        }
    }

    fn rebuild_sim_bg(&mut self, device: &wgpu::Device) {
        self.bound_wind_gen = 0;
        self.rebuild_sim_bg_with_wind(device, None);
    }

    fn rebuild_sim_bg_with_wind(
        &mut self,
        device: &wgpu::Device,
        wind_view: Option<&wgpu::TextureView>,
    ) {
        let wv = wind_view.unwrap_or(&self.fallback_wind_view);
        self.sim_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mpm_sim_bg"),
            layout: &self.sim_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.mpm_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.pos_mass_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.vel_jp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.deform_f_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.affine_c_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rest_cov_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.rot_norm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: self.grid_atomic_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: self.grid_vel_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&self.terrain_height_view) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&self.terrain_flow_view) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(wv) },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(&self.wind_sampler) },
            ],
        }));
    }

    fn rebuild_bind_groups(&mut self, device: &wgpu::Device, pool: &GpuSplatPool) {
        self.rebuild_sim_bg(device);

        self.rigid_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mpm_rigid_bg"),
            layout: &self.rigid_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.rigid_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.pos_mass_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.vel_jp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.deform_f_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.rot_norm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rigid_rest_offset_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.rigid_bodies_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: self.rigid_accum_buf.as_entire_binding() },
            ],
        }));

        self.cloth_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mpm_cloth_bg"),
            layout: &self.cloth_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.cloth_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.pos_mass_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.vel_jp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.rest_cov_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.cloth_sheets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.cloth_corr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.cloth_tear_buf.as_entire_binding() },
            ],
        }));

        self.rebuild_sync_bg(device, pool);
    }

    fn rebuild_sync_bg(&mut self, device: &wgpu::Device, pool: &GpuSplatPool) {
        self.sync_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mpm_sync_bg"),
            layout: &self.sync_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.sync_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.pos_mass_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.vel_jp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.deform_f_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.rest_cov_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rot_norm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.cloth_sheets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: pool.rest_splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: pool.live_splats_buf.as_entire_binding() },
            ],
        }));
        self.bound_pool_gen = pool.generation;
    }

    /// Encode `ticks * substeps_per_tick` unified MLS-MPM substeps + zero-copy splat writeback
    /// directly into `encoder` (zero CPU-GPU stalls).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
        ticks: u32,
        tick_dt: f32,
        sim_time: f32,
        debug_mode: u32,
    ) {
        if self.num_particles == 0 {
            return;
        }
        if self.bound_pool_gen != pool.generation || self.sync_bg.is_none() {
            self.rebuild_sync_bg(device, pool);
            self.splats_synced = false;
        }

        let substeps = self.substeps_per_tick.clamp(4, 32);
        let sub_dt = (tick_dt / substeps as f32).clamp(1e-4, 0.004);
        let dx = self.domain_size / GRID_RES as f32;
        let inv_dx = 1.0 / dx;
        let total_substeps = ticks * substeps;

        let grid_wgs = GRID_TOTAL.div_ceil(64);
        let part_wgs = self.num_particles.div_ceil(64);
        let body_wgs = self.num_rigid_bodies.max(1).div_ceil(64);
        let cloth_wgs = self.total_cloth_verts.max(1).div_ceil(64);

        if total_substeps > 0 {
            let (imp_pos, imp_vec, imp_rad) = {
                let (p, v, r) = self
                    .pending_impulse
                    .take()
                    .unwrap_or(([0.0; 3], [0.0; 3], 0.0));
                let s = 1.0 / (total_substeps as f32);
                (p, [v[0] * s, v[1] * s, v[2] * s], r)
            };

            let mut fluid_impulses = [FluidImpulseGpu::default(); MAX_FLUID_IMPULSES];
            let num_fluid_imp = self.pending_fluid_impulses.len().min(MAX_FLUID_IMPULSES) as u32;
            let inv_sub = 1.0 / (total_substeps as f32);
            for (i, (fp, fv, fr)) in self.pending_fluid_impulses.drain(..).take(MAX_FLUID_IMPULSES).enumerate() {
                fluid_impulses[i] = FluidImpulseGpu {
                    pos_rad: [fp[0], fp[1], fp[2], fr],
                    vel_pad: [fv[0] * inv_sub, fv[1] * inv_sub, fv[2] * inv_sub, 0.0],
                };
            }

            let mpm_u = MpmUniform {
                domain_min_dx: [self.domain_min[0], self.domain_min[1], self.domain_min[2], dx],
                step_params: [inv_dx, sub_dt, sim_time, self.damping],
                gravity_floor: [self.gravity[0], self.gravity[1], self.gravity[2], self.floor_y],
                impulse_pos_rad: [imp_pos[0], imp_pos[1], imp_pos[2], imp_rad],
                impulse_vec_debug: [imp_vec[0], imp_vec[1], imp_vec[2], debug_mode as f32],
                counts: [
                    self.num_particles,
                    self.num_rigid_bodies,
                    self.num_cloth_sheets,
                    self.num_force_fields,
                ],
                counts2: [self.num_colliders, substeps, self.num_fluid_emitters, num_fluid_imp],
                terrain_bounds: self.terrain_bounds,
                terrain_dims_params: self.terrain_dims_params,
                terrain_water_flow: self.terrain_water_flow,
                wind_origin_voxel: self.wind_origin_voxel,
                wind_dims_drag: self.wind_dims_drag,
                wind_global_dir_spd: self.wind_global_dir_spd,
                fields: self.force_fields,
                colliders: self.colliders,
                fluid_emitters: self.fluid_emitters,
                fluid_impulses,
            };
            queue.write_buffer(&self.mpm_uniform_buf, 0, bytemuck::bytes_of(&mpm_u));

            if self.num_rigid_bodies > 0 {
                let rigid_u = RigidUniform {
                    dt: sub_dt,
                    sim_time,
                    num_particles: self.num_particles,
                    num_bodies: self.num_rigid_bodies,
                };
                queue.write_buffer(&self.rigid_uniform_buf, 0, bytemuck::bytes_of(&rigid_u));
            }

            if self.total_cloth_verts > 0 {
                let cloth_u = ClothUniform {
                    dt: sub_dt,
                    num_sheets: self.num_cloth_sheets,
                    total_cloth_verts: self.total_cloth_verts,
                    pad: 0,
                };
                queue.write_buffer(&self.cloth_uniform_buf, 0, bytemuck::bytes_of(&cloth_u));
            }

            let (Some(sim_bg), Some(rigid_bg), Some(cloth_bg)) =
                (&self.sim_bg, &self.rigid_bg, &self.cloth_bg)
            else {
                return;
            };

            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mpm_substeps_pass"),
                timestamp_writes: None,
            });
            for _ in 0..total_substeps {
                // 1. Clear Grid (initial/reset only; `cs_grid_update` self-clears consumed atomic nodes!)
                cpass.set_bind_group(0, sim_bg, &[]);
                if self.grid_needs_clear {
                    cpass.set_pipeline(&self.clear_pipe);
                    cpass.dispatch_workgroups(grid_wgs, 1, 1);
                    self.grid_needs_clear = false;
                }

                // 2. P2G -> 3. Grid Update (self-clearing grid_atomic) -> 4. G2P
                cpass.set_pipeline(&self.p2g_pipe);
                cpass.dispatch_workgroups(part_wgs, 1, 1);

                cpass.set_pipeline(&self.grid_pipe);
                cpass.dispatch_workgroups(grid_wgs, 1, 1);

                cpass.set_pipeline(&self.g2p_pipe);
                cpass.dispatch_workgroups(part_wgs, 1, 1);

                // 5. Dynamic & Kinematic Rigid Body Shape Matching Projection
                if self.num_rigid_bodies > 0 {
                    cpass.set_bind_group(0, rigid_bg, &[]);
                    cpass.set_pipeline(&self.rigid_clear_pipe);
                    cpass.dispatch_workgroups(body_wgs, 1, 1);

                    cpass.set_pipeline(&self.rigid_accum_com_pipe);
                    cpass.dispatch_workgroups(part_wgs, 1, 1);

                    cpass.set_pipeline(&self.rigid_update_com_pipe);
                    cpass.dispatch_workgroups(body_wgs, 1, 1);

                    cpass.set_pipeline(&self.rigid_accum_cov_pipe);
                    cpass.dispatch_workgroups(part_wgs, 1, 1);

                    cpass.set_pipeline(&self.rigid_solve_rot_pipe);
                    cpass.dispatch_workgroups(body_wgs, 1, 1);

                    cpass.set_pipeline(&self.rigid_project_pipe);
                    cpass.dispatch_workgroups(part_wgs, 1, 1);
                }

                // 6. Unified Cloth Jacobi-XPBD (3 iterations per substep)
                if self.total_cloth_verts > 0 {
                    cpass.set_bind_group(0, cloth_bg, &[]);
                    for _ in 0..3 {
                        cpass.set_pipeline(&self.cloth_gather_pipe);
                        cpass.dispatch_workgroups(cloth_wgs, 1, 1);
                        cpass.set_pipeline(&self.cloth_apply_pipe);
                        cpass.dispatch_workgroups(cloth_wgs, 1, 1);
                    }
                }
            }
        }

        // 7. Sync live_splats_buf only when physics stepped, state changed, or debug_mode changed
        let needs_sync = total_substeps > 0
            || !self.splats_synced
            || debug_mode != self.last_sync_debug_mode;
        if needs_sync {
            if let Some(ref sync_bg) = self.sync_bg {
                let sync_u = SyncUniform {
                    num_particles: self.num_particles,
                    num_cloth_sheets: self.num_cloth_sheets,
                    debug_mode,
                    pad: 0,
                };
                queue.write_buffer(&self.sync_uniform_buf, 0, bytemuck::bytes_of(&sync_u));
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mpm_sync_splats_pass"),
                    timestamp_writes: None,
                });
                cpass.set_bind_group(0, sync_bg, &[]);
                cpass.set_pipeline(&self.sync_pipe);
                cpass.dispatch_workgroups(part_wgs, 1, 1);
                self.splats_synced = true;
                self.last_sync_debug_mode = debug_mode;
            }
        }
    }

    /// Read back particle telemetry for CLI `splax physics stats` and automated numerical tests.
    pub fn readback_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> MpmStats {
        if self.num_particles == 0 {
            return MpmStats {
                particle_count: 0,
                rigid_body_count: 0,
                cloth_sheet_count: 0,
                force_field_count: self.num_force_fields,
                collider_count: self.num_colliders,
                nan_count: 0,
                avg_speed: 0.0,
                max_speed: 0.0,
                min_y: 0.0,
                max_y: 0.0,
            };
        }

        let bytes = (self.num_particles as u64) * 16;
        let rb_pos = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_rb_pos"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_vel = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_rb_vel"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.pos_mass_buf, 0, &rb_pos, 0, bytes);
        enc.copy_buffer_to_buffer(&self.vel_jp_buf, 0, &rb_vel, 0, bytes);
        queue.submit(Some(enc.finish()));

        let sp = rb_pos.slice(..);
        let sv = rb_vel.slice(..);
        sp.map_async(wgpu::MapMode::Read, |_| {});
        sv.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);

        let pos_map = sp.get_mapped_range();
        let vel_map = sv.get_mapped_range();
        let pos_slice: &[[f32; 4]] = bytemuck::cast_slice(&pos_map);
        let vel_slice: &[[f32; 4]] = bytemuck::cast_slice(&vel_map);

        let mut nan_count = 0u32;
        let mut sum_spd = 0.0f64;
        let mut max_spd = 0.0f32;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for (p, v) in pos_slice.iter().zip(vel_slice.iter()) {
            if !p[0].is_finite()
                || !p[1].is_finite()
                || !p[2].is_finite()
                || !v[0].is_finite()
                || !v[1].is_finite()
                || !v[2].is_finite()
            {
                nan_count += 1;
                continue;
            }
            let spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            sum_spd += spd as f64;
            max_spd = max_spd.max(spd);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }

        MpmStats {
            particle_count: self.num_particles,
            rigid_body_count: self.num_rigid_bodies,
            cloth_sheet_count: self.num_cloth_sheets,
            force_field_count: self.num_force_fields,
            collider_count: self.num_colliders,
            nan_count,
            avg_speed: (sum_spd / self.num_particles.max(1) as f64) as f32,
            max_speed: max_spd,
            min_y: if min_y.is_finite() { min_y } else { 0.0 },
            max_y: if max_y.is_finite() { max_y } else { 0.0 },
        }
    }
}

fn u_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn s_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn t2d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn t3d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn create_fallback_wind_3d_tex(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mpm_fallback_wind_3d_tex"),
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
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_rgba32f_tex(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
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

fn write_rgba32f_tex(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
    data: &[[f32; 4]],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w.max(1) * 16),
            rows_per_image: Some(h.max(1)),
        },
        wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_gpu::context::GpuContext;
    use engine_splat::types::{AnimMode, FootprintShape, SplatGpu};
    use glam::Vec3;

    fn make_synthetic_elastic_payload() -> (Vec<SplatGpu>, MpmSimPayload) {
        let mut splats = Vec::new();
        let mut payload = MpmSimPayload {
            domain_min: [-4.0, -1.0, -4.0],
            domain_size: 8.0,
            floor_y: 0.0,
            ..Default::default()
        };
        let mut idx = 0u32;
        for iz in -1..=1 {
            for iy in 0..=2 {
                for ix in -1..=1 {
                    let p = [ix as f32 * 0.14, 1.4 + iy as f32 * 0.14, iz as f32 * 0.14];
                    splats.push(SplatGpu::new(
                        Vec3::from(p),
                        1.0,
                        [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
                        [220, 100, 120],
                        0,
                        1,
                        FootprintShape::HardDisc,
                        0,
                        Vec3::Y,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                    payload.pos_mass.push([p[0], p[1], p[2], 1.0]);
                    payload.vel_jp.push([0.0, 0.0, 0.0, 1.0]);
                    // Elastic material_id = 0 in low 16 bits, splat_idx in w bits
                    payload.deform_f.push([1.0, 0.0, 0.0, f32::from_bits(0)]);
                    payload.deform_f.push([0.0, 1.0, 0.0, 1000.0]);
                    payload.deform_f.push([0.0, 0.0, 1.0, 0.25]);
                    payload.affine_c.push([0.0; 4]);
                    payload.affine_c.push([0.0; 4]);
                    payload.affine_c.push([0.0; 4]);
                    payload.rest_cov.push([0.01, 0.0, 0.0, 0.01]);
                    payload.rest_cov.push([0.0, 0.01, f32::from_bits(idx), f32::from_bits(1)]);
                    payload.rot_norm.push([0.0, 1.0, 0.0, 0.0]);
                    payload.rigid_rest_offset.push([0.0; 4]);
                    idx += 1;
                }
            }
        }
        (splats, payload)
    }

    #[test]
    fn gpu_mpm_synthetic_elastic_block_steps_and_responds_to_impulse() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let (splats, payload) = make_synthetic_elastic_payload();
        let mut pool = GpuSplatPool::new(&gpu.device, 128);
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);
        let mut solver = MpmSolver::new(&gpu.device);
        solver.upload_payload(&gpu.device, &gpu.queue, payload, &pool);
        assert_eq!(solver.particle_count(), 27);

        pool.set_use_live(true);
        let mut init_enc = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut init_enc);
        gpu.queue.submit(Some(init_enc.finish()));

        solver.queue_impulse([0.0, 1.5, 0.0], [0.0, 6.0, 0.0], 3.0);
        for frame in 0..10 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            solver.encode_step(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &pool,
                1,
                1.0 / 60.0,
                frame as f32 / 60.0,
                0,
            );
            gpu.queue.submit(Some(enc.finish()));
        }
        gpu.device.poll(wgpu::Maintain::Wait);

        let stats = solver.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(stats.max_speed > 0.5, "Impulse + gravity should impart velocity");
    }

    #[allow(clippy::too_many_arguments)]
    fn push_synthetic_particle(
        splats: &mut Vec<SplatGpu>,
        payload: &mut MpmSimPayload,
        pos: [f32; 3],
        vel: [f32; 3],
        mat_kind: u32,
        body_id: u32,
        is_pinned: bool,
        mass: f32,
        mu: f32,
        lambda: f32,
        vol0: f32,
        yield_c: f32,
        yield_s: f32,
        sin_phi: f32,
        rigid_offset: Option<[f32; 3]>,
    ) {
        let splat_idx = splats.len() as u32;
        splats.push(SplatGpu::new(
            Vec3::from(pos),
            1.0,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [180, 210, 240],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ));
        let flags = 1u32 | if is_pinned { 2u32 } else { 0u32 };
        let meta_bits = (mat_kind & 0xF) | ((body_id & 0xFFF) << 4) | ((flags & 0xFF) << 16);
        payload.pos_mass.push([pos[0], pos[1], pos[2], mass]);
        payload.vel_jp.push([vel[0], vel[1], vel[2], 1.0]);
        payload.deform_f.push([1.0, 0.0, 0.0, mu]);
        payload.deform_f.push([0.0, 1.0, 0.0, lambda]);
        payload.deform_f.push([0.0, 0.0, 1.0, vol0]);
        payload.affine_c.push([0.0, 0.0, 0.0, yield_c]);
        payload.affine_c.push([0.0, 0.0, 0.0, yield_s]);
        payload.affine_c.push([0.0, 0.0, 0.0, sin_phi]);
        payload.rest_cov.push([0.01, 0.0, 0.0, 0.01]);
        payload.rest_cov.push([
            0.0,
            0.01,
            f32::from_bits(splat_idx),
            f32::from_bits(meta_bits),
        ]);
        payload.rot_norm.push([0.0, 0.0, 0.0, 1.0]);
        payload.rot_norm.push([0.0, 1.0, 0.0, 1.0]);
        let ro = match rigid_offset {
            Some(off) => [off[0], off[1], off[2], f32::from_bits(body_id)],
            None => [0.0, 0.0, 0.0, f32::from_bits(0xFFFF_FFFF)],
        };
        payload.rigid_rest_offset.push(ro);
    }

    #[test]
    fn gpu_mpm_fluid_sand_snow_materials_step_zero_nans_and_displace() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut splats = Vec::new();
        let mut payload = MpmSimPayload {
            domain_min: [-4.0, -1.0, -4.0],
            domain_size: 8.0,
            floor_y: 0.0,
            ..Default::default()
        };

        // Isolated 3x3x3 blocks for Fluid (1), Sand (2), and Snow (3)
        let bays = [
            (1u32, -1.6f32, 240.0f32, 520.0f32), // Fluid
            (2u32, 0.0f32, 560.0f32, 560.0f32),  // Sand
            (3u32, 1.6f32, 490.0f32, 390.0f32),  // Snow
        ];
        let mut initial_min_y = f32::INFINITY;
        for &(mat_kind, cx, mu, lam) in &bays {
            for iz in -1..=1 {
                for iy in 0..=2 {
                    for ix in -1..=1 {
                        let p = [
                            cx + ix as f32 * 0.14,
                            1.5 + iy as f32 * 0.14,
                            iz as f32 * 0.14,
                        ];
                        initial_min_y = initial_min_y.min(p[1]);
                        push_synthetic_particle(
                            &mut splats,
                            &mut payload,
                            p,
                            [0.0; 3],
                            mat_kind,
                            0,
                            false,
                            0.25,
                            mu,
                            lam,
                            0.0025,
                            0.025,
                            0.0075,
                            35.0f32.to_radians().sin(),
                            None,
                        );
                    }
                }
            }
        }

        let mut pool = GpuSplatPool::new(&gpu.device, 256);
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);
        let mut solver = MpmSolver::new(&gpu.device);
        solver.upload_payload(&gpu.device, &gpu.queue, payload, &pool);
        assert_eq!(solver.particle_count(), 81);

        pool.set_use_live(true);
        let mut init_enc = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut init_enc);
        gpu.queue.submit(Some(init_enc.finish()));

        for frame in 0..12 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            solver.encode_step(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &pool,
                1,
                1.0 / 60.0,
                frame as f32 / 60.0,
                0,
            );
            gpu.queue.submit(Some(enc.finish()));
        }
        gpu.device.poll(wgpu::Maintain::Wait);

        let stats = solver.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0, "Fluid/Sand/Snow step must produce 0 NaNs");
        assert_eq!(stats.particle_count, 81);
        assert!(
            stats.max_speed > 0.25 && stats.avg_speed > 0.1,
            "Gravity + material stress must impart non-zero velocity (stats={stats:?})"
        );
        assert!(
            stats.min_y < initial_min_y - 0.05,
            "Fluid/Sand/Snow blocks must displace downward under gravity (initial={initial_min_y:.3}, min_y={:.3})",
            stats.min_y
        );
    }

    #[test]
    fn gpu_mpm_dynamic_rigid_cloth_and_vortex_force_field() {
        use crate::builder::{ClothSheetGpu, RigidBodyGpu};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut splats = Vec::new();
        let mut payload = MpmSimPayload {
            domain_min: [-4.0, -1.0, -4.0],
            domain_size: 8.0,
            floor_y: 0.0,
            ..Default::default()
        };

        // 1. DynamicRigid 3x3x3 crate (body_id = 0, mat_kind = 4)
        let rigid_com = Vec3::new(-1.2, 1.5, 0.0);
        let p_mass = 0.28f32;
        let rigid_start = payload.pos_mass.len() as u32;
        let mut rigid_count = 0u32;
        for iz in -1..=1 {
            for iy in -1..=1 {
                for ix in -1..=1 {
                    let off = Vec3::new(ix as f32 * 0.14, iy as f32 * 0.14, iz as f32 * 0.14);
                    let p = rigid_com + off;
                    push_synthetic_particle(
                        &mut splats,
                        &mut payload,
                        p.to_array(),
                        [0.0; 3],
                        4, // DynamicRigid
                        0,
                        false,
                        p_mass,
                        600.0,
                        600.0,
                        0.0025,
                        0.025,
                        0.0075,
                        0.5,
                        Some(off.to_array()),
                    );
                    rigid_count += 1;
                }
            }
        }
        payload.rigid_bodies.push(RigidBodyGpu {
            com_mass: [
                rigid_com.x,
                rigid_com.y,
                rigid_com.z,
                p_mass * rigid_count as f32,
            ],
            vel_is_kinematic: [0.0, 0.0, 0.0, 0.0],
            quat: [0.0, 0.0, 0.0, 1.0],
            osc_amp_freq: [0.0; 4],
            rest_com_pad: [rigid_com.x, rigid_com.y, rigid_com.z, 0.0],
            kin_vel_pad: [0.0; 4],
            range: [rigid_start, rigid_count, 0, 0],
        });

        // 2. Pinned 6x5 Cloth sheet (sheet_id = 0, mat_kind = 6) under Vortex ForceField
        let cloth_start = payload.pos_mass.len() as u32;
        let cols = 6u32;
        let rows = 5u32;
        let spacing = 0.12f32;
        let cloth_origin = Vec3::new(1.0, 1.9, 0.0);
        for r in 0..rows {
            for c in 0..cols {
                let p = cloth_origin
                    + Vec3::new(
                        (c as f32 - (cols - 1) as f32 * 0.5) * spacing,
                        -(r as f32) * spacing,
                        0.0,
                    );
                push_synthetic_particle(
                    &mut splats,
                    &mut payload,
                    p.to_array(),
                    [0.0; 3],
                    6, // Cloth
                    0,
                    r == 0, // Pin TopEdge
                    0.12,
                    200.0,
                    200.0,
                    0.001,
                    0.025,
                    0.0075,
                    0.5,
                    None,
                );
            }
        }
        payload.cloth_sheets.push(ClothSheetGpu {
            particle_start: cloth_start,
            cols,
            rows,
            pin_mode: 1, // TopEdge
            params: [spacing, 0.85, 0.25, 1.8],
        });

        // 3. Vortex ForceField (kind = 1) swirling the cloth and rigid body
        payload.force_fields.push(ForceFieldGpu {
            pos_radius: [0.6, 1.5, 0.0, 3.8],
            dir_strength: [0.0, 1.0, 0.0, 20.0],
            kind_enabled: [1, 1, 0, 0],
        });

        let initial_min_y = payload
            .pos_mass
            .iter()
            .map(|p| p[1])
            .fold(f32::INFINITY, f32::min);

        let mut pool = GpuSplatPool::new(&gpu.device, 256);
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);
        let mut solver = MpmSolver::new(&gpu.device);
        solver.upload_payload(&gpu.device, &gpu.queue, payload, &pool);
        assert_eq!(solver.rigid_body_count(), 1);
        assert_eq!(solver.cloth_sheet_count(), 1);
        assert_eq!(solver.force_field_count(), 1);

        pool.set_use_live(true);
        let mut init_enc = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut init_enc);
        gpu.queue.submit(Some(init_enc.finish()));

        for frame in 0..12 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            solver.encode_step(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &pool,
                1,
                1.0 / 60.0,
                frame as f32 / 60.0,
                0,
            );
            gpu.queue.submit(Some(enc.finish()));
        }
        gpu.device.poll(wgpu::Maintain::Wait);

        let stats = solver.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(
            stats.nan_count, 0,
            "DynamicRigid + Cloth + Vortex step must produce 0 NaNs"
        );
        assert!(
            stats.avg_speed > 0.05 && stats.max_speed > 0.2,
            "DynamicRigid + Cloth + Vortex must exhibit non-zero motion (stats={stats:?})"
        );
        assert!(
            stats.min_y < initial_min_y - 0.05,
            "DynamicRigid + Cloth must displace downward (initial={initial_min_y:.3}, min_y={:.3})",
            stats.min_y
        );

        // Verify reset_to_rest restores velocities & rest state cleanly
        solver.reset_to_rest(&gpu.queue);
        gpu.device.poll(wgpu::Maintain::Wait);
        let rest_stats = solver.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(rest_stats.nan_count, 0);
        assert!(
            rest_stats.avg_speed < 1e-4,
            "reset_to_rest must zero velocities (avg_speed={})",
            rest_stats.avg_speed
        );
    }

    #[test]
    fn mpm_waterfall_continuous_stream_and_recycling() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut splats = Vec::new();
        let mut payload = MpmSimPayload {
            domain_min: [-8.0, -2.0, -8.0],
            domain_size: 16.0,
            floor_y: 0.0,
            ..Default::default()
        };

        let count = 256u32;
        for i in 0..count {
            let u = ((i % 16) as f32 / 15.0) * 2.0 - 1.0;
            let t = (i / 16) as f32 / 15.0;
            let y = 5.0 - t * 4.5;
            let z = t * 1.4;
            push_synthetic_particle(
                &mut splats,
                &mut payload,
                [u * 1.5, y, z],
                [0.0, -1.5, 2.2],
                1, // MAT_FLUID
                0,
                false,
                0.08,
                800.0,
                0.0,
                0.0,
                0.02,
                0.0,
                0.0,
                None,
            );
        }
        payload.fluid_emitters.push(FluidEmitterGpu {
            lip_center_hw: [0.0, 5.2, 0.0, 1.5],
            outflow_vel_thick: [0.0, -0.5, 2.4, 0.25],
            recycle_dir_jitter: [0.35, 1.0, 0.0, 0.35],
            range_enabled: [0, count, 1, 0],
        });

        let mut pool = GpuSplatPool::new(&gpu.device, count as usize);
        pool.upload_rest(&gpu.device, &gpu.queue, &splats);
        let mut solver = MpmSolver::new(&gpu.device);
        solver.upload_payload(&gpu.device, &gpu.queue, payload, &pool);
        assert_eq!(solver.fluid_emitter_count(), 1);

        pool.set_use_live(true);
        let mut init_enc = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut init_enc);
        gpu.queue.submit(Some(init_enc.finish()));

        for frame in 0..45 {
            solver.queue_fluid_impulse([0.0, 0.5, 1.5], [1.2, 0.8, 0.0], 1.5);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            solver.encode_step(
                &gpu.device,
                &gpu.queue,
                &mut enc,
                &pool,
                1,
                1.0 / 60.0,
                frame as f32 / 60.0,
                0,
            );
            gpu.queue.submit(Some(enc.finish()));
        }
        gpu.device.poll(wgpu::Maintain::Wait);

        let stats = solver.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0, "waterfall MPM must have 0 NaNs");
        assert!(
            stats.max_y > 4.6,
            "continuous waterfall recycling must keep particles replenished near lip (max_y={})",
            stats.max_y
        );
        assert!(stats.avg_speed > 0.5, "waterfall stream must maintain kinetic energy");
    }
}
