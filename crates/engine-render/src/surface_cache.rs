//! Phase 4: Compact Toroidal Dual-Level Near-Field Surface Cache (`SC0` 12 m + `SC1` 24 m).
//!
//! Memory budget (`~7.66 MiB` total):
//! - `sc_indirection_buf`: `2 x 32^3 x 16 = 1,048,576 x u32` (`4.0 MiB`, O(1) zero-collision toroidal table)
//! - `sc_patch_geom_buf`:  `32,768 x 32 B` (`1.0 MiB`: anchor pos, atomic flags/tick, anchor normal, cell id)
//! - `sc_patch_irrad_buf`: `32,768 x 80 B` (`2.5 MiB`: Geomerics-L1 Irradiance SH + Chebyshev depth + Welford hist)
//! - `sc_free_list_buf` + `sc_pool_state_buf` + `sc_trace_queue_buf` + `sc_indirect_args_buf`: `~160 KiB`
//!
//! Strictly adheres to WebGPU Core `Limits::default()` (`<= 8/8 SB`, `<= 2/16 Tex`, `0 Storage Tex`, `<= 2,656 B LDS`).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::gi_invalidation::GiInvalidationUniform;
use crate::graph::{LayoutKey, PhysicalId};

pub const SC_LEVELS: u32 = 2;
pub const SC_GRID_DIM: u32 = 32;
pub const SC_NORMAL_BINS: u32 = 16;
pub const SC_TOTAL_CELLS: u32 = SC_LEVELS * SC_GRID_DIM * SC_GRID_DIM * SC_GRID_DIM * SC_NORMAL_BINS; // 1,048,576
pub const SC_MAX_PATCHES: u32 = 32_768;
pub const SC_MAX_TRACE_PATCHES: u32 = 4_096;
pub const SC_RAYS_PER_PATCH: u32 = 16;
pub const SC_PATCH_VEC4_STRIDE: u32 = 5;
pub const SC_BOUNCE_REQ_OFFSET: u32 = SC_MAX_TRACE_PATCHES + 1;
pub const SC_TRACE_QUEUE_WORDS: u32 = SC_MAX_TRACE_PATCHES + 1 + SC_MAX_TRACE_PATCHES;

/// 112-byte uniform matching `SurfaceCacheUniform` in `shaders/common/surface_cache.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SurfaceCacheUniform {
    pub clip_bounds: [[f32; 4]; 2],
    pub clip_origin: [[i32; 4]; 2],
    /// `[render_w, render_h, max_patches_per_frame, flags]`
    pub screen_meta: [u32; 4],
    /// `[frame_tick, bvh_node_count, max_pool_patches, rays_per_patch]`
    pub trace_meta: [u32; 4],
    /// `[splat_scale, gi_bounce_gain, t_surf8_limit, far_field_t_max]`
    pub trace_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SurfaceCacheUniform>() == 112);

#[derive(Copy, Clone, Debug)]
pub struct SurfaceCacheClipmapState {
    pub clip_bounds: [[f32; 4]; 2],
    pub clip_origin: [[i32; 4]; 2],
}

/// Compute dual-level toroidal Surface Cache clipmap bounds & integer origins anchored around `focus`.
pub fn compute_surface_cache_levels(wrc_c0_size: f32, focus: Vec3) -> SurfaceCacheClipmapState {
    let sc0_size = (wrc_c0_size * 0.5).clamp(4.0, 12.0);
    let sc1_size = sc0_size * 2.0;
    let sizes = [sc0_size, sc1_size];
    let mut clip_bounds = [[0.0f32; 4]; 2];
    let mut clip_origin = [[0i32; 4]; 2];
    let half_cells = (SC_GRID_DIM / 2) as i32;
    for (lvl, &world_size) in sizes.iter().enumerate() {
        let s = (world_size / (SC_GRID_DIM as f32)).max(1e-4);
        let ox = (focus.x / s).floor() as i32 - half_cells;
        let oy = (focus.y / s).floor() as i32 - half_cells;
        let oz = (focus.z / s).floor() as i32 - half_cells;
        clip_origin[lvl] = [ox, oy, oz, 0];
        clip_bounds[lvl] = [ox as f32 * s, oy as f32 * s, oz as f32 * s, world_size];
    }
    SurfaceCacheClipmapState {
        clip_bounds,
        clip_origin,
    }
}

pub struct SurfaceCacheTargets {
    pub indirection_buf: wgpu::Buffer,
    pub patch_geom_buf: wgpu::Buffer,
    pub patch_irrad_buf: wgpu::Buffer,
    pub free_list_buf: wgpu::Buffer,
    pub pool_state_buf: wgpu::Buffer,
    pub trace_queue_buf: wgpu::Buffer,
    pub indirect_args_buf: wgpu::Buffer,
}

impl SurfaceCacheTargets {
    #[inline(never)]
    pub fn new(device: &wgpu::Device) -> Self {
        let indir_init = vec![u32::MAX; SC_TOTAL_CELLS as usize];
        let indirection_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sc_indirection"),
                contents: bytemuck::cast_slice(&indir_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        );
        let geom_zero = vec![0u8; (SC_MAX_PATCHES as usize) * 32];
        let patch_geom_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sc_patch_geom"),
                contents: &geom_zero,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        );
        let irrad_zero = vec![0u8; (SC_MAX_PATCHES as usize) * (SC_PATCH_VEC4_STRIDE as usize) * 16];
        let patch_irrad_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sc_patch_irrad"),
                contents: &irrad_zero,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        );
        let free_init: Vec<u32> = (0..SC_MAX_PATCHES).collect();
        let free_list_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sc_free_list"),
                contents: bytemuck::cast_slice(&free_init),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let pool_state_init: [u32; 4] = [SC_MAX_PATCHES, 0u32, 0u32, 0u32];
        let pool_state_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sc_pool_state"),
                contents: bytemuck::cast_slice(&pool_state_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        );
        let trace_queue_init = vec![0u32; SC_TRACE_QUEUE_WORDS as usize];
        let trace_queue_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sc_trace_queue"),
                contents: bytemuck::cast_slice(&trace_queue_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        );
        let indirect_args_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sc_indirect_args"),
                contents: bytemuck::cast_slice(&[1u32, 1u32, 1u32, 0u32]),
                usage: wgpu::BufferUsages::STORAGE | engine_gpu::context::INDIRECT_USAGE,
            },
        );

        Self {
            indirection_buf,
            patch_geom_buf,
            patch_irrad_buf,
            free_list_buf,
            pool_state_buf,
            trace_queue_buf,
            indirect_args_buf,
        }
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn tex_2d_unfilterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn tex_2d_uint_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex_3d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

pub struct SurfaceCachePipelines {
    pub evict_pipeline: wgpu::ComputePipeline,
    pub evict_bg: wgpu::BindGroup,
    pub alloc_vis_bgl: wgpu::BindGroupLayout,
    pub alloc_vis_layout_key: LayoutKey,
    pub alloc_vis_pipeline: wgpu::ComputePipeline,
    pub schedule_dirty_pipeline: wgpu::ComputePipeline,
    pub schedule_pending_pipeline: wgpu::ComputePipeline,
    pub schedule_refresh_pipeline: wgpu::ComputePipeline,
    pub schedule_bg: wgpu::BindGroup,
    pub prep_ind_pipeline: wgpu::ComputePipeline,
    pub prep_ind_bg: wgpu::BindGroup,
    pub patch_trace_bgl: wgpu::BindGroupLayout,
    pub patch_trace_layout_key: LayoutKey,
    pub patch_trace_pipeline: wgpu::ComputePipeline,
    pub alloc_bounce_pipeline: wgpu::ComputePipeline,
    pub alloc_bounce_bg: wgpu::BindGroup,
    pub u_buf: wgpu::Buffer,
    pub u_pid: PhysicalId,
    pub gi_inval_u_buf: wgpu::Buffer,
}

impl SurfaceCachePipelines {
    #[inline(never)]
    pub fn new(device: &wgpu::Device, targets: &SurfaceCacheTargets, wgsl_src: &str) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("surface_cache_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sc_u_clipmap"),
            size: std::mem::size_of::<SurfaceCacheUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gi_inval_u_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("gi_inval_u"),
                contents: bytemuck::bytes_of(&GiInvalidationUniform::default()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            },
        );

        // Pass 1: cs_sc_evict (2 Uniforms, 5/8 SB)
        let evict_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sc_evict_bgl"),
            entries: &[
                uniform_entry(3),
                storage_entry(9, false),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
                storage_entry(13, false),
                uniform_entry(26),
            ],
        });
        let evict_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sc_evict_pl"),
            bind_group_layouts: &[&evict_bgl],
            push_constant_ranges: &[],
        });
        let evict_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_evict_pipeline"),
            layout: Some(&evict_pl),
            module: &shader,
            entry_point: Some("cs_sc_evict"),
            compilation_options: Default::default(),
            cache: None,
        });
        let evict_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_evict_bg"),
            layout: &evict_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: targets.indirection_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: targets.patch_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: targets.patch_irrad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: targets.free_list_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: targets.pool_state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 26, resource: gi_inval_u_buf.as_entire_binding() },
            ],
        });

        // Pass 2: cs_sc_alloc_visible (6/8 SB, 3/16 Tex)
        let alloc_vis_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sc_alloc_vis_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(3),
                tex_2d_unfilterable_entry(5),
                tex_2d_unfilterable_entry(6),
                storage_entry(9, false),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
                storage_entry(13, false),
                storage_entry(20, true),
                tex_2d_uint_entry(27),
            ],
        });
        let alloc_vis_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sc_alloc_vis_pl"),
            bind_group_layouts: &[&alloc_vis_bgl],
            push_constant_ranges: &[],
        });
        let alloc_vis_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_alloc_vis_pipeline"),
            layout: Some(&alloc_vis_pl),
            module: &shader,
            entry_point: Some("cs_sc_alloc_visible"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 3A/3B: cs_sc_schedule_dirty & cs_sc_schedule_refresh (4/8 SB)
        let schedule_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sc_schedule_bgl"),
            entries: &[
                uniform_entry(3),
                storage_entry(10, false),
                storage_entry(13, false),
                storage_entry(14, false),
                storage_entry(23, true),
            ],
        });
        let schedule_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sc_schedule_pl"),
            bind_group_layouts: &[&schedule_bgl],
            push_constant_ranges: &[],
        });
        let schedule_dirty_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_schedule_dirty_pipeline"),
            layout: Some(&schedule_pl),
            module: &shader,
            entry_point: Some("cs_sc_schedule_dirty"),
            compilation_options: Default::default(),
            cache: None,
        });
        let schedule_pending_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_schedule_pending_pipeline"),
            layout: Some(&schedule_pl),
            module: &shader,
            entry_point: Some("cs_sc_schedule_pending"),
            compilation_options: Default::default(),
            cache: None,
        });
        let schedule_refresh_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_schedule_refresh_pipeline"),
            layout: Some(&schedule_pl),
            module: &shader,
            entry_point: Some("cs_sc_schedule_refresh"),
            compilation_options: Default::default(),
            cache: None,
        });
        let schedule_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_schedule_bg"),
            layout: &schedule_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: targets.patch_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: targets.pool_state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: targets.trace_queue_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: targets.patch_irrad_buf.as_entire_binding() },
            ],
        });

        // Pass 3C: cs_sc_prepare_indirect (3/8 SB)
        let prep_ind_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sc_prep_ind_bgl"),
            entries: &[
                uniform_entry(3),
                storage_entry(13, false),
                storage_entry(14, false),
                storage_entry(15, false),
            ],
        });
        let prep_ind_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sc_prep_ind_pl"),
            bind_group_layouts: &[&prep_ind_bgl],
            push_constant_ranges: &[],
        });
        let prep_ind_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_prep_ind_pipeline"),
            layout: Some(&prep_ind_pl),
            module: &shader,
            entry_point: Some("cs_sc_prepare_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let prep_ind_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_prep_ind_bg"),
            layout: &prep_ind_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: targets.pool_state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: targets.trace_queue_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: targets.indirect_args_buf.as_entire_binding() },
            ],
        });

        // Pass 4: cs_sc_patch_trace (strictly 8/8 SB, 1 Tex)
        let patch_trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sc_patch_trace_bgl"),
            entries: &[
                uniform_entry(1),
                uniform_entry(2),
                uniform_entry(3),
                uniform_entry(4),
                tex_3d_filterable_entry(7),
                sampler_entry(8),
                storage_entry(11, false),
                storage_entry(14, false),
                storage_entry(16, true),
                storage_entry(17, true),
                storage_entry(18, true),
                storage_entry(19, true),
                storage_entry(20, true),
                storage_entry(22, true),
                uniform_entry(24),
                uniform_entry(25),
            ],
        });
        let patch_trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sc_patch_trace_pl"),
            bind_group_layouts: &[&patch_trace_bgl],
            push_constant_ranges: &[],
        });
        let patch_trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_patch_trace_pipeline"),
            layout: Some(&patch_trace_pl),
            module: &shader,
            entry_point: Some("cs_sc_patch_trace"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 4B: cs_sc_alloc_bounce (6/8 SB)
        let alloc_bounce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sc_alloc_bounce_bgl"),
            entries: &[
                uniform_entry(3),
                storage_entry(9, false),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
                storage_entry(13, false),
                storage_entry(21, true),
            ],
        });
        let alloc_bounce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sc_alloc_bounce_pl"),
            bind_group_layouts: &[&alloc_bounce_bgl],
            push_constant_ranges: &[],
        });
        let alloc_bounce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sc_alloc_bounce_pipeline"),
            layout: Some(&alloc_bounce_pl),
            module: &shader,
            entry_point: Some("cs_sc_alloc_bounce"),
            compilation_options: Default::default(),
            cache: None,
        });
        let alloc_bounce_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_alloc_bounce_bg"),
            layout: &alloc_bounce_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: targets.indirection_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: targets.patch_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: targets.patch_irrad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: targets.free_list_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: targets.pool_state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: targets.trace_queue_buf.as_entire_binding() },
            ],
        });

        Self {
            evict_pipeline,
            evict_bg,
            alloc_vis_bgl,
            alloc_vis_layout_key: LayoutKey::next(),
            alloc_vis_pipeline,
            schedule_dirty_pipeline,
            schedule_pending_pipeline,
            schedule_refresh_pipeline,
            schedule_bg,
            prep_ind_pipeline,
            prep_ind_bg,
            patch_trace_bgl,
            patch_trace_layout_key: LayoutKey::next(),
            patch_trace_pipeline,
            alloc_bounce_pipeline,
            alloc_bounce_bg,
            u_buf,
            u_pid: PhysicalId::next(),
            gi_inval_u_buf,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn make_sc_alloc_vis_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cam_buf: &wgpu::Buffer,
    sc_u_buf: &wgpu::Buffer,
    gbuf_depth: &wgpu::TextureView,
    gbuf_normal: &wgpu::TextureView,
    gbuf_instance: &wgpu::TextureView,
    instances_buf: &wgpu::Buffer,
    targets: &SurfaceCacheTargets,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sc_alloc_vis_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: sc_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(gbuf_depth) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(gbuf_normal) },
            wgpu::BindGroupEntry { binding: 9, resource: targets.indirection_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: targets.patch_geom_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 11, resource: targets.patch_irrad_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 12, resource: targets.free_list_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 13, resource: targets.pool_state_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 20, resource: instances_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 27, resource: wgpu::BindingResource::TextureView(gbuf_instance) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub fn make_sc_patch_trace_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    style_buf: &wgpu::Buffer,
    lighting_buf: &wgpu::Buffer,
    sc_u_buf: &wgpu::Buffer,
    wrc_u_buf: &wgpu::Buffer,
    prev_clipmap_sh: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    targets: &SurfaceCacheTargets,
    bvh_nodes: &wgpu::Buffer,
    clusters: &wgpu::Buffer,
    sub_buckets: &wgpu::Buffer,
    sub_surfel_cards: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    wrc_lights_u: &wgpu::Buffer,
    wrc_emissive_u: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sc_patch_trace_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: style_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: lighting_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: sc_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wrc_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(prev_clipmap_sh) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 11, resource: targets.patch_irrad_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 14, resource: targets.trace_queue_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 16, resource: bvh_nodes.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: clusters.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 18, resource: sub_buckets.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 19, resource: sub_surfel_cards.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 20, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 22, resource: targets.patch_geom_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 24, resource: wrc_lights_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 25, resource: wrc_emissive_u.as_entire_binding() },
        ],
    })
}
