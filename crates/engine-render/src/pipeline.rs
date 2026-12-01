use crate::radix_sort::{
    GpuRadixSorter, RADIX_BLOCK_SIZE, cpu_counting_sort_back_to_front,
};
use crate::settings::{RenderSettings, SortMode, StyleUniform};
use crate::targets::VirtualTargets;
use engine_core::camera::{CameraUniform, OrbitCamera};
use engine_core::palette::{PalettePreset, PaletteUniform, generate_blue_noise_64};
use engine_gpu::splat_pool::GpuSplatPool;
use engine_splat::footprint_atlas::{ATLAS_HEIGHT, ATLAS_WIDTH, generate_footprint_atlas};
use engine_splat::types::SplatGpu;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Result of a 1x1 GPU pixel pick on the virtual MRT targets.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PixelPickResult {
    pub pixel: [u32; 2],
    pub hit: bool,
    /// Exact 64-bit ECS `EntityId` (0 if unset / legacy untagged buffer).
    pub entity_id: u64,
    pub kind_id: u16,
    pub ramp_id: u8,
    pub linear_depth: f32,
    pub world_normal: [f32; 3],
}

/// Pure WebGPU Pixel Gaussian Splat renderer decoupled from `winit` and `egui`.
/// Consumes `&GpuSplatPool` zero-copy (shared seamlessly with `engine-physics-mpm`).
pub struct SplatRenderer {
    output_format: wgpu::TextureFormat,
    targets: VirtualTargets,

    cam_buf: wgpu::Buffer,
    style_buf: wgpu::Buffer,
    palette_buf: wgpu::Buffer,

    _footprint_tex: wgpu::Texture,
    footprint_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    _blue_noise_tex: wgpu::Texture,
    blue_noise_view: wgpu::TextureView,

    project_bgl: wgpu::BindGroupLayout,
    project_pipeline: wgpu::ComputePipeline,
    project_bg: Option<wgpu::BindGroup>,

    radix_sorter: GpuRadixSorter,

    raster_bgl: wgpu::BindGroupLayout,
    raster_pipeline: wgpu::RenderPipeline,
    raster_bg: Option<wgpu::BindGroup>,

    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::RenderPipeline,
    export_resolve_pipeline: wgpu::RenderPipeline,
    resolve_bg: wgpu::BindGroup,

    bound_pool_generation: u64,
    bound_padded_count: u32,
    cpu_sort_staging_buf: wgpu::Buffer,
    cpu_sort_staging_cap: u32,
    cpu_sorted_indices: Vec<u32>,
    pub last_visible_estimate: u32,
}

impl SplatRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        win_w: u32,
        win_h: u32,
        pixel_scale: u32,
        initial_palette: &PalettePreset,
        settings: &RenderSettings,
    ) -> Self {
        let virt_w = (win_w / pixel_scale.max(1)).max(32);
        let virt_h = (win_h / pixel_scale.max(1)).max(32);
        let targets = VirtualTargets::new(device, virt_w, virt_h);

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cam_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let style_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("style_uniform"),
            size: std::mem::size_of::<StyleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let palette_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette_uniform"),
            size: std::mem::size_of::<PaletteUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pal_u = initial_palette.to_uniform(settings.use_color_ramps);
        queue.write_buffer(&palette_buf, 0, bytemuck::bytes_of(&pal_u));

        // 2D SDF Footprint Atlas (512x256 R8Unorm)
        let atlas_bytes = generate_footprint_atlas();
        let footprint_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("footprint_sdf_atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_WIDTH,
                height: ATLAS_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &footprint_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_WIDTH),
                rows_per_image: Some(ATLAS_HEIGHT),
            },
            wgpu::Extent3d {
                width: ATLAS_WIDTH,
                height: ATLAS_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        let footprint_view = footprint_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("footprint_atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        // 64x64 Blue-Noise LUT
        let bn_bytes = generate_blue_noise_64();
        let blue_noise_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blue_noise_64"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &blue_noise_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bn_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(64),
                rows_per_image: Some(64),
            },
            wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
        );
        let blue_noise_view = blue_noise_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Pass 1: Compute Projection
        let project_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("project_splats_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/project_splats.wgsl").into(),
            ),
        });
        let project_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("project_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(5, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(6, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(7, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(8, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let project_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("project_layout"),
            bind_group_layouts: &[&project_bgl],
            push_constant_ranges: &[],
        });
        let project_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("project_splats_pipeline"),
            layout: Some(&project_layout),
            module: &project_shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 2: GPU Radix Sort
        let radix_sorter = GpuRadixSorter::new(device);

        // Pass 3: Virtual Canvas MRT Splat Rasterization
        let raster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/splat_raster.wgsl").into()),
        });
        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raster_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
                storage_entry(3, wgpu::ShaderStages::VERTEX, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let raster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raster_layout"),
            bind_group_layouts: &[&raster_bgl],
            push_constant_ranges: &[],
        });
        let raster_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splat_raster_pipeline"),
            layout: Some(&raster_layout),
            vertex: wgpu::VertexState {
                module: &raster_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &raster_shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::COLOR_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::NORMAL_KIND_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::DEPTH_RAMP_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::ENTITY_ID_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Pass 4: Pixel-Art Resolve
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pixel_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/pixel_resolve.wgsl").into()),
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                tex_unfilterable_entry(3),
                tex_unfilterable_entry(4),
                tex_unfilterable_entry(5),
                tex_unfilterable_entry(6),
            ],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resolve_layout"),
            bind_group_layouts: &[&resolve_bgl],
            push_constant_ranges: &[],
        });
        let make_resolve_pipe = |label: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&resolve_layout),
                vertex: wgpu::VertexState {
                    module: &resolve_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &resolve_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let resolve_pipeline = make_resolve_pipe("resolve_output_pipeline", output_format);
        let export_resolve_pipeline =
            make_resolve_pipe("resolve_export_pipeline", wgpu::TextureFormat::Rgba8UnormSrgb);

        let resolve_bg = make_resolve_bg(
            device,
            &resolve_bgl,
            &cam_buf,
            &style_buf,
            &palette_buf,
            &targets,
            &blue_noise_view,
        );

        let cpu_sort_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cpu_sort_staging"),
            size: (RADIX_BLOCK_SIZE as u64) * 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            output_format,
            targets,
            cam_buf,
            style_buf,
            palette_buf,
            _footprint_tex: footprint_tex,
            footprint_view,
            atlas_sampler,
            _blue_noise_tex: blue_noise_tex,
            blue_noise_view,
            project_bgl,
            project_pipeline,
            project_bg: None,
            radix_sorter,
            raster_bgl,
            raster_pipeline,
            raster_bg: None,
            resolve_bgl,
            resolve_pipeline,
            export_resolve_pipeline,
            resolve_bg,
            bound_pool_generation: 0,
            bound_padded_count: 0,
            cpu_sort_staging_buf,
            cpu_sort_staging_cap: RADIX_BLOCK_SIZE,
            cpu_sorted_indices: Vec::new(),
            last_visible_estimate: 0,
        }
    }

    pub fn virtual_size(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }

    pub fn ensure_virtual_size(
        &mut self,
        device: &wgpu::Device,
        win_w: u32,
        win_h: u32,
        pixel_scale: u32,
    ) {
        let vw = (win_w / pixel_scale.max(1)).max(32);
        let vh = (win_h / pixel_scale.max(1)).max(32);
        if vw == self.targets.width && vh == self.targets.height {
            return;
        }
        self.targets = VirtualTargets::new(device, vw, vh);
        self.resolve_bg = make_resolve_bg(
            device,
            &self.resolve_bgl,
            &self.cam_buf,
            &self.style_buf,
            &self.palette_buf,
            &self.targets,
            &self.blue_noise_view,
        );
    }

    pub fn update_palette(
        &self,
        queue: &wgpu::Queue,
        palette: &PalettePreset,
        use_color_ramps: bool,
    ) {
        let u = palette.to_uniform(use_color_ramps);
        queue.write_buffer(&self.palette_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Rebind cached BindGroups & RadixSorter whenever `pool.generation` or `padded_count` changed.
    fn sync_pool_bindings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuSplatPool,
    ) {
        if self.bound_pool_generation == pool.generation
            && self.bound_padded_count == pool.padded_count
            && self.project_bg.is_some()
        {
            return;
        }
        self.radix_sorter.prepare(
            device,
            queue,
            &pool.sort_keys_buf,
            &pool.sort_vals_buf,
            pool.padded_count,
        );
        self.project_bg = Some(make_project_bg(
            device,
            &self.project_bgl,
            &self.cam_buf,
            &self.style_buf,
            pool.active_splats_buf(),
            &pool.projected_buf,
            &pool.sort_keys_buf,
            &pool.sort_vals_buf,
            &pool.draw_indirect_buf,
            &pool.instances_buf,
            &pool.splat_instance_ids_buf,
        ));
        self.raster_bg = Some(make_raster_bg(
            device,
            &self.raster_bgl,
            &self.cam_buf,
            &self.style_buf,
            &pool.projected_buf,
            &pool.sort_vals_buf,
            &self.footprint_view,
            &self.atlas_sampler,
        ));
        self.bound_pool_generation = pool.generation;
        self.bound_padded_count = pool.padded_count;
    }

    /// Encode Passes 1..4 reading directly from `&GpuSplatPool` (zero-copy with MPM).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        pool: &GpuSplatPool,
        cpu_splats_for_cpu_sort: &[SplatGpu],
        camera: &OrbitCamera,
        settings: &RenderSettings,
        elapsed_time: f32,
    ) {
        self.sync_pool_bindings(device, queue, pool);

        let (vw, vh) = self.virtual_size();
        let cam_u = camera.build_uniform(vw, vh, elapsed_time);
        let style_u = settings.to_uniform(pool.splat_count, pool.padded_count);
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));
        queue.write_buffer(&self.style_buf, 0, bytemuck::bytes_of(&style_u));
        pool.reset_draw_indirect(queue);

        if pool.splat_count > 0 {
            if let Some(ref bg) = self.project_bg {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("project_splats_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.project_pipeline);
                cpass.set_bind_group(0, bg, &[]);
                let groups = pool.padded_count.div_ceil(RADIX_BLOCK_SIZE);
                cpass.dispatch_workgroups(groups, 1, 1);
            }
        }

        let cpu_draw_count = match settings.sort_mode {
            SortMode::GpuRadix => {
                if pool.splat_count > 0 {
                    self.radix_sorter.encode_sort(encoder, pool.padded_count);
                }
                self.last_visible_estimate = pool.splat_count;
                None
            }
            SortMode::CpuCounting => {
                let visible = cpu_counting_sort_back_to_front(
                    cpu_splats_for_cpu_sort,
                    &pool.instances_cpu,
                    &pool.splat_instance_ids_cpu,
                    camera,
                    vw,
                    vh,
                    &mut self.cpu_sorted_indices,
                );
                if visible > 0 {
                    if visible > self.cpu_sort_staging_cap {
                        let new_cap = visible.next_power_of_two().max(RADIX_BLOCK_SIZE);
                        self.cpu_sort_staging_buf =
                            device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("cpu_sort_staging"),
                                size: (new_cap as u64) * 4,
                                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            });
                        self.cpu_sort_staging_cap = new_cap;
                    }
                    let slice = &self.cpu_sorted_indices[..visible as usize];
                    let byte_len = (visible as u64) * 4;
                    queue.write_buffer(&self.cpu_sort_staging_buf, 0, bytemuck::cast_slice(slice));
                    // Copy AFTER project_splats_pass inside the command encoder so Pass 1 never clobbers CPU-sorted indices
                    encoder.copy_buffer_to_buffer(
                        &self.cpu_sort_staging_buf,
                        0,
                        &pool.sort_vals_buf,
                        0,
                        byte_len,
                    );
                }
                self.last_visible_estimate = visible;
                Some(visible)
            }
        };

        // Pass 3: Low-Res Virtual Pixel Canvas MRT Rasterization
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splat_raster_mrt_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.normal_kind_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.depth_ramp_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 1000.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.entity_id_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if pool.splat_count > 0 {
                if let Some(ref bg) = self.raster_bg {
                    rpass.set_pipeline(&self.raster_pipeline);
                    rpass.set_bind_group(0, bg, &[]);
                    match cpu_draw_count {
                        Some(n) => {
                            if n > 0 {
                                rpass.draw(0..6, 0..n);
                            }
                        }
                        None => rpass.draw_indirect(&pool.draw_indirect_buf, 0),
                    }
                }
            }
        }

        // Pass 4: Fullscreen Pixel-Art Resolve
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pixel_resolve_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.resolve_pipeline);
            rpass.set_bind_group(0, &self.resolve_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
    }

    /// Render the resolved image into an RGBA8 byte buffer (used by PNG export & contact sheets).
    pub fn render_resolved_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upscale: u32,
    ) -> (u32, u32, Vec<u8>) {
        let out_w = self.targets.width * upscale.max(1);
        let out_h = self.targets.height * upscale.max(1);

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("png_export_tex"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bpr = out_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_export_readback"),
            size: (padded_bpr * out_h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("png_export_encoder"),
        });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("png_export_resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.export_resolve_pipeline);
            rpass.set_bind_group(0, &self.resolve_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(out_h),
                },
            },
            wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);

        let mapped = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((out_w * out_h * 4) as usize);
        for row in 0..out_h {
            let start = (row * padded_bpr) as usize;
            pixels.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
        }
        drop(mapped);
        readback.unmap();
        (out_w, out_h, pixels)
    }

    pub fn export_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
        upscale: u32,
    ) -> Result<(u32, u32), String> {
        let (out_w, out_h, pixels) = self.render_resolved_rgba8(device, queue, upscale);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        image::save_buffer_with_format(
            path,
            &pixels,
            out_w,
            out_h,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )
        .map_err(|e| format!("Failed to save PNG: {e}"))?;
        Ok((out_w, out_h))
    }

    /// 1x1 GPU pixel pick reading exact `(normal, kind_id)` from RT1, `(depth, ramp_id)` from RT2,
    /// and exact 64-bit `EntityId` from RT3 (`Rg32Uint`).
    pub fn pick_virtual_pixel(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vx: u32,
        vy: u32,
    ) -> PixelPickResult {
        let x = vx.min(self.targets.width.saturating_sub(1));
        let y = vy.min(self.targets.height.saturating_sub(1));
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;

        let rb_nk = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick_rb_nk"),
            size: align,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_dr = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick_rb_dr"),
            size: align,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_ent = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick_rb_ent"),
            size: align,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        let one = wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let origin = wgpu::Origin3d { x, y, z: 0 };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.normal_kind_tex,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &rb_nk,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            one,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.depth_ramp_tex,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &rb_dr,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            one,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.entity_id_tex,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &rb_ent,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            one,
        );
        queue.submit(Some(encoder.finish()));

        let snk = rb_nk.slice(..);
        let sdr = rb_dr.slice(..);
        let sent = rb_ent.slice(..);
        snk.map_async(wgpu::MapMode::Read, |_| {});
        sdr.map_async(wgpu::MapMode::Read, |_| {});
        sent.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);

        let nk_bytes = snk.get_mapped_range();
        let dr_bytes = sdr.get_mapped_range();
        let ent_bytes = sent.get_mapped_range();

        let h0 = u16::from_le_bytes([nk_bytes[0], nk_bytes[1]]);
        let h1 = u16::from_le_bytes([nk_bytes[2], nk_bytes[3]]);
        let h2 = u16::from_le_bytes([nk_bytes[4], nk_bytes[5]]);
        let h3 = u16::from_le_bytes([nk_bytes[6], nk_bytes[7]]);
        let nx = f16_to_f32(h0);
        let ny = f16_to_f32(h1);
        let nz = f16_to_f32(h2);
        let kind_f = f16_to_f32(h3);

        let depth = f32::from_le_bytes(dr_bytes[0..4].try_into().unwrap());
        let ramp_f = f32::from_le_bytes(dr_bytes[4..8].try_into().unwrap());
        let ent_lo = u32::from_le_bytes(ent_bytes[0..4].try_into().unwrap());
        let ent_hi = u32::from_le_bytes(ent_bytes[4..8].try_into().unwrap());
        let entity_id = (ent_lo as u64) | ((ent_hi as u64) << 32);

        let hit = depth < 500.0 && (kind_f >= 0.5 || entity_id != 0);
        PixelPickResult {
            pixel: [x, y],
            hit,
            entity_id: if hit { entity_id } else { 0 },
            kind_id: if hit { kind_f.round().max(0.0) as u16 } else { 0 },
            ramp_id: if hit { ramp_f.round().clamp(0.0, 255.0) as u8 } else { 0 },
            linear_depth: if hit { depth } else { 0.0 },
            world_normal: [nx, ny, nz],
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_unfilterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_project_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    raw: &wgpu::Buffer,
    proj: &wgpu::Buffer,
    keys: &wgpu::Buffer,
    vals: &wgpu::Buffer,
    indirect: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    splat_inst_ids: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("project_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: raw.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: proj.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: keys.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: vals.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: indirect.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: splat_inst_ids.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_raster_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    proj: &wgpu::Buffer,
    vals: &wgpu::Buffer,
    atlas_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raster_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: proj.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: vals.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(atlas_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_resolve_bg(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    cam: &wgpu::Buffer,
    style: &wgpu::Buffer,
    palette: &wgpu::Buffer,
    targets: &VirtualTargets,
    blue_noise_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("resolve_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: style.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: palette.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.color_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&targets.normal_kind_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&targets.depth_ramp_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(blue_noise_view) },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::palette::builtin_palettes;
    use engine_gpu::context::GpuContext;
    use engine_splat::baker::{bake_scene_script, preset_floating_island};

    #[test]
    fn headless_full_pipeline_renders_and_picks_pixel() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 3;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut pool = GpuSplatPool::new(&gpu.device, world.splats.len());
        pool.upload_rest(&gpu.device, &gpu.queue, &world.splats);

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            960,
            600,
            settings.pixel_scale,
            &palettes[0],
            &settings,
        );

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_target"),
            size: wgpu::Extent3d {
                width: 960,
                height: 600,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_view = dummy.create_view(&Default::default());

        for mode in [SortMode::GpuRadix, SortMode::CpuCounting] {
            settings.sort_mode = mode;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &dummy_view,
                &pool,
                &world.splats,
                &camera,
                &settings,
                1.0,
            );
            gpu.queue.submit(Some(encoder.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        }

        // Verify exact GPU pixel pick at center hits the island
        let (vw, vh) = renderer.virtual_size();
        let pick = renderer.pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(pick.hit, "Center pixel should hit the framed Floating Island");
        assert!(pick.kind_id > 0);

        // Verify rest -> live GPU buffer copy + switch works seamlessly
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut encoder);
        pool.set_use_live(true);
        settings.sort_mode = SortMode::GpuRadix;
        renderer.encode_frame(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &dummy_view,
            &pool,
            &world.splats,
            &camera,
            &settings,
            1.0,
        );
        gpu.queue.submit(Some(encoder.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);

        let (_, _, pixels) = renderer.render_resolved_rgba8(&gpu.device, &gpu.queue, 1);
        let mut unique = std::collections::HashSet::new();
        for chunk in pixels.chunks_exact(4) {
            unique.insert([chunk[0], chunk[1], chunk[2]]);
        }
        assert!(unique.len() >= 8);
    }
}
