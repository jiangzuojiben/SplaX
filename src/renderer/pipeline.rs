use crate::camera::{CameraUniform, OrbitCamera};
use crate::footprint_atlas::{ATLAS_HEIGHT, ATLAS_WIDTH, generate_footprint_atlas};
use crate::palette::{PalettePreset, PaletteUniform, generate_blue_noise_64};
use crate::renderer::radix_sort::{
    GpuRadixSorter, RADIX_BLOCK_SIZE, cpu_counting_sort_back_to_front,
};
use crate::renderer::settings::{RenderSettings, SortMode, StyleUniform};
use crate::renderer::targets::VirtualTargets;
use crate::splat::types::{ProjectedSplat, SplatGpu, WorldBuffer};
use bytemuck::{Pod, Zeroable};
use std::path::Path;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

pub struct SplatRenderer {
    _surface_format: wgpu::TextureFormat,
    targets: VirtualTargets,

    // Uniform buffers
    cam_buf: wgpu::Buffer,
    style_buf: wgpu::Buffer,
    palette_buf: wgpu::Buffer,

    // Splat storage buffers (reallocated when world capacity grows)
    raw_splats_buf: wgpu::Buffer,
    projected_buf: wgpu::Buffer,
    sort_keys_buf: wgpu::Buffer,
    sort_vals_buf: wgpu::Buffer,
    draw_indirect_buf: wgpu::Buffer,
    splat_count: u32,
    padded_count: u32,
    capacity_padded: u32,
    cpu_splats: Vec<SplatGpu>,
    cpu_sorted_indices: Vec<u32>,
    pub last_visible_estimate: u32,

    // Static textures (2D SDF Footprint Atlas + 64x64 Blue Noise)
    _footprint_tex: wgpu::Texture,
    footprint_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    _blue_noise_tex: wgpu::Texture,
    blue_noise_view: wgpu::TextureView,

    // Pipelines & layouts
    project_bgl: wgpu::BindGroupLayout,
    project_pipeline: wgpu::ComputePipeline,
    project_bg: wgpu::BindGroup,

    radix_sorter: GpuRadixSorter,

    raster_bgl: wgpu::BindGroupLayout,
    raster_pipeline: wgpu::RenderPipeline,
    raster_bg: wgpu::BindGroup,

    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::RenderPipeline,
    export_resolve_pipeline: wgpu::RenderPipeline,
    resolve_bg: wgpu::BindGroup,
}

impl SplatRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        win_w: u32,
        win_h: u32,
        pixel_scale: u32,
        initial_world: &WorldBuffer,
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

        let draw_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("draw_indirect_args"),
            size: std::mem::size_of::<DrawIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Upload 2D SDF Footprint Atlas (512x256 R8Unorm)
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

        // Upload 64x64 Blue-Noise LUT (R8Unorm)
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

        // --- Pass 1: Compute Projection Pipeline ---
        let project_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("project_splats_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../shaders/project_splats.wgsl").into(),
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

        // --- Pass 2: GPU Radix Sorter ---
        let mut radix_sorter = GpuRadixSorter::new(device);

        // --- Pass 3: Virtual Canvas MRT Splat Rasterization Pipeline ---
        let raster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../shaders/splat_raster.wgsl").into(),
            ),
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
                    // RT0: Albedo / Color + Alpha (alpha-blended back-to-front)
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::COLOR_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    // RT1: Normal + KindID (replace — never corrupt integer kind_id!)
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::NORMAL_KIND_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    // RT2: Linear Depth + RampID (replace)
                    Some(wgpu::ColorTargetState {
                        format: VirtualTargets::DEPTH_RAMP_FORMAT,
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

        // --- Pass 4: Pixel-Art Resolve (Relighting + Outlines + Dither + Palette) ---
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pixel_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../shaders/pixel_resolve.wgsl").into(),
            ),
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
        let resolve_pipeline = make_resolve_pipe("resolve_swapchain_pipeline", surface_format);
        let export_resolve_pipeline =
            make_resolve_pipe("resolve_export_pipeline", wgpu::TextureFormat::Rgba8UnormSrgb);

        // Allocate initial splat buffers & bind groups
        let padded = GpuRadixSorter::padded_count(initial_world.splats.len());
        let (raw_splats_buf, projected_buf, sort_keys_buf, sort_vals_buf) =
            allocate_splat_buffers(device, padded);
        if !initial_world.splats.is_empty() {
            queue.write_buffer(&raw_splats_buf, 0, bytemuck::cast_slice(&initial_world.splats));
        }

        radix_sorter.prepare(device, queue, &sort_keys_buf, &sort_vals_buf, padded);

        let project_bg = make_project_bg(
            device,
            &project_bgl,
            &cam_buf,
            &style_buf,
            &raw_splats_buf,
            &projected_buf,
            &sort_keys_buf,
            &sort_vals_buf,
            &draw_indirect_buf,
        );
        let raster_bg = make_raster_bg(
            device,
            &raster_bgl,
            &cam_buf,
            &style_buf,
            &projected_buf,
            &sort_vals_buf,
            &footprint_view,
            &atlas_sampler,
        );
        let resolve_bg = make_resolve_bg(
            device,
            &resolve_bgl,
            &cam_buf,
            &style_buf,
            &palette_buf,
            &targets,
            &blue_noise_view,
        );

        Self {
            _surface_format: surface_format,
            targets,
            cam_buf,
            style_buf,
            palette_buf,
            raw_splats_buf,
            projected_buf,
            sort_keys_buf,
            sort_vals_buf,
            draw_indirect_buf,
            splat_count: initial_world.splats.len() as u32,
            padded_count: padded,
            capacity_padded: padded,
            cpu_splats: initial_world.splats.clone(),
            cpu_sorted_indices: Vec::with_capacity(initial_world.splats.len()),
            last_visible_estimate: initial_world.splats.len() as u32,
            _footprint_tex: footprint_tex,
            footprint_view,
            atlas_sampler,
            _blue_noise_tex: blue_noise_tex,
            blue_noise_view,
            project_bgl,
            project_pipeline,
            project_bg,
            radix_sorter,
            raster_bgl,
            raster_pipeline,
            raster_bg,
            resolve_bgl,
            resolve_pipeline,
            export_resolve_pipeline,
            resolve_bg,
        }
    }

    pub fn virtual_size(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    pub fn splat_count(&self) -> u32 {
        self.splat_count
    }

    /// Resize virtual low-res MRT targets whenever window dimensions or `pixel_scale` change.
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

    /// Upload a new or re-baked `WorldBuffer` to GPU storage buffers.
    pub fn upload_world(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &WorldBuffer) {
        let count = world.splats.len();
        let padded = GpuRadixSorter::padded_count(count);
        self.splat_count = count as u32;
        self.padded_count = padded;
        self.cpu_splats = world.splats.clone();

        if padded > self.capacity_padded {
            let (raw, proj, keys, vals) = allocate_splat_buffers(device, padded);
            self.raw_splats_buf = raw;
            self.projected_buf = proj;
            self.sort_keys_buf = keys;
            self.sort_vals_buf = vals;
            self.capacity_padded = padded;

            self.project_bg = make_project_bg(
                device,
                &self.project_bgl,
                &self.cam_buf,
                &self.style_buf,
                &self.raw_splats_buf,
                &self.projected_buf,
                &self.sort_keys_buf,
                &self.sort_vals_buf,
                &self.draw_indirect_buf,
            );
            self.raster_bg = make_raster_bg(
                device,
                &self.raster_bgl,
                &self.cam_buf,
                &self.style_buf,
                &self.projected_buf,
                &self.sort_vals_buf,
                &self.footprint_view,
                &self.atlas_sampler,
            );
        }

        if count > 0 {
            queue.write_buffer(&self.raw_splats_buf, 0, bytemuck::cast_slice(&world.splats));
        }
        self.radix_sorter.prepare(
            device,
            queue,
            &self.sort_keys_buf,
            &self.sort_vals_buf,
            padded,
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

    /// Encode Passes 1..4 (Compute Projection -> Sort -> Virtual Canvas MRT Raster -> Pixel Resolve).
    pub fn encode_frame(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        camera: &OrbitCamera,
        settings: &RenderSettings,
        elapsed_time: f32,
    ) {
        let (vw, vh) = self.virtual_size();
        let cam_u = camera.build_uniform(vw, vh, elapsed_time);
        let style_u = settings.to_uniform(self.splat_count, self.padded_count);
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&cam_u));
        queue.write_buffer(&self.style_buf, 0, bytemuck::bytes_of(&style_u));

        // Reset indirect draw args (vertex_count = 6, instance_count = 0)
        let reset_args = DrawIndirectArgs {
            vertex_count: 6,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        queue.write_buffer(&self.draw_indirect_buf, 0, bytemuck::bytes_of(&reset_args));

        // Pass 1: Compute GPU animation, frustum culling, 3D->2D covariance projection
        if self.splat_count > 0 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("project_splats_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.project_pipeline);
            cpass.set_bind_group(0, &self.project_bg, &[]);
            let groups = self.padded_count.div_ceil(RADIX_BLOCK_SIZE);
            cpass.dispatch_workgroups(groups, 1, 1);
        }

        // Pass 2: Depth sorting (Full GPU WGSL Radix Sort OR Milestone-1 CPU Counting Sort)
        let cpu_draw_count = match settings.sort_mode {
            SortMode::GpuRadix => {
                if self.splat_count > 0 {
                    self.radix_sorter.encode_sort(encoder, self.padded_count);
                }
                self.last_visible_estimate = self.splat_count;
                None
            }
            SortMode::CpuCounting => {
                let visible = cpu_counting_sort_back_to_front(
                    &self.cpu_splats,
                    camera,
                    vw,
                    vh,
                    &mut self.cpu_sorted_indices,
                );
                if visible > 0 {
                    queue.write_buffer(
                        &self.sort_vals_buf,
                        0,
                        bytemuck::cast_slice(&self.cpu_sorted_indices[..visible as usize]),
                    );
                }
                self.last_visible_estimate = visible;
                Some(visible)
            }
        };

        // Pass 3: Low-Res Virtual Pixel Canvas MRT Splat Rasterization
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
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if self.splat_count > 0 {
                rpass.set_pipeline(&self.raster_pipeline);
                rpass.set_bind_group(0, &self.raster_bg, &[]);
                match cpu_draw_count {
                    Some(n) => {
                        if n > 0 {
                            rpass.draw(0..6, 0..n);
                        }
                    }
                    None => rpass.draw_indirect(&self.draw_indirect_buf, 0),
                }
            }
        }

        // Pass 4: Fullscreen Pixel-Art Resolve (Live Sun + Outlines + Dither + Palette + Crisp Upscale)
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

    /// Export the current virtual MRT frame to a crisp PNG at either native 1:1 virtual pixel
    /// resolution (`scale = 1`) or integer-upscaled resolution (`scale = pixel_scale`).
    pub fn export_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
        upscale: u32,
    ) -> Result<(u32, u32), String> {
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
}

fn allocate_splat_buffers(
    device: &wgpu::Device,
    padded_n: u32,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let n = padded_n.max(RADIX_BLOCK_SIZE) as u64;
    let raw = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("raw_splats_buf"),
        size: n * std::mem::size_of::<SplatGpu>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let proj = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("projected_splats_buf"),
        size: n * std::mem::size_of::<ProjectedSplat>() as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let keys = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_keys_buf"),
        size: n * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let vals = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_vals_buf"),
        size: n * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (raw, proj, keys, vals)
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
    use crate::palette::builtin_palettes;
    use crate::splat::baker::{bake_scene_script, preset_floating_island, preset_retro_monolith};
    use crate::splat::loader::load_asset_from_path;

    #[test]
    fn headless_full_pipeline_renders_and_exports_png() {
        let instance = wgpu::Instance::default();
        let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })) {
            Some(a) => a,
            None => {
                eprintln!("Skipping headless pipeline render test: no GPU adapter");
                return;
            }
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor::default(),
            None,
        ))
        .expect("request_device");

        // Also validate bundled RON & JSON scene scripts parse and bake cleanly
        for script_path in ["scenes/floating_island.ron", "scenes/retro_monolith.json"] {
            let p = Path::new(script_path);
            if p.exists() {
                let (wb, script) = load_asset_from_path(p, Some(0.14)).expect(script_path);
                assert!(script.is_some());
                assert!(wb.splats.len() > 200, "{script_path} baked too few splats");
            }
        }

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        settings.pixel_scale = 3;

        let world = bake_scene_script(&preset_floating_island(), None);
        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(world.center(), world.radius());

        let mut renderer = SplatRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            960,
            600,
            settings.pixel_scale,
            &world,
            &palettes[0],
            &settings,
        );

        let dummy_target = device.create_texture(&wgpu::TextureDescriptor {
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
        let dummy_view = dummy_target.create_view(&wgpu::TextureViewDescriptor::default());

        // Test BOTH GPU Radix Sort and CPU Counting Sort
        for mode in [SortMode::GpuRadix, SortMode::CpuCounting] {
            settings.sort_mode = mode;
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode_frame(&queue, &mut encoder, &dummy_view, &camera, &settings, 1.2);
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::Maintain::Wait);
        }

        // Export crisp upscaled PNG for visual inspection
        let out_island = Path::new("target/test_floating_island.png");
        let (w, h) = renderer
            .export_png(&device, &queue, out_island, settings.pixel_scale)
            .expect("export island png");
        assert_eq!((w, h), (960, 600));

        // Verify exported PNG contains multiple distinct palette colors (not blank!)
        let img = image::open(out_island).expect("open exported png").to_rgba8();
        let mut unique = std::collections::HashSet::new();
        for px in img.pixels() {
            unique.insert([px[0], px[1], px[2]]);
        }
        assert!(
            unique.len() >= 8,
            "Rendered pixel-art image should have >=8 distinct palette colors, got {}",
            unique.len()
        );

        // Also render Retro Monolith Shrine with PICO-8 palette via GPU Radix Sort
        let world2 = bake_scene_script(&preset_retro_monolith(), None);
        settings.sort_mode = SortMode::GpuRadix;
        settings.background_srgb = world2.background;
        camera.frame_bounds(world2.center(), world2.radius());
        renderer.upload_world(&device, &queue, &world2);
        renderer.update_palette(&queue, &palettes[1], true);

        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode_frame(&queue, &mut encoder, &dummy_view, &camera, &settings, 0.8);
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::Maintain::Wait);

        let out_monolith = Path::new("target/test_retro_monolith.png");
        renderer
            .export_png(&device, &queue, out_monolith, settings.pixel_scale)
            .expect("export monolith png");
    }
}
