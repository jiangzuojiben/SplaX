//! Lightweight 2D UI Overlay RenderPass (`engine-ui` quads + `R8Unorm` Smiley Sans glyph atlas -> viewport/swapchain).
//! Uses ZERO WGSL storage buffers (only vertex/index buffers + 1 single-channel `R8Unorm` texture + sampler),
//! leaving the WebGPU Core Spec 8-storage-buffer ceiling 100% untouched.

use engine_ui::{UiGlyphAtlas, UiQuadVertex, default_ui_atlas};

const UI_OVERLAY_WGSL: &str = r#"
@group(0) @binding(0) var t_atlas: texture_2d<f32>;
@group(0) @binding(1) var s_atlas: sampler;

struct VsIn {
    @location(0) pos_ndc: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(in.pos_ndc, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cov = textureSample(t_atlas, s_atlas, in.uv).r;
    return vec4<f32>(in.color.rgb, in.color.a * cov);
}
"#;

pub struct UiOverlayRenderer {
    pipeline: wgpu::RenderPipeline,
    atlas_bgl: wgpu::BindGroupLayout,
    atlas_sampler: wgpu::Sampler,
    atlas_tex: wgpu::Texture,
    atlas_bg: wgpu::BindGroup,
    atlas_size: (u32, u32),
    atlas_generation: u64,
    format: wgpu::TextureFormat,
    vertex_buf: wgpu::Buffer,
    vertex_cap: usize,
    index_buf: wgpu::Buffer,
    index_cap: usize,
}

impl UiOverlayRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ui_overlay_shader"),
            source: wgpu::ShaderSource::Wgsl(UI_OVERLAY_WGSL.into()),
        });
        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui_overlay_atlas_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui_overlay_pipeline_layout"),
            bind_group_layouts: &[&atlas_bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui_overlay_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<UiQuadVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 16,
                            shader_location: 2,
                        },
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui_overlay_atlas_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let init_w = UiGlyphAtlas::INITIAL_SIZE;
        let init_h = UiGlyphAtlas::INITIAL_SIZE;
        let (atlas_tex, atlas_bg) =
            Self::create_atlas_resources(device, &atlas_bgl, &atlas_sampler, init_w, init_h);

        let vertex_cap = 1024;
        let index_cap = 1536;
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_overlay_vb"),
            size: (vertex_cap * std::mem::size_of::<UiQuadVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_overlay_ib"),
            size: (index_cap * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            atlas_bgl,
            atlas_sampler,
            atlas_tex,
            atlas_bg,
            atlas_size: (init_w, init_h),
            atlas_generation: 0,
            format: target_format,
            vertex_buf,
            vertex_cap,
            index_buf,
            index_cap,
        }
    }

    fn create_atlas_resources(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::BindGroup) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui_overlay_glyph_atlas"),
            size: wgpu::Extent3d {
                width: width.max(4),
                height: height.max(4),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui_overlay_atlas_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        (tex, bg)
    }

    /// Incrementally upload `UiGlyphAtlas` to GPU only when its generation changed (O(1) steady-state).
    pub fn sync_atlas(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, atlas: &UiGlyphAtlas) {
        let atlas_gen = atlas.generation();
        let w = atlas.width();
        let h = atlas.height();
        if self.atlas_generation == atlas_gen && self.atlas_size == (w, h) {
            return;
        }
        if self.atlas_size != (w, h) {
            let (tex, bg) = Self::create_atlas_resources(
                device,
                &self.atlas_bgl,
                &self.atlas_sampler,
                w,
                h,
            );
            self.atlas_tex = tex;
            self.atlas_bg = bg;
            self.atlas_size = (w, h);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            atlas.pixels(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.atlas_generation = atlas_gen;
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Upload vertices/indices (and any dirty Smiley Sans glyph atlas updates) into GPU buffers.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: &[UiQuadVertex],
        indices: &[u32],
    ) -> u32 {
        if vertices.is_empty() || indices.is_empty() {
            return 0;
        }
        if let Ok(atlas) = default_ui_atlas().lock() {
            self.sync_atlas(device, queue, &atlas);
        }
        if vertices.len() > self.vertex_cap {
            self.vertex_cap = vertices.len().next_power_of_two();
            self.vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ui_overlay_vb"),
                size: (self.vertex_cap * std::mem::size_of::<UiQuadVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if indices.len() > self.index_cap {
            self.index_cap = indices.len().next_power_of_two();
            self.index_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ui_overlay_ib"),
                size: (self.index_cap * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(vertices));
        queue.write_buffer(&self.index_buf, 0, bytemuck::cast_slice(indices));
        indices.len() as u32
    }

    /// Encode the 2D alpha-blended UI overlay pass onto an already-rendered color attachment (`LoadOp::Load`).
    pub fn encode_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        index_count: u32,
    ) {
        if index_count == 0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ui_overlay_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.atlas_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..index_count, 0, 0..1);
    }

    /// Composite 2D UI quads on top of an already-rendered color attachment (`LoadOp::Load`).
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        vertices: &[UiQuadVertex],
        indices: &[u32],
    ) {
        let count = self.upload(device, queue, vertices, indices);
        self.encode_pass(encoder, target_view, count);
    }
}
