use crate::dynamic_textures::DynamicTexturePool;
use crate::graph::{BindGroupCache, LayoutKey, PhysicalBindingKey, PhysicalId};
use crate::targets::VirtualTargets;
use bytemuck::{Pod, Zeroable};
use engine_core::render_ext::TexturedSurfaceMeshKind;
use glam::Mat4;

const UNIFORM_STRIDE: u64 = 256;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct SurfaceVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SurfaceUniformGpu {
    model: [[f32; 4]; 4],
    prev_view_proj_model: [[f32; 4]; 4],
    cur_unjittered_vp_model: [[f32; 4]; 4],
    base_color_rough: [f32; 4],
    emissive_metal: [f32; 4],
    ids: [u32; 4],
}

#[derive(Clone, Debug)]
pub struct SceneTexturedSurfaceItem {
    pub entity_id: u32,
    pub model: Mat4,
    pub prev_model: Mat4,
    pub mesh: TexturedSurfaceMeshKind,
    pub albedo_slot: Option<String>,
    pub emissive_slot: Option<String>,
    pub base_color_linear: [f32; 3],
    pub emissive_linear: [f32; 3],
    pub emissive_intensity: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub double_sided: bool,
    pub outline_group_id: u16,
}

#[derive(Clone, Debug)]
pub struct PreparedSurfaceDraw {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub uniform_offset: u32,
    pub albedo_slot: Option<String>,
    pub emissive_slot: Option<String>,
    pub double_sided: bool,
    pub has_emissive: bool,
}

pub fn build_surface_mesh(kind: &TexturedSurfaceMeshKind) -> (Vec<SurfaceVertex>, Vec<u32>) {
    match *kind {
        TexturedSurfaceMeshKind::Quad { width, height } => {
            let hw = width.max(0.001) * 0.5;
            let hh = height.max(0.001) * 0.5;
            let n = [0.0, 0.0, 1.0];
            let verts = vec![
                SurfaceVertex { pos: [-hw, -hh, 0.0], normal: n, uv: [0.0, 1.0] },
                SurfaceVertex { pos: [hw, -hh, 0.0], normal: n, uv: [1.0, 1.0] },
                SurfaceVertex { pos: [hw, hh, 0.0], normal: n, uv: [1.0, 0.0] },
                SurfaceVertex { pos: [-hw, hh, 0.0], normal: n, uv: [0.0, 0.0] },
            ];
            let idx = vec![0, 1, 2, 0, 2, 3];
            (verts, idx)
        }
        TexturedSurfaceMeshKind::PlaneGrid {
            width,
            height,
            segs_x,
            segs_y,
        } => {
            let sx = segs_x.clamp(1, 128);
            let sy = segs_y.clamp(1, 128);
            let w = width.max(0.001);
            let h = height.max(0.001);
            let mut verts = Vec::with_capacity(((sx + 1) * (sy + 1)) as usize);
            let mut idx = Vec::with_capacity((sx * sy * 6) as usize);
            for iz in 0..=sy {
                let v = iz as f32 / sy as f32;
                let z = (v - 0.5) * h;
                for ix in 0..=sx {
                    let u = ix as f32 / sx as f32;
                    let x = (u - 0.5) * w;
                    verts.push(SurfaceVertex {
                        pos: [x, 0.0, z],
                        normal: [0.0, 1.0, 0.0],
                        uv: [u, v],
                    });
                }
            }
            let row = sx + 1;
            for iz in 0..sy {
                for ix in 0..sx {
                    let i00 = iz * row + ix;
                    let i10 = i00 + 1;
                    let i01 = i00 + row;
                    let i11 = i01 + 1;
                    idx.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
            (verts, idx)
        }
        TexturedSurfaceMeshKind::BoxCube { size } => {
            let hx = size[0].max(0.001) * 0.5;
            let hy = size[1].max(0.001) * 0.5;
            let hz = size[2].max(0.001) * 0.5;
            let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
                // +Z
                ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
                // -Z
                ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
                // +X
                ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
                // -X
                ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
                // +Y
                ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
                // -Y
                ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
            ];
            let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
            let mut verts = Vec::with_capacity(24);
            let mut idx = Vec::with_capacity(36);
            for (fi, (n, corners)) in faces.iter().enumerate() {
                let base = (fi * 4) as u32;
                for ci in 0..4 {
                    verts.push(SurfaceVertex {
                        pos: corners[ci],
                        normal: *n,
                        uv: uvs[ci],
                    });
                }
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            (verts, idx)
        }
    }
}

pub struct TexturedSurfacePassResources {
    pub bgl: wgpu::BindGroupLayout,
    pub layout_key: LayoutKey,
    pub gbuf_pipeline_cull_back: wgpu::RenderPipeline,
    pub gbuf_pipeline_double_sided: wgpu::RenderPipeline,
    pub emissive_pipeline_cull_back: wgpu::RenderPipeline,
    pub emissive_pipeline_double_sided: wgpu::RenderPipeline,
    pub vertex_buf: wgpu::Buffer,
    pub vertex_cap_bytes: u64,
    pub index_buf: wgpu::Buffer,
    pub index_cap_bytes: u64,
    pub uniform_buf: wgpu::Buffer,
    pub uniform_cap_bytes: u64,
    pub uniform_id: PhysicalId,
    pub uniform_gen: u64,
    pub prepared_draws: Vec<PreparedSurfaceDraw>,
}

impl TexturedSurfacePassResources {
    pub fn new(device: &wgpu::Device) -> Self {
        let wgsl_src = format!(
            "{}\n{}",
            include_str!("../shaders/common/pbr_brdf.wgsl"),
            include_str!("../shaders/textured_surface.wgsl")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("textured_surface.wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("textured_surface_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<SurfaceUniformGpu>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("textured_surface_pipeline_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                },
            ],
        };

        let gbuf_targets = [
            Some(wgpu::ColorTargetState {
                format: VirtualTargets::GBUF_ALBEDO_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: VirtualTargets::GBUF_NORMAL_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: VirtualTargets::GBUF_DEPTH_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: VirtualTargets::GBUF_PBR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: VirtualTargets::GBUF_MAT_KIND_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: VirtualTargets::GBUF_INSTANCE_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: VirtualTargets::GBUF_VELOCITY_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ];

        let make_gbuf_pipeline = |cull_mode: Option<wgpu::Face>, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: std::slice::from_ref(&vbuf_layout),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_gbuffer"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &gbuf_targets,
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let make_emissive_pipeline = |cull_mode: Option<wgpu::Face>, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: std::slice::from_ref(&vbuf_layout),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_emissive"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: VirtualTargets::SCENE_HDR_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let vertex_cap_bytes = 4096;
        let index_cap_bytes = 4096;
        let uniform_cap_bytes = 4096;

        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("textured_surface_vb"),
            size: vertex_cap_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("textured_surface_ib"),
            size: index_cap_bytes,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("textured_surface_ub"),
            size: uniform_cap_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            bgl,
            layout_key: LayoutKey::next(),
            gbuf_pipeline_cull_back: make_gbuf_pipeline(
                Some(wgpu::Face::Back),
                "textured_surface_gbuf_cull",
            ),
            gbuf_pipeline_double_sided: make_gbuf_pipeline(
                None,
                "textured_surface_gbuf_doublesided",
            ),
            emissive_pipeline_cull_back: make_emissive_pipeline(
                Some(wgpu::Face::Back),
                "textured_surface_emissive_cull",
            ),
            emissive_pipeline_double_sided: make_emissive_pipeline(
                None,
                "textured_surface_emissive_doublesided",
            ),
            vertex_buf,
            vertex_cap_bytes,
            index_buf,
            index_cap_bytes,
            uniform_buf,
            uniform_cap_bytes,
            uniform_id: PhysicalId::next(),
            uniform_gen: 1,
            prepared_draws: Vec::new(),
        }
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        prev_view_proj: Mat4,
        cur_unjittered_vp: Mat4,
        history_valid: bool,
        items: &[SceneTexturedSurfaceItem],
    ) {
        self.prepared_draws.clear();
        if items.is_empty() {
            return;
        }

        let mut all_verts: Vec<SurfaceVertex> = Vec::new();
        let mut all_indices: Vec<u32> = Vec::new();
        let mut uniform_bytes = vec![0u8; items.len() * (UNIFORM_STRIDE as usize)];

        for (i, item) in items.iter().enumerate() {
            let base_vertex = all_verts.len() as i32;
            let first_index = all_indices.len() as u32;
            let (verts, indices) = build_surface_mesh(&item.mesh);
            let index_count = indices.len() as u32;
            all_verts.extend_from_slice(&verts);
            all_indices.extend_from_slice(&indices);

            let has_albedo = item.albedo_slot.is_some();
            let has_emissive_tex = item.emissive_slot.is_some();
            let flags = (u32::from(has_albedo))
                | (u32::from(has_emissive_tex) << 1)
                | (u32::from(history_valid) << 2);
            let ei = item.emissive_intensity.max(0.0);
            let has_emissive = ei > 0.0001
                && (has_emissive_tex
                    || item.emissive_linear[0] > 0.0001
                    || item.emissive_linear[1] > 0.0001
                    || item.emissive_linear[2] > 0.0001);

            let prev_vpm = prev_view_proj * item.prev_model;
            let cur_vpm = cur_unjittered_vp * item.model;
            let uni = SurfaceUniformGpu {
                model: item.model.to_cols_array_2d(),
                prev_view_proj_model: prev_vpm.to_cols_array_2d(),
                cur_unjittered_vp_model: cur_vpm.to_cols_array_2d(),
                base_color_rough: [
                    item.base_color_linear[0],
                    item.base_color_linear[1],
                    item.base_color_linear[2],
                    item.roughness.clamp(0.04, 1.0),
                ],
                emissive_metal: [
                    item.emissive_linear[0] * ei,
                    item.emissive_linear[1] * ei,
                    item.emissive_linear[2] * ei,
                    item.metallic.clamp(0.0, 1.0),
                ],
                ids: [
                    item.entity_id,
                    item.outline_group_id as u32,
                    flags,
                    0,
                ],
            };
            let off = i * (UNIFORM_STRIDE as usize);
            uniform_bytes[off..off + std::mem::size_of::<SurfaceUniformGpu>()]
                .copy_from_slice(bytemuck::bytes_of(&uni));

            self.prepared_draws.push(PreparedSurfaceDraw {
                first_index,
                index_count,
                base_vertex,
                uniform_offset: off as u32,
                albedo_slot: item.albedo_slot.clone(),
                emissive_slot: item.emissive_slot.clone(),
                double_sided: item.double_sided,
                has_emissive,
            });
        }

        let vb_bytes = bytemuck::cast_slice(&all_verts);
        let ib_bytes = bytemuck::cast_slice(&all_indices);

        if (vb_bytes.len() as u64) > self.vertex_cap_bytes {
            self.vertex_cap_bytes = (vb_bytes.len() as u64).next_power_of_two().max(4096);
            self.vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("textured_surface_vb"),
                size: self.vertex_cap_bytes,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if (ib_bytes.len() as u64) > self.index_cap_bytes {
            self.index_cap_bytes = (ib_bytes.len() as u64).next_power_of_two().max(4096);
            self.index_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("textured_surface_ib"),
                size: self.index_cap_bytes,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if (uniform_bytes.len() as u64) > self.uniform_cap_bytes {
            self.uniform_cap_bytes = (uniform_bytes.len() as u64).next_power_of_two().max(4096);
            self.uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("textured_surface_ub"),
                size: self.uniform_cap_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.uniform_gen = self.uniform_gen.saturating_add(1);
        }

        queue.write_buffer(&self.vertex_buf, 0, vb_bytes);
        queue.write_buffer(&self.index_buf, 0, ib_bytes);
        queue.write_buffer(&self.uniform_buf, 0, &uniform_bytes);
    }

    pub fn bind_group_for_draw<'a>(
        &self,
        device: &wgpu::Device,
        bind_cache: &'a mut BindGroupCache,
        cam_buf: &wgpu::Buffer,
        cam_buf_id: PhysicalId,
        depth_view: &wgpu::TextureView,
        depth_key: PhysicalBindingKey,
        dyn_tex: &DynamicTexturePool,
        albedo_slot: Option<&str>,
        emissive_slot: Option<&str>,
    ) -> std::sync::Arc<wgpu::BindGroup> {
        let (alb_view, alb_pid, alb_gen) = dyn_tex
            .get_view_or_white(albedo_slot)
            .expect("DynamicTexturePool fallbacks must be initialized before draw");
        let (em_view, em_pid, em_gen) = dyn_tex
            .get_view_or_black(emissive_slot)
            .expect("DynamicTexturePool fallbacks must be initialized before draw");
        let (sampler, sampler_pid) = dyn_tex
            .linear_sampler()
            .expect("DynamicTexturePool samplers must be initialized before draw");

        let keys = [
            PhysicalBindingKey::buffer(cam_buf_id, 0),
            PhysicalBindingKey::buffer(self.uniform_id, self.uniform_gen),
            depth_key,
            PhysicalBindingKey::texture(alb_pid, alb_gen),
            PhysicalBindingKey::texture(em_pid, em_gen),
            PhysicalBindingKey::sampler(sampler_pid),
        ];

        bind_cache.get_or_create(self.layout_key, &keys, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("textured_surface_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.uniform_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<SurfaceUniformGpu>() as u64,
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(alb_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(em_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        })
    }
}
