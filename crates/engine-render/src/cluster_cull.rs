use bytemuck::{Pod, Zeroable};
use engine_gpu::splat_pool::{CLUSTER_SIZE, SplatClusterGpu};

const MAX_HIZ_MIPS: usize = 12;
const MAX_SHADOW_CULL_SLOTS: usize = 98;
const SHADOW_CULL_STRIDE: u64 = 256;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct HizBuildUniform {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ClusterCullUniform {
    /// `[cluster_count, num_wgs, phase (0=P1, 1=P2), flags (bit0=force_all_p1, bit1=lod_enabled, bit2=freeze_vis)]`
    pub counts_flags: [u32; 4],
    /// `[hiz_w, hiz_h, max_mip, _pad]`
    pub hiz_dims: [u32; 4],
    /// `[splat_scale_mult, subpixel_px_thresh, lod_density_mult, hiz_bias]`
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ShadowCullUniform {
    /// `[cluster_count, num_wgs, mode (0=all, 1=static_only, 2=dynamic_only), lod_enabled]`
    pub counts_mode: [u32; 4],
    /// `[ortho_texel_world_size, min_texel_ratio, persp_inv_focal, 0.0]`
    pub params: [f32; 4],
}

const CLUSTER_BRIDGE_WGSL: &str = r#"
struct CullMetaDispatch {
    p1_dispatch: vec4<u32>,
    p2_dispatch: vec4<u32>,
    total_dispatch: vec4<u32>,
    counts: vec4<u32>,
};
struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};
struct DualDrawIndirectArgs {
    opaque: DrawIndirectArgs,
    vol: DrawIndirectArgs,
    opaque_earlyz: DrawIndirectArgs,
    opaque_earlyz_p2: DrawIndirectArgs,
    cluster_state: vec4<u32>,
};
@group(0) @binding(0) var<storage, read> cull_meta: CullMetaDispatch;
@group(0) @binding(1) var<storage, read_write> draw_indirect: DualDrawIndirectArgs;

@compute @workgroup_size(1)
fn cs_cluster_bridge_p1_to_p2() {
    draw_indirect.cluster_state.x = cull_meta.counts.x;
    draw_indirect.cluster_state.y = 0u;
    draw_indirect.cluster_state.z = draw_indirect.opaque_earlyz.instance_count;
    draw_indirect.cluster_state.w = 1u;
    draw_indirect.opaque_earlyz_p2.vertex_count = 6u;
    draw_indirect.opaque_earlyz_p2.instance_count = 0u;
    draw_indirect.opaque_earlyz_p2.first_vertex = 0u;
    draw_indirect.opaque_earlyz_p2.first_instance = draw_indirect.opaque_earlyz.instance_count;
}
"#;

#[inline]
fn prev_pow2(v: u32) -> u32 {
    if v <= 1 {
        1
    } else {
        1u32 << (31 - v.leading_zeros())
    }
}

/// Persistent conservative Max-Depth `R32Float` Hi-Z pyramid (power-of-two half-resolution).
/// Built directly from `splat_hw_depth` (`Depth32Float`) after Phase 1 Opaque Depth Pre-Pass.
pub struct OcclusionHiZ {
    from_depth_bgl: wgpu::BindGroupLayout,
    from_depth_pipeline: wgpu::ComputePipeline,
    mip_bgl: wgpu::BindGroupLayout,
    mip_pipeline: wgpu::ComputePipeline,

    _tex: wgpu::Texture,
    full_view: wgpu::TextureView,
    mip_views: Vec<wgpu::TextureView>,
    mip_uniform_bufs: Vec<wgpu::Buffer>,
    mip_down_bgs: Vec<wgpu::BindGroup>,
    from_depth_uniform_buf: wgpu::Buffer,

    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    pub src_w: u32,
    pub src_h: u32,
    pub generation: u64,
}

impl OcclusionHiZ {
    pub fn new(device: &wgpu::Device) -> Self {
        let from_depth_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("occlusion_hiz_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/occlusion_hiz.wgsl").into()),
        });
        let mip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("occlusion_hiz_mip_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/occlusion_hiz_mip.wgsl").into(),
            ),
        });

        let from_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("occlusion_hiz_from_depth_bgl"),
            entries: &[
                uniform_entry(0, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let from_depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("occlusion_hiz_from_depth_layout"),
            bind_group_layouts: &[&from_depth_bgl],
            push_constant_ranges: &[],
        });
        let from_depth_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_hiz_from_depth"),
                layout: Some(&from_depth_layout),
                module: &from_depth_shader,
                entry_point: Some("cs_hiz_from_depth"),
                compilation_options: Default::default(),
                cache: None,
            });

        let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("occlusion_hiz_mip_bgl"),
            entries: &[
                uniform_entry(0, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let mip_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("occlusion_hiz_mip_layout"),
            bind_group_layouts: &[&mip_bgl],
            push_constant_ranges: &[],
        });
        let mip_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_hiz_downsample"),
            layout: Some(&mip_layout),
            module: &mip_shader,
            entry_point: Some("cs_hiz_downsample"),
            compilation_options: Default::default(),
            cache: None,
        });

        let from_depth_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion_hiz_from_depth_u"),
            size: std::mem::size_of::<HizBuildUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mip_uniform_bufs: Vec<wgpu::Buffer> = (0..MAX_HIZ_MIPS)
            .map(|m| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("occlusion_hiz_mip_u_{m}")),
                    size: std::mem::size_of::<HizBuildUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let (tex, full_view, mip_views, mip_down_bgs, width, height, mip_count) =
            create_hiz_pyramid(device, &mip_bgl, &mip_uniform_bufs, 64, 64);

        Self {
            from_depth_bgl,
            from_depth_pipeline,
            mip_bgl,
            mip_pipeline,
            _tex: tex,
            full_view,
            mip_views,
            mip_uniform_bufs,
            mip_down_bgs,
            from_depth_uniform_buf,
            width,
            height,
            mip_count,
            src_w: 0,
            src_h: 0,
            generation: 1,
        }
    }

    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        virtual_w: u32,
        virtual_h: u32,
    ) {
        let desired_w = prev_pow2((virtual_w / 2).max(1)).clamp(1, 1024).min(virtual_w.max(1));
        let desired_h = prev_pow2((virtual_h / 2).max(1)).clamp(1, 1024).min(virtual_h.max(1));

        if desired_w != self.width || desired_h != self.height {
            let (tex, full_view, mip_views, mip_down_bgs, width, height, mip_count) =
                create_hiz_pyramid(device, &self.mip_bgl, &self.mip_uniform_bufs, desired_w, desired_h);
            self._tex = tex;
            self.full_view = full_view;
            self.mip_views = mip_views;
            self.mip_down_bgs = mip_down_bgs;
            self.width = width;
            self.height = height;
            self.mip_count = mip_count;
            self.generation = self.generation.wrapping_add(1).max(1);
            self.src_w = 0; // force uniform rewrite
        }

        if self.src_w != virtual_w || self.src_h != virtual_h {
            let u0 = HizBuildUniform {
                src_w: virtual_w.max(1),
                src_h: virtual_h.max(1),
                dst_w: self.width,
                dst_h: self.height,
            };
            queue.write_buffer(&self.from_depth_uniform_buf, 0, bytemuck::bytes_of(&u0));
            for m in 1..self.mip_count as usize {
                let sw = (self.width >> (m - 1)).max(1);
                let sh = (self.height >> (m - 1)).max(1);
                let dw = (self.width >> m).max(1);
                let dh = (self.height >> m).max(1);
                let um = HizBuildUniform {
                    src_w: sw,
                    src_h: sh,
                    dst_w: dw,
                    dst_h: dh,
                };
                queue.write_buffer(&self.mip_uniform_bufs[m - 1], 0, bytemuck::bytes_of(&um));
            }
            self.src_w = virtual_w;
            self.src_h = virtual_h;
        }
    }

    pub fn full_view(&self) -> &wgpu::TextureView {
        &self.full_view
    }

    pub fn max_mip(&self) -> u32 {
        self.mip_count.saturating_sub(1)
    }

    /// Encode conservative Mip 0 build from `splat_hw_depth` + full Mip chain downsample.
    pub fn encode_build(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let from_depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion_hiz_from_depth_bg"),
            layout: &self.from_depth_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.from_depth_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.mip_views[0]),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("occlusion_hiz_build_pass"),
            timestamp_writes: profiler.and_then(|p| p.compute_writes("occlusion_hiz_build")),
        });
        cpass.set_pipeline(&self.from_depth_pipeline);
        cpass.set_bind_group(0, &from_depth_bg, &[]);
        cpass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);

        cpass.set_pipeline(&self.mip_pipeline);
        for (idx, bg) in self.mip_down_bgs.iter().enumerate() {
            let m = idx + 1;
            let dw = (self.width >> m).max(1);
            let dh = (self.height >> m).max(1);
            cpass.set_bind_group(0, bg, &[]);
            cpass.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
        }
    }
}

fn create_hiz_pyramid(
    device: &wgpu::Device,
    mip_bgl: &wgpu::BindGroupLayout,
    mip_uniform_bufs: &[wgpu::Buffer],
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    Vec<wgpu::TextureView>,
    Vec<wgpu::BindGroup>,
    u32,
    u32,
    u32,
) {
    let mip_count = (width.max(height).ilog2() + 1).min(MAX_HIZ_MIPS as u32);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("occlusion_hiz_r32f"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let full_view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("occlusion_hiz_full_view"),
        base_mip_level: 0,
        mip_level_count: Some(mip_count),
        ..Default::default()
    });
    let mip_views: Vec<wgpu::TextureView> = (0..mip_count)
        .map(|m| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&format!("occlusion_hiz_mip_{m}")),
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    let mut mip_down_bgs = Vec::with_capacity((mip_count as usize).saturating_sub(1));
    for m in 1..mip_count as usize {
        mip_down_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("occlusion_hiz_down_bg_{m}")),
            layout: mip_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mip_uniform_bufs[m - 1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mip_views[m - 1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&mip_views[m]),
                },
            ],
        }));
    }
    (tex, full_view, mip_views, mip_down_bgs, width, height, mip_count)
}

/// GPU-Driven Two-Phase Cluster Frustum + Conservative Hi-Z Culler + Deterministic LOD.
pub struct GpuClusterCuller {
    bgl: wgpu::BindGroupLayout,
    eval_pipeline: wgpu::ComputePipeline,
    spine_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,

    bridge_bgl: wgpu::BindGroupLayout,
    bridge_pipeline: wgpu::ComputePipeline,

    cfg_p1_buf: wgpu::Buffer,
    cfg_p2_buf: wgpu::Buffer,
    vis_bitset_a: wgpu::Buffer,
    vis_bitset_b: wgpu::Buffer,
    cluster_eval_buf: wgpu::Buffer,
    wg_counts_buf: wgpu::Buffer,
    vis_clusters_buf: wgpu::Buffer,
    cull_meta_buf: wgpu::Buffer,

    bg_p1_ping: [Option<wgpu::BindGroup>; 2],
    bg_p2_ping: [Option<wgpu::BindGroup>; 2],
    bridge_bg: Option<wgpu::BindGroup>,

    capacity_clusters: u32,
    bound_pool_gen: u64,
    bound_hiz_gen: u64,
    pub vis_clusters_gen: u64,
    pub ping: usize,
    pub history_valid: bool,
    last_cam_vp: [[f32; 4]; 4],
    last_inst_write_count: u64,
    static_frames: u32,
}

impl GpuClusterCuller {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cluster_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/cluster_cull.wgsl").into()),
        });
        let bridge_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cluster_bridge_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CLUSTER_BRIDGE_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cluster_cull_bgl"),
            entries: &[
                uniform_entry(0, false),
                uniform_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
                storage_entry(9, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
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
            label: Some("cluster_cull_layout"),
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

        let eval_pipeline = make_pipe("cs_cluster_cull_eval");
        let spine_pipeline = make_pipe("cs_cluster_scan_spine");
        let scatter_pipeline = make_pipe("cs_cluster_scatter");

        let bridge_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cluster_bridge_bgl"),
            entries: &[storage_entry(0, true), storage_entry(1, false)],
        });
        let bridge_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cluster_bridge_layout"),
            bind_group_layouts: &[&bridge_bgl],
            push_constant_ranges: &[],
        });
        let bridge_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_cluster_bridge_p1_to_p2"),
            layout: Some(&bridge_layout),
            module: &bridge_shader,
            entry_point: Some("cs_cluster_bridge_p1_to_p2"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_u = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<ClusterCullUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let initial_cap = 64u32;
        let (vis_a, vis_b, eval_b, wg_b, vis_c) = allocate_cluster_cull_buffers(device, initial_cap);
        let cull_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster_cull_meta_dispatch"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            bgl,
            eval_pipeline,
            spine_pipeline,
            scatter_pipeline,
            bridge_bgl,
            bridge_pipeline,
            cfg_p1_buf: make_u("cluster_cull_cfg_p1"),
            cfg_p2_buf: make_u("cluster_cull_cfg_p2"),
            vis_bitset_a: vis_a,
            vis_bitset_b: vis_b,
            cluster_eval_buf: eval_b,
            wg_counts_buf: wg_b,
            vis_clusters_buf: vis_c,
            cull_meta_buf,
            bg_p1_ping: [None, None],
            bg_p2_ping: [None, None],
            bridge_bg: None,
            capacity_clusters: initial_cap,
            bound_pool_gen: 0,
            bound_hiz_gen: 0,
            vis_clusters_gen: 1,
            ping: 0,
            history_valid: false,
            last_cam_vp: [[0.0; 4]; 4],
            last_inst_write_count: u64::MAX,
            static_frames: 0,
        }
    }

    pub fn vis_clusters_buf(&self) -> &wgpu::Buffer {
        &self.vis_clusters_buf
    }

    pub fn cull_meta_buf(&self) -> &wgpu::Buffer {
        &self.cull_meta_buf
    }

    pub fn invalidate_history(&mut self) {
        self.history_valid = false;
        self.static_frames = 0;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam_buf: &wgpu::Buffer,
        cam_vp: [[f32; 4]; 4],
        clusters_buf: &wgpu::Buffer,
        instances_buf: &wgpu::Buffer,
        draw_indirect_buf: &wgpu::Buffer,
        pool_gen: u64,
        inst_write_count: u64,
        cluster_count: u32,
        splat_scale_mult: f32,
        lod_enabled: bool,
        hiz: &OcclusionHiZ,
    ) {
        let count = cluster_count.max(1);
        let mut realloc = false;
        if count > self.capacity_clusters {
            let new_cap = count.next_power_of_two().max(64);
            let (vis_a, vis_b, eval_b, wg_b, vis_c) = allocate_cluster_cull_buffers(device, new_cap);
            self.vis_bitset_a = vis_a;
            self.vis_bitset_b = vis_b;
            self.cluster_eval_buf = eval_b;
            self.wg_counts_buf = wg_b;
            self.vis_clusters_buf = vis_c;
            self.capacity_clusters = new_cap;
            self.vis_clusters_gen = self.vis_clusters_gen.wrapping_add(1).max(1);
            self.history_valid = false;
            self.static_frames = 0;
            realloc = true;
        }

        if pool_gen != self.bound_pool_gen {
            self.history_valid = false;
            self.static_frames = 0;
        }

        if realloc || pool_gen != self.bound_pool_gen || hiz.generation != self.bound_hiz_gen {
            for p in 0..2 {
                let (prev_b, curr_b) = if p == 0 {
                    (&self.vis_bitset_a, &self.vis_bitset_b)
                } else {
                    (&self.vis_bitset_b, &self.vis_bitset_a)
                };
                self.bg_p1_ping[p] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("cluster_cull_p1_bg_{p}")),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.cfg_p1_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: clusters_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: prev_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: curr_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: self.cluster_eval_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: self.wg_counts_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: self.vis_clusters_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 9, resource: self.cull_meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(hiz.full_view()) },
                    ],
                }));
                self.bg_p2_ping[p] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("cluster_cull_p2_bg_{p}")),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.cfg_p2_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: clusters_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: prev_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: curr_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: self.cluster_eval_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: self.wg_counts_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: self.vis_clusters_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 9, resource: self.cull_meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(hiz.full_view()) },
                    ],
                }));
            }
            self.bridge_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cluster_bridge_bg"),
                layout: &self.bridge_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.cull_meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: draw_indirect_buf.as_entire_binding() },
                ],
            }));
            self.bound_pool_gen = pool_gen;
            self.bound_hiz_gen = hiz.generation;
        }

        // Track static camera convergence -> lock `vis_prev` after 2 static frames for 100% bit-exact zero-shimmer!
        let cam_same = cam_vp == self.last_cam_vp && inst_write_count == self.last_inst_write_count;
        if cam_same && self.history_valid {
            self.static_frames = self.static_frames.saturating_add(1);
        } else {
            self.static_frames = 0;
        }
        self.last_cam_vp = cam_vp;
        self.last_inst_write_count = inst_write_count;

        let num_wgs = cluster_count.div_ceil(CLUSTER_SIZE).max(1);
        let force_all_p1 = if !self.history_valid { 1u32 } else { 0u32 };
        let lod_bit = if lod_enabled { 2u32 } else { 0u32 };
        // Freeze history update once converged on a static camera (>= 2 identical frames) so vis_prev never oscillates.
        let freeze_vis = if self.static_frames >= 2 { 4u32 } else { 0u32 };

        let hiz_dims = [hiz.width, hiz.height, hiz.max_mip(), 0];
        let params = [splat_scale_mult.max(0.1), 0.08, 1.35, 1.5e-3];

        let cfg_p1 = ClusterCullUniform {
            counts_flags: [cluster_count, num_wgs, 0, force_all_p1 | lod_bit | freeze_vis],
            hiz_dims,
            params,
        };
        let cfg_p2 = ClusterCullUniform {
            counts_flags: [cluster_count, num_wgs, 1, force_all_p1 | lod_bit | freeze_vis],
            hiz_dims,
            params,
        };
        queue.write_buffer(&self.cfg_p1_buf, 0, bytemuck::bytes_of(&cfg_p1));
        queue.write_buffer(&self.cfg_p2_buf, 0, bytemuck::bytes_of(&cfg_p2));
    }

    pub fn encode_phase1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cluster_count: u32,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let Some(ref bg) = self.bg_p1_ping[self.ping] else {
            return;
        };
        let num_wgs = cluster_count.div_ceil(CLUSTER_SIZE).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cluster_cull_p1_pass"),
            timestamp_writes: profiler.and_then(|p| p.compute_writes("cluster_cull_p1")),
        });
        cpass.set_bind_group(0, bg, &[]);
        cpass.set_pipeline(&self.eval_pipeline);
        cpass.dispatch_workgroups(num_wgs, 1, 1);

        cpass.set_pipeline(&self.spine_pipeline);
        cpass.dispatch_workgroups(1, 1, 1);

        cpass.set_pipeline(&self.scatter_pipeline);
        cpass.dispatch_workgroups(num_wgs, 1, 1);
    }

    pub fn encode_bridge_p1_to_p2(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(ref bg) = self.bridge_bg else {
            return;
        };
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cluster_bridge_p1_to_p2"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.bridge_pipeline);
        cpass.set_bind_group(0, bg, &[]);
        cpass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_phase2(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cluster_count: u32,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let Some(ref bg) = self.bg_p2_ping[self.ping] else {
            return;
        };
        let num_wgs = cluster_count.div_ceil(CLUSTER_SIZE).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cluster_cull_p2_pass"),
            timestamp_writes: profiler.and_then(|p| p.compute_writes("cluster_cull_p2")),
        });
        cpass.set_bind_group(0, bg, &[]);
        cpass.set_pipeline(&self.eval_pipeline);
        cpass.dispatch_workgroups(num_wgs, 1, 1);

        cpass.set_pipeline(&self.spine_pipeline);
        cpass.dispatch_workgroups(1, 1, 1);

        cpass.set_pipeline(&self.scatter_pipeline);
        cpass.dispatch_workgroups(num_wgs, 1, 1);
    }

    /// Advance ping-pong visibility bitset after Phase 2 has been encoded.
    pub fn finish_frame(&mut self) {
        if self.static_frames < 2 {
            self.ping ^= 1;
        }
        self.history_valid = true;
    }
}

fn allocate_cluster_cull_buffers(
    device: &wgpu::Device,
    cap_clusters: u32,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let cap = cap_clusters.max(64) as u64;
    let bitset_words = (cap.div_ceil(256) * 8).max(8); // 8 u32 words per 256-cluster workgroup
    let vis_a = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cluster_vis_bitset_a"),
        size: bitset_words * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let vis_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cluster_vis_bitset_b"),
        size: bitset_words * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let eval_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cluster_eval_flags"),
        size: cap * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let wg_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cluster_wg_counts"),
        size: cap.div_ceil(256).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let vis_c = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cluster_vis_clusters"),
        size: cap * std::mem::size_of::<SplatClusterGpu>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (vis_a, vis_b, eval_b, wg_b, vis_c)
}

/// Phase 4A: GPU-Driven CSM & Local Shadow Cluster Culler (with Texel-Locked Shadow LOD).
pub struct GpuShadowClusterCuller {
    bgl: wgpu::BindGroupLayout,
    eval_pipeline: wgpu::ComputePipeline,
    spine_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,

    cfg_buf: wgpu::Buffer,
    eval_flags_buf: wgpu::Buffer,
    wg_counts_buf: wgpu::Buffer,
    vis_clusters_buf: wgpu::Buffer,
    draw_indirect_buf: wgpu::Buffer,

    bg: Option<wgpu::BindGroup>,
    capacity_clusters: u32,
    bound_pool_gen: u64,
    pub vis_clusters_gen: u64,
}

impl GpuShadowClusterCuller {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow_cluster_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/shadow_cluster_cull.wgsl").into(),
            ),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_cluster_cull_bgl"),
            entries: &[
                uniform_entry(0, true), // spu (256B dynamic offset)
                uniform_entry(1, true), // cfg (256B dynamic offset)
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_cluster_cull_layout"),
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

        let eval_pipeline = make_pipe("cs_shadow_cull_eval");
        let spine_pipeline = make_pipe("cs_shadow_scan_spine");
        let scatter_pipeline = make_pipe("cs_shadow_scatter");

        let cfg_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_cull_cfg_ring"),
            size: (MAX_SHADOW_CULL_SLOTS as u64) * SHADOW_CULL_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_cull_draw_indirect"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let initial_cap = 64u32;
        let (eval_b, wg_b, vis_c) = allocate_shadow_cull_buffers(device, initial_cap);

        Self {
            bgl,
            eval_pipeline,
            spine_pipeline,
            scatter_pipeline,
            cfg_buf,
            eval_flags_buf: eval_b,
            wg_counts_buf: wg_b,
            vis_clusters_buf: vis_c,
            draw_indirect_buf,
            bg: None,
            capacity_clusters: initial_cap,
            bound_pool_gen: 0,
            vis_clusters_gen: 1,
        }
    }

    pub fn vis_clusters_buf(&self) -> &wgpu::Buffer {
        &self.vis_clusters_buf
    }

    pub fn draw_indirect_buf(&self) -> &wgpu::Buffer {
        &self.draw_indirect_buf
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        shadow_pass_buf: &wgpu::Buffer,
        clusters_buf: &wgpu::Buffer,
        instances_buf: &wgpu::Buffer,
        pool_gen: u64,
        cluster_count: u32,
    ) {
        let count = cluster_count.max(1);
        let mut realloc = false;
        if count > self.capacity_clusters {
            let new_cap = count.next_power_of_two().max(64);
            let (eval_b, wg_b, vis_c) = allocate_shadow_cull_buffers(device, new_cap);
            self.eval_flags_buf = eval_b;
            self.wg_counts_buf = wg_b;
            self.vis_clusters_buf = vis_c;
            self.capacity_clusters = new_cap;
            self.vis_clusters_gen = self.vis_clusters_gen.wrapping_add(1).max(1);
            realloc = true;
        }
        if realloc || pool_gen != self.bound_pool_gen || self.bg.is_none() {
            self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow_cluster_cull_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: shadow_pass_buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(
                                std::mem::size_of::<crate::lighting::ShadowPassUniform>() as u64,
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.cfg_buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(
                                std::mem::size_of::<ShadowCullUniform>() as u64,
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: clusters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.eval_flags_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.wg_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.vis_clusters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.draw_indirect_buf.as_entire_binding() },
                ],
            }));
            self.bound_pool_gen = pool_gen;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_job_config(
        &self,
        queue: &wgpu::Queue,
        job_slot: usize,
        cluster_count: u32,
        mode: u32,
        texel_world_size: f32,
        persp_inv_focal: f32,
        lod_enabled: bool,
    ) {
        if job_slot >= MAX_SHADOW_CULL_SLOTS {
            return;
        }
        let num_wgs = cluster_count.div_ceil(CLUSTER_SIZE).max(1);
        let u = ShadowCullUniform {
            counts_mode: [cluster_count, num_wgs, mode, if lod_enabled { 1 } else { 0 }],
            params: [texel_world_size.max(0.0), 0.35, persp_inv_focal.max(0.0), 0.0],
        };
        queue.write_buffer(
            &self.cfg_buf,
            (job_slot as u64) * SHADOW_CULL_STRIDE,
            bytemuck::bytes_of(&u),
        );
    }

    pub fn encode_cull_job(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        job_slot: usize,
        cluster_count: u32,
    ) {
        let Some(ref bg) = self.bg else {
            return;
        };
        if job_slot >= MAX_SHADOW_CULL_SLOTS || cluster_count == 0 {
            return;
        }
        let dyn_off = (job_slot as u32) * (SHADOW_CULL_STRIDE as u32);
        let num_wgs = cluster_count.div_ceil(CLUSTER_SIZE).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("shadow_cluster_cull_pass"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, bg, &[dyn_off, dyn_off]);
        cpass.set_pipeline(&self.eval_pipeline);
        cpass.dispatch_workgroups(num_wgs, 1, 1);

        cpass.set_pipeline(&self.spine_pipeline);
        cpass.dispatch_workgroups(1, 1, 1);

        cpass.set_pipeline(&self.scatter_pipeline);
        cpass.dispatch_workgroups(num_wgs, 1, 1);
    }
}

fn allocate_shadow_cull_buffers(
    device: &wgpu::Device,
    cap_clusters: u32,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let cap = cap_clusters.max(64) as u64;
    let eval_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow_cull_eval_flags"),
        size: cap * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let wg_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow_cull_wg_counts"),
        size: cap.div_ceil(256).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let vis_c = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow_cull_vis_clusters"),
        size: cap * std::mem::size_of::<SplatClusterGpu>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (eval_b, wg_b, vis_c)
}

fn uniform_entry(binding: u32, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset,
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
