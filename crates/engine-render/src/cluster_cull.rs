use bytemuck::{Pod, Zeroable};
use engine_gpu::splat_pool::{CLUSTER_SIZE, SplatClusterGpu};
use std::sync::Mutex;

const MAX_HIZ_MIPS: usize = 12;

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
    /// `[cluster_count, num_wgs, phase (0=P1, 1=P2), flags (bit0=force_all_p1, bit1=lod_enabled, bit2=freeze_vis, bit3=tree_lod, bits4..6=forced_lod_plus1)]`
    pub counts_flags: [u32; 4],
    /// `[hiz_w, hiz_h, max_mip, _pad]`
    pub hiz_dims: [u32; 4],
    /// `[splat_scale_mult, subpixel_px_thresh, lod_density_mult, hiz_bias]`
    pub params: [f32; 4],
    /// `[pixel_error_thresh_eff, hysteresis, lod_bias, 0.0]`
    pub lod_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct InstanceCullUniform {
    /// `[inst_desc_count, num_wgs, max_surviving_insts, max_cand_clusters]`
    counts_flags: [u32; 4],
    /// `[splat_scale_mult, subpixel_px_thresh, global_lod_bias, bitcast(lod_hlod_flags)]`
    params: [f32; 4],
}

/// Optional per-instance coarse culling tables owned by `GpuSplatPool`.
pub struct InstanceCullInputs<'a> {
    pub descs_buf: &'a wgpu::Buffer,
    pub source_chunk_cids_buf: &'a wgpu::Buffer,
    pub desc_count: u32,
    pub ready: bool,
    pub has_lod_or_hlod: bool,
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
    from_depth_bg_cache: Mutex<Option<((u64, u64), u64, wgpu::BindGroup)>>,
    from_depth_view_cache: Mutex<Option<(wgpu::TextureView, u64, wgpu::BindGroup)>>,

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
            from_depth_bg_cache: Mutex::new(None),
            from_depth_view_cache: Mutex::new(None),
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
            if let Ok(mut g) = self.from_depth_bg_cache.lock() {
                *g = None;
            }
            if let Ok(mut g) = self.from_depth_view_cache.lock() {
                *g = None;
            }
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

    fn create_from_depth_bg(
        &self,
        device: &wgpu::Device,
        depth_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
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
        })
    }

    fn encode_build_with_bg(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        from_depth_bg: &wgpu::BindGroup,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("occlusion_hiz_build_pass"),
            timestamp_writes: profiler.and_then(|p| p.compute_writes("occlusion_hiz_build")),
        });
        cpass.set_pipeline(&self.from_depth_pipeline);
        cpass.set_bind_group(0, from_depth_bg, &[]);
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

    /// Encode conservative Mip 0 build from `splat_hw_depth` + full Mip chain downsample.
    /// Caches `from_depth_bg` by `(depth_view, self.generation)` for zero per-frame BindGroup creation.
    pub fn encode_build(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let mut guard = self.from_depth_view_cache.lock().unwrap();
        let hit = matches!(
            guard.as_ref(),
            Some((cached_view, cached_gen, _))
                if cached_view == depth_view && *cached_gen == self.generation
        );
        if !hit {
            let bg = self.create_from_depth_bg(device, depth_view);
            *guard = Some((depth_view.clone(), self.generation, bg));
        }
        let (_, _, from_depth_bg) = guard.as_ref().unwrap();
        self.encode_build_with_bg(encoder, from_depth_bg, profiler);
    }

    /// Encode conservative Mip 0 build + Mip chain using an explicit `(depth_pid, depth_gen)` cache key
    /// for zero per-frame `create_bind_group` and zero `TextureView` retention across resizes.
    pub fn encode_build_cached(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        depth_key: (u64, u64),
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        let mut guard = self.from_depth_bg_cache.lock().unwrap();
        let hit = matches!(
            guard.as_ref(),
            Some((cached_key, cached_gen, _))
                if *cached_key == depth_key && *cached_gen == self.generation
        );
        if !hit {
            let bg = self.create_from_depth_bg(device, depth_view);
            *guard = Some((depth_key, self.generation, bg));
        }
        let (_, _, from_depth_bg) = guard.as_ref().unwrap();
        self.encode_build_with_bg(encoder, from_depth_bg, profiler);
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

/// GPU-Driven Two-Phase Cluster Frustum + Conservative Hi-Z Culler + Deterministic LOD,
/// with automatic Two-Level Instance -> Cluster Indirect Culling for multi-instance scenes.
pub struct GpuClusterCuller {
    bgl: wgpu::BindGroupLayout,
    eval_pipeline: wgpu::ComputePipeline,
    spine_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,

    // Two-Level Instance -> Cluster Indirect Culling pipelines
    inst_bgl: wgpu::BindGroupLayout,
    inst_eval_pipeline: wgpu::ComputePipeline,
    inst_spine_pipeline: wgpu::ComputePipeline,
    inst_scatter_pipeline: wgpu::ComputePipeline,
    ind_eval_bgl: wgpu::BindGroupLayout,
    ind_eval_pipeline: wgpu::ComputePipeline,
    ind_scatter_bgl: wgpu::BindGroupLayout,
    ind_spine_pipeline: wgpu::ComputePipeline,
    ind_scatter_pipeline: wgpu::ComputePipeline,

    bridge_bgl: wgpu::BindGroupLayout,
    bridge_pipeline: wgpu::ComputePipeline,

    cfg_p1_buf: wgpu::Buffer,
    cfg_p2_buf: wgpu::Buffer,
    inst_cfg_buf: wgpu::Buffer,
    vis_bitset_a: wgpu::Buffer,
    vis_bitset_b: wgpu::Buffer,
    cluster_eval_buf: wgpu::Buffer,
    wg_counts_buf: wgpu::Buffer,
    vis_clusters_buf: wgpu::Buffer,
    cull_meta_buf: wgpu::Buffer,
    inst_eval_buf: wgpu::Buffer,
    inst_wg_sums_buf: wgpu::Buffer,
    surviving_insts_buf: wgpu::Buffer,

    bg_p1_ping: [Option<wgpu::BindGroup>; 2],
    bg_p2_ping: [Option<wgpu::BindGroup>; 2],
    inst_bg: Option<wgpu::BindGroup>,
    ind_eval_bg_p1_ping: [Option<wgpu::BindGroup>; 2],
    ind_eval_bg_p2_ping: [Option<wgpu::BindGroup>; 2],
    ind_scatter_bg_p1: Option<wgpu::BindGroup>,
    ind_scatter_bg_p2: Option<wgpu::BindGroup>,
    bridge_bg: Option<wgpu::BindGroup>,

    capacity_clusters: u32,
    vis_clusters_capacity: u32,
    capacity_instances: u32,
    bound_pool_gen: u64,
    bound_hiz_gen: u64,
    pub vis_clusters_gen: u64,
    pub ping: usize,
    pub history_valid: bool,
    two_level_active: bool,
    last_inst_desc_count: u32,
    last_cluster_count: u32,
    last_freeze_vis: bool,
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
        let inst_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("instance_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/instance_cull.wgsl").into()),
        });
        let ind_eval_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cluster_cull_indirect_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/cluster_cull_indirect.wgsl").into(),
            ),
        });
        let ind_scatter_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cluster_cull_indirect_scatter_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/cluster_cull_indirect_scatter.wgsl").into(),
            ),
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

        let make_pipe = |module: &wgpu::ShaderModule,
                         pipe_layout: &wgpu::PipelineLayout,
                         entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(pipe_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let eval_pipeline = make_pipe(&shader, &layout, "cs_cluster_cull_eval");
        let spine_pipeline = make_pipe(&shader, &layout, "cs_cluster_scan_spine");
        let scatter_pipeline = make_pipe(&shader, &layout, "cs_cluster_scatter");

        // Stage 0: Per-instance frustum + sub-pixel cull (5/8 storage buffers)
        let inst_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instance_cull_bgl"),
            entries: &[
                uniform_entry(0, false),
                uniform_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let inst_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("instance_cull_layout"),
            bind_group_layouts: &[&inst_bgl],
            push_constant_ranges: &[],
        });
        let inst_eval_pipeline = make_pipe(&inst_shader, &inst_layout, "cs_instance_cull_eval");
        let inst_spine_pipeline = make_pipe(&inst_shader, &inst_layout, "cs_instance_cull_spine");
        let inst_scatter_pipeline =
            make_pipe(&inst_shader, &inst_layout, "cs_instance_cull_scatter");

        // Stage 1A: Indirect cluster eval (exact 8/8 storage buffers + Hi-Z texture)
        let ind_eval_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cluster_cull_ind_eval_bgl"),
            entries: &[
                uniform_entry(0, false),
                uniform_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, true),
                storage_entry(9, true),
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
        let ind_eval_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cluster_cull_ind_eval_layout"),
            bind_group_layouts: &[&ind_eval_bgl],
            push_constant_ranges: &[],
        });
        let ind_eval_pipeline = make_pipe(
            &ind_eval_shader,
            &ind_eval_layout,
            "cs_cluster_cull_eval_indirect",
        );

        // Stage 1B: Indirect cluster spine + scatter (6/8 storage buffers)
        let ind_scatter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cluster_cull_ind_scatter_bgl"),
            entries: &[
                uniform_entry(0, false),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
        });
        let ind_scatter_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cluster_cull_ind_scatter_layout"),
            bind_group_layouts: &[&ind_scatter_bgl],
            push_constant_ranges: &[],
        });
        let ind_spine_pipeline = make_pipe(
            &ind_scatter_shader,
            &ind_scatter_layout,
            "cs_cluster_scan_spine_indirect",
        );
        let ind_scatter_pipeline = make_pipe(
            &ind_scatter_shader,
            &ind_scatter_layout,
            "cs_cluster_scatter_indirect",
        );

        let bridge_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cluster_bridge_bgl"),
            entries: &[storage_entry(0, true), storage_entry(1, false)],
        });
        let bridge_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cluster_bridge_layout"),
            bind_group_layouts: &[&bridge_bgl],
            push_constant_ranges: &[],
        });
        let bridge_pipeline = make_pipe(&bridge_shader, &bridge_layout, "cs_cluster_bridge_p1_to_p2");

        let make_u = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let initial_cap = 64u32;
        let initial_inst_cap = 64u32;
        let (vis_a, vis_b, eval_b, wg_b, vis_c) = allocate_cluster_cull_buffers(device, initial_cap);
        let (inst_eval_buf, inst_wg_sums_buf, surviving_insts_buf) =
            allocate_instance_cull_buffers(device, initial_inst_cap);
        let cull_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster_cull_meta_dispatch"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE
                | engine_gpu::context::INDIRECT_USAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            bgl,
            eval_pipeline,
            spine_pipeline,
            scatter_pipeline,
            inst_bgl,
            inst_eval_pipeline,
            inst_spine_pipeline,
            inst_scatter_pipeline,
            ind_eval_bgl,
            ind_eval_pipeline,
            ind_scatter_bgl,
            ind_spine_pipeline,
            ind_scatter_pipeline,
            bridge_bgl,
            bridge_pipeline,
            cfg_p1_buf: make_u("cluster_cull_cfg_p1", std::mem::size_of::<ClusterCullUniform>() as u64),
            cfg_p2_buf: make_u("cluster_cull_cfg_p2", std::mem::size_of::<ClusterCullUniform>() as u64),
            inst_cfg_buf: make_u("instance_cull_cfg", std::mem::size_of::<InstanceCullUniform>() as u64),
            vis_bitset_a: vis_a,
            vis_bitset_b: vis_b,
            cluster_eval_buf: eval_b,
            wg_counts_buf: wg_b,
            vis_clusters_buf: vis_c,
            cull_meta_buf,
            inst_eval_buf,
            inst_wg_sums_buf,
            surviving_insts_buf,
            bg_p1_ping: [None, None],
            bg_p2_ping: [None, None],
            inst_bg: None,
            ind_eval_bg_p1_ping: [None, None],
            ind_eval_bg_p2_ping: [None, None],
            ind_scatter_bg_p1: None,
            ind_scatter_bg_p2: None,
            bridge_bg: None,
            capacity_clusters: initial_cap,
            vis_clusters_capacity: initial_cap,
            capacity_instances: initial_inst_cap,
            bound_pool_gen: 0,
            bound_hiz_gen: 0,
            vis_clusters_gen: 1,
            ping: 0,
            history_valid: false,
            two_level_active: false,
            last_inst_desc_count: 0,
            last_cluster_count: 0,
            last_freeze_vis: false,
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

    pub fn surviving_insts_buf(&self) -> &wgpu::Buffer {
        &self.surviving_insts_buf
    }

    #[inline]
    pub fn is_two_level_active(&self) -> bool {
        self.two_level_active
    }

    pub fn invalidate_history(&mut self) {
        self.history_valid = false;
        self.static_frames = 0;
    }

    /// True once camera + base instances have converged for >= 2 static frames with valid Hi-Z history,
    /// meaning Phase 2 disocclusion will yield 0 new clusters and Phase 2 / Hi-Z rebuild can be skipped.
    #[inline]
    pub fn is_static_converged(&self) -> bool {
        self.static_frames >= 2 && self.history_valid
    }

    /// Pre-allocate cluster culler GPU buffers to `min_clusters` so SPXG v2 streaming avoids mid-stream reallocations.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, min_clusters: u32) -> bool {
        let count = min_clusters.max(1);
        if count <= self.capacity_clusters {
            return false;
        }
        let new_cap = count.next_power_of_two().max(64);
        let (vis_a, vis_b, eval_b, wg_b, vis_c) = allocate_cluster_cull_buffers(device, new_cap);
        self.vis_bitset_a = vis_a;
        self.vis_bitset_b = vis_b;
        self.cluster_eval_buf = eval_b;
        self.wg_counts_buf = wg_b;
        self.vis_clusters_buf = vis_c;
        self.capacity_clusters = new_cap;
        self.vis_clusters_capacity = new_cap;
        self.vis_clusters_gen = self.vis_clusters_gen.wrapping_add(1).max(1);
        self.history_valid = false;
        self.static_frames = 0;
        self.bg_p1_ping = [None, None];
        self.bg_p2_ping = [None, None];
        self.inst_bg = None;
        self.ind_eval_bg_p1_ping = [None, None];
        self.ind_eval_bg_p2_ping = [None, None];
        self.ind_scatter_bg_p1 = None;
        self.ind_scatter_bg_p2 = None;
        self.bound_pool_gen = 0;
        true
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
        max_vis_clusters: u32,
        splat_scale_mult: f32,
        lod_settings: engine_render_config::render_settings::LodSettings,
        force_all_p1_no_history: bool,
        hiz: &OcclusionHiZ,
        inst_cull: InstanceCullInputs<'_>,
    ) {
        let count = cluster_count.max(1);
        let vis_cap_target = count.min(max_vis_clusters.max(64)).max(64);
        let mut realloc = false;
        if count > self.capacity_clusters || vis_cap_target != self.vis_clusters_capacity {
            let new_cap = count.max(self.capacity_clusters).next_power_of_two().max(64);
            let new_vis_cap = vis_cap_target.max(64);
            let (vis_a, vis_b, eval_b, wg_b, vis_c) =
                allocate_cluster_cull_buffers_split(device, new_cap, new_vis_cap);
            self.vis_bitset_a = vis_a;
            self.vis_bitset_b = vis_b;
            self.cluster_eval_buf = eval_b;
            self.wg_counts_buf = wg_b;
            self.vis_clusters_buf = vis_c;
            self.capacity_clusters = new_cap;
            self.vis_clusters_capacity = new_vis_cap;
            self.vis_clusters_gen = self.vis_clusters_gen.wrapping_add(1).max(1);
            self.history_valid = false;
            self.static_frames = 0;
            realloc = true;
        }

        let want_inst_cap = inst_cull.desc_count.max(64);
        if want_inst_cap > self.capacity_instances {
            let new_inst_cap = want_inst_cap.next_power_of_two().max(64);
            let (ie, iwg, surv) = allocate_instance_cull_buffers(device, new_inst_cap);
            self.inst_eval_buf = ie;
            self.inst_wg_sums_buf = iwg;
            self.surviving_insts_buf = surv;
            self.capacity_instances = new_inst_cap;
            realloc = true;
        }

        if pool_gen != self.bound_pool_gen || cluster_count != self.last_cluster_count {
            self.history_valid = false;
            self.static_frames = 0;
            self.last_cluster_count = cluster_count;
        }

        let want_two_level = inst_cull.ready
            && (inst_cull.has_lod_or_hlod || (inst_cull.desc_count >= 4 && cluster_count >= 256));
        if want_two_level != self.two_level_active {
            self.history_valid = false;
            self.static_frames = 0;
            self.two_level_active = want_two_level;
        }
        self.last_inst_desc_count = inst_cull.desc_count;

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
                self.ind_eval_bg_p1_ping[p] =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("cluster_cull_ind_eval_p1_bg_{p}")),
                        layout: &self.ind_eval_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: self.cfg_p1_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: clusters_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: prev_b.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: curr_b.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: self.cluster_eval_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 7, resource: self.wg_counts_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 8, resource: self.surviving_insts_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 9, resource: inst_cull.source_chunk_cids_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(hiz.full_view()) },
                        ],
                    }));
                self.ind_eval_bg_p2_ping[p] =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("cluster_cull_ind_eval_p2_bg_{p}")),
                        layout: &self.ind_eval_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: self.cfg_p2_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: clusters_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: prev_b.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: curr_b.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: self.cluster_eval_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 7, resource: self.wg_counts_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 8, resource: self.surviving_insts_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 9, resource: inst_cull.source_chunk_cids_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(hiz.full_view()) },
                        ],
                    }));
            }
            self.inst_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("instance_cull_bg"),
                layout: &self.inst_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.inst_cfg_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: inst_cull.descs_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: instances_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.inst_eval_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.inst_wg_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.surviving_insts_buf.as_entire_binding() },
                ],
            }));
            self.ind_scatter_bg_p1 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cluster_cull_ind_scatter_p1_bg"),
                layout: &self.ind_scatter_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.cfg_p1_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: clusters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.cluster_eval_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.wg_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.vis_clusters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.cull_meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.surviving_insts_buf.as_entire_binding() },
                ],
            }));
            self.ind_scatter_bg_p2 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cluster_cull_ind_scatter_p2_bg"),
                layout: &self.ind_scatter_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.cfg_p2_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: clusters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.cluster_eval_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.wg_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.vis_clusters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.cull_meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.surviving_insts_buf.as_entire_binding() },
                ],
            }));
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
        if !force_all_p1_no_history {
            let cam_same = cam_vp == self.last_cam_vp && inst_write_count == self.last_inst_write_count;
            if cam_same && self.history_valid {
                self.static_frames = self.static_frames.saturating_add(1);
            } else {
                self.static_frames = 0;
            }
            self.last_cam_vp = cam_vp;
            self.last_inst_write_count = inst_write_count;
        }

        let num_wgs = cluster_count.div_ceil(CLUSTER_SIZE).max(1);
        let force_all_p1 = if force_all_p1_no_history || !self.history_valid {
            1u32
        } else {
            0u32
        };
        let lod_bit = if lod_settings.enabled { 2u32 } else { 0u32 };
        let tree_lod_bit = if lod_settings.enabled && lod_settings.cluster_tree_lod {
            8u32
        } else {
            0u32
        };
        let forced_lod_bits = lod_settings
            .forced_lod
            .map(|l| ((l.min(6) as u32) + 1) << 4)
            .unwrap_or(0u32);
        // Freeze history update once converged on a static camera (>= 2 identical frames) so vis_prev never oscillates.
        let freeze_vis = if force_all_p1_no_history || self.static_frames >= 2 {
            4u32
        } else {
            0u32
        };
        self.last_freeze_vis = freeze_vis != 0;

        let lod_bias = lod_settings.lod_bias.clamp(0.1, 4.0);
        let subpx_thresh = lod_settings.subpixel_cull_px.clamp(0.0, 4.0);
        let lod_density = (lod_settings.lod_density_mult * lod_bias).clamp(0.05, 8.0);
        let err_thresh_eff = (lod_settings.pixel_error_threshold / lod_bias).clamp(0.15, 32.0);
        let hyst = lod_settings.hysteresis.clamp(0.0, 0.35);

        let hiz_dims = [hiz.width, hiz.height, hiz.max_mip(), 0];
        let params = [splat_scale_mult.max(0.1), subpx_thresh, lod_density, 1.5e-3];
        let lod_params = [err_thresh_eff, hyst, lod_bias, 0.0];
        let common_flags = force_all_p1 | lod_bit | freeze_vis | tree_lod_bit | forced_lod_bits;

        let cfg_p1 = ClusterCullUniform {
            counts_flags: [cluster_count, num_wgs, 0, common_flags],
            hiz_dims,
            params,
            lod_params,
        };
        let cfg_p2 = ClusterCullUniform {
            counts_flags: [cluster_count, num_wgs, 1, common_flags],
            hiz_dims,
            params,
            lod_params,
        };
        queue.write_buffer(&self.cfg_p1_buf, 0, bytemuck::bytes_of(&cfg_p1));
        queue.write_buffer(&self.cfg_p2_buf, 0, bytemuck::bytes_of(&cfg_p2));

        if self.two_level_active {
            let inst_wgs = inst_cull.desc_count.div_ceil(CLUSTER_SIZE).max(1);
            let mut inst_lod_flags = 0u32;
            if lod_settings.enabled {
                inst_lod_flags |= 1u32;
            }
            if lod_settings.hlod_enabled {
                inst_lod_flags |= 2u32;
            }
            if let Some(fl) = lod_settings.forced_lod {
                inst_lod_flags |= ((fl.min(6) as u32) + 1) << 2;
            }
            let inst_cfg = InstanceCullUniform {
                counts_flags: [
                    inst_cull.desc_count,
                    inst_wgs,
                    self.capacity_instances,
                    self.capacity_clusters,
                ],
                params: [
                    splat_scale_mult.max(0.1),
                    subpx_thresh,
                    lod_bias,
                    f32::from_bits(inst_lod_flags),
                ],
            };
            queue.write_buffer(&self.inst_cfg_buf, 0, bytemuck::bytes_of(&inst_cfg));
        }
    }

    pub fn encode_phase1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cluster_count: u32,
        profiler: Option<&crate::gpu_profiler::GpuTimestampProfiler>,
    ) {
        if self.two_level_active {
            let (Some(inst_bg), Some(eval_bg), Some(scatter_bg)) = (
                &self.inst_bg,
                &self.ind_eval_bg_p1_ping[self.ping],
                &self.ind_scatter_bg_p1,
            ) else {
                return;
            };
            let inst_wgs = self.last_inst_desc_count.div_ceil(CLUSTER_SIZE).max(1);
            {
                let mut ipass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("instance_cull_pass"),
                    timestamp_writes: profiler.and_then(|p| p.compute_writes("instance_cull")),
                });
                ipass.set_bind_group(0, inst_bg, &[]);
                ipass.set_pipeline(&self.inst_eval_pipeline);
                ipass.dispatch_workgroups(inst_wgs, 1, 1);

                ipass.set_pipeline(&self.inst_spine_pipeline);
                ipass.dispatch_workgroups(1, 1, 1);

                ipass.set_pipeline(&self.inst_scatter_pipeline);
                ipass.dispatch_workgroups(inst_wgs, 1, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cluster_cull_p1_indirect_pass"),
                    timestamp_writes: profiler.and_then(|p| p.compute_writes("cluster_cull_p1")),
                });
                cpass.set_bind_group(0, eval_bg, &[]);
                cpass.set_pipeline(&self.ind_eval_pipeline);
                cpass.dispatch_workgroups_indirect(&self.surviving_insts_buf, 0);

                cpass.set_bind_group(0, scatter_bg, &[]);
                cpass.set_pipeline(&self.ind_spine_pipeline);
                cpass.dispatch_workgroups(1, 1, 1);

                cpass.set_pipeline(&self.ind_scatter_pipeline);
                cpass.dispatch_workgroups_indirect(&self.surviving_insts_buf, 0);
            }
            return;
        }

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
        if self.two_level_active {
            let (Some(eval_bg), Some(scatter_bg)) = (
                &self.ind_eval_bg_p2_ping[self.ping],
                &self.ind_scatter_bg_p2,
            ) else {
                return;
            };
            if !self.last_freeze_vis {
                let curr_b = if self.ping == 0 {
                    &self.vis_bitset_b
                } else {
                    &self.vis_bitset_a
                };
                encoder.clear_buffer(curr_b, 0, None);
            }
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cluster_cull_p2_indirect_pass"),
                timestamp_writes: profiler.and_then(|p| p.compute_writes("cluster_cull_p2")),
            });
            cpass.set_bind_group(0, eval_bg, &[]);
            cpass.set_pipeline(&self.ind_eval_pipeline);
            cpass.dispatch_workgroups_indirect(&self.surviving_insts_buf, 0);

            cpass.set_bind_group(0, scatter_bg, &[]);
            cpass.set_pipeline(&self.ind_spine_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);

            cpass.set_pipeline(&self.ind_scatter_pipeline);
            cpass.dispatch_workgroups_indirect(&self.surviving_insts_buf, 0);
            return;
        }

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
    allocate_cluster_cull_buffers_split(device, cap_clusters, cap_clusters)
}

fn allocate_cluster_cull_buffers_split(
    device: &wgpu::Device,
    cap_clusters: u32,
    vis_cap_clusters: u32,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let cap = cap_clusters.max(64) as u64;
    let vis_cap = vis_cap_clusters.max(64) as u64;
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
        // 8 bytes/cluster (`vec2<u32>`) serves both 1-level `array<u32>` and 2-level `(eval_word, cid)`.
        size: cap * 8,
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
        size: vis_cap * std::mem::size_of::<SplatClusterGpu>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (vis_a, vis_b, eval_b, wg_b, vis_c)
}

fn allocate_instance_cull_buffers(
    device: &wgpu::Device,
    cap_instances: u32,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let cap = cap_instances.max(64) as u64;
    let inst_eval = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("instance_cull_eval"),
        size: cap * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let inst_wg_sums = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("instance_cull_wg_sums"),
        // 32B per workgroup (`WgBucketSums` = 2x vec4<u32>) + 1 trailing slot for global bucket bases.
        size: (cap.div_ceil(256).max(1) + 1) * 32,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let surviving_insts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("instance_cull_surviving"),
        // Element 0 is the 32B indirect dispatch header + [1..=cap] surviving instance descriptors.
        size: (1 + cap) * 32,
        usage: wgpu::BufferUsages::STORAGE
            | engine_gpu::context::INDIRECT_USAGE
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (inst_eval, inst_wg_sums, surviving_insts)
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
