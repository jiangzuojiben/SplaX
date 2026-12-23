//! Phase 2: Half-Resolution Jittered World RC SH Lookup + Edge-Avoiding À-Trous Wavelet Denoiser
//! + Geometry-Aware Bilateral Upsample & Per-Pixel BentNormal SH Evaluation.
//!
//! Strictly adheres to WebGPU Core `Limits::default()`:
//! - `cs_wrc_reconstruct`:   5/8 SB, 4/16 Sampled Tex, 4/4 Storage Tex
//! - `cs_wrc_atrous`:        0/8 SB, 6/16 Sampled Tex, 4/4 Storage Tex
//! - `cs_wrc_upsample_eval`: 0/8 SB, 7/16 Sampled Tex, 1/4 Storage Tex

use bytemuck::{Pod, Zeroable};

use crate::graph::{LayoutKey, PhysicalId};

/// 32-byte uniform shared by `cs_wrc_reconstruct`, `cs_wrc_atrous`, and `cs_wrc_upsample_eval`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct WrcReconstructUniform {
    /// `[half_w, half_h, out_w, out_h]`
    pub dims: [u32; 4],
    /// `[atrous_step, debug_mode, flags (bit0=ao_on, bit1=show_sky, bit2=enable_jitter), reserved]`
    pub params: [u32; 4],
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

fn storage_ro_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_2d_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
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

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_tex_rgba16f_write(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

pub struct WrcReconstructPipelines {
    pub reconstruct_bgl: wgpu::BindGroupLayout,
    pub reconstruct_layout_key: LayoutKey,
    pub reconstruct_pipeline: wgpu::ComputePipeline,
    pub atrous_bgl: wgpu::BindGroupLayout,
    pub atrous_layout_key: LayoutKey,
    pub atrous_pipeline: wgpu::ComputePipeline,
    pub upsample_bgl: wgpu::BindGroupLayout,
    pub upsample_layout_key: LayoutKey,
    pub upsample_pipeline: wgpu::ComputePipeline,
    /// Dedicated 32-byte uniform buffers for `[reconstruct/upsample, atrous_step1, atrous_step2, atrous_step4]`.
    pub u_bufs: [wgpu::Buffer; 4],
    pub u_pids: [PhysicalId; 4],
}

impl WrcReconstructPipelines {
    pub fn new(device: &wgpu::Device, wgsl_src: &str) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrc_reconstruct_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let labels = [
            "wrc_rec_u_main",
            "wrc_rec_u_atrous1",
            "wrc_rec_u_atrous2",
            "wrc_rec_u_atrous4",
        ];
        let u_bufs = labels.map(|label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<WrcReconstructUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let u_pids = [
            PhysicalId::next(),
            PhysicalId::next(),
            PhysicalId::next(),
            PhysicalId::next(),
        ];

        // Pass 2A: cs_wrc_reconstruct (6/8 SB, 5/16 Sampled Tex, 4/4 Storage Tex)
        let reconstruct_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wrc_reconstruct_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                uniform_entry(3),
                tex_2d_entry(4, false),
                tex_2d_entry(5, false),
                tex_3d_filterable_entry(6),
                sampler_entry(7),
                tex_2d_entry(8, false),
                storage_ro_entry(9),
                storage_ro_entry(10),
                storage_tex_rgba16f_write(11),
                storage_tex_rgba16f_write(12),
                storage_tex_rgba16f_write(13),
                storage_tex_rgba16f_write(14),
                uniform_entry(21),
                storage_ro_entry(22),
                storage_ro_entry(23),
                storage_ro_entry(24),
                tex_2d_uint_entry(25),
                storage_ro_entry(26),
            ],
        });
        let reconstruct_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wrc_reconstruct_pl"),
            bind_group_layouts: &[&reconstruct_bgl],
            push_constant_ranges: &[],
        });
        let reconstruct_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrc_reconstruct_pipeline"),
            layout: Some(&reconstruct_pl),
            module: &shader,
            entry_point: Some("cs_wrc_reconstruct"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 2B: cs_wrc_atrous (0/8 SB, 6/16 Sampled Tex, 4/4 Storage Tex)
        let atrous_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wrc_atrous_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(3),
                tex_2d_entry(4, false),
                tex_2d_entry(5, false),
                storage_tex_rgba16f_write(11),
                storage_tex_rgba16f_write(12),
                storage_tex_rgba16f_write(13),
                storage_tex_rgba16f_write(14),
                tex_2d_entry(15, false),
                tex_2d_entry(16, false),
                tex_2d_entry(17, false),
                tex_2d_entry(18, false),
            ],
        });
        let atrous_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wrc_atrous_pl"),
            bind_group_layouts: &[&atrous_bgl],
            push_constant_ranges: &[],
        });
        let atrous_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrc_atrous_pipeline"),
            layout: Some(&atrous_pl),
            module: &shader,
            entry_point: Some("cs_wrc_atrous"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 2C: cs_wrc_upsample_eval (0/8 SB, 7/16 Sampled Tex, 1/4 Storage Tex)
        let upsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wrc_upsample_eval_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                uniform_entry(3),
                tex_2d_entry(4, false),
                tex_2d_entry(5, false),
                tex_2d_entry(15, false),
                tex_2d_entry(16, false),
                tex_2d_entry(17, false),
                tex_2d_entry(18, false),
                tex_2d_entry(19, false),
                storage_tex_rgba16f_write(20),
            ],
        });
        let upsample_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wrc_upsample_eval_pl"),
            bind_group_layouts: &[&upsample_bgl],
            push_constant_ranges: &[],
        });
        let upsample_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrc_upsample_eval_pipeline"),
            layout: Some(&upsample_pl),
            module: &shader,
            entry_point: Some("cs_wrc_upsample_eval"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            reconstruct_bgl,
            reconstruct_layout_key: LayoutKey::next(),
            reconstruct_pipeline,
            atrous_bgl,
            atrous_layout_key: LayoutKey::next(),
            atrous_pipeline,
            upsample_bgl,
            upsample_layout_key: LayoutKey::next(),
            upsample_pipeline,
            u_bufs,
            u_pids,
        }
    }

    pub fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        half_w: u32,
        half_h: u32,
        out_w: u32,
        out_h: u32,
        debug_mode: u32,
        ao_on: bool,
        show_sky: bool,
        enable_jitter: bool,
    ) {
        let flags = (if ao_on { 1u32 } else { 0u32 })
            | (if show_sky { 2u32 } else { 0u32 })
            | (if enable_jitter { 4u32 } else { 0u32 });
        let steps = [0u32, 1u32, 2u32, 4u32];
        for (i, &step) in steps.iter().enumerate() {
            let u = WrcReconstructUniform {
                dims: [half_w, half_h, out_w, out_h],
                params: [step, debug_mode, flags, 0],
            };
            queue.write_buffer(&self.u_bufs[i], 0, bytemuck::bytes_of(&u));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn make_wrc_reconstruct_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cam_buf: &wgpu::Buffer,
    lighting_buf: &wgpu::Buffer,
    wrc_u_buf: &wgpu::Buffer,
    rec_u_buf: &wgpu::Buffer,
    gbuf_depth: &wgpu::TextureView,
    gbuf_normal: &wgpu::TextureView,
    wrc_clipmap_sh: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
    blue_noise: &wgpu::TextureView,
    wrc_indirection: &wgpu::Buffer,
    wrc_probe_sh: &wgpu::Buffer,
    out_sh_r: &wgpu::TextureView,
    out_sh_g: &wgpu::TextureView,
    out_sh_b: &wgpu::TextureView,
    out_sh_meta: &wgpu::TextureView,
    sc_u_buf: &wgpu::Buffer,
    sc_indirection: &wgpu::Buffer,
    sc_patch_geom: &wgpu::Buffer,
    sc_patch_irrad: &wgpu::Buffer,
    gbuf_instance: &wgpu::TextureView,
    instances_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_reconstruct_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: lighting_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wrc_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: rec_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(gbuf_depth) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(gbuf_normal) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(wrc_clipmap_sh) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(blue_noise) },
            wgpu::BindGroupEntry { binding: 9, resource: wrc_indirection.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: wrc_probe_sh.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(out_sh_r) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(out_sh_g) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(out_sh_b) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(out_sh_meta) },
            wgpu::BindGroupEntry { binding: 21, resource: sc_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 22, resource: sc_indirection.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 23, resource: sc_patch_geom.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 24, resource: sc_patch_irrad.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 25, resource: wgpu::BindingResource::TextureView(gbuf_instance) },
            wgpu::BindGroupEntry { binding: 26, resource: instances_buf.as_entire_binding() },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub fn make_wrc_atrous_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cam_buf: &wgpu::Buffer,
    rec_u_buf: &wgpu::Buffer,
    gbuf_depth: &wgpu::TextureView,
    gbuf_normal: &wgpu::TextureView,
    out_sh_r: &wgpu::TextureView,
    out_sh_g: &wgpu::TextureView,
    out_sh_b: &wgpu::TextureView,
    out_sh_meta: &wgpu::TextureView,
    in_sh_r: &wgpu::TextureView,
    in_sh_g: &wgpu::TextureView,
    in_sh_b: &wgpu::TextureView,
    in_sh_meta: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_atrous_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: rec_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(gbuf_depth) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(gbuf_normal) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(out_sh_r) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(out_sh_g) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(out_sh_b) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(out_sh_meta) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(in_sh_r) },
            wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(in_sh_g) },
            wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(in_sh_b) },
            wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(in_sh_meta) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub fn make_wrc_upsample_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cam_buf: &wgpu::Buffer,
    lighting_buf: &wgpu::Buffer,
    wrc_u_buf: &wgpu::Buffer,
    rec_u_buf: &wgpu::Buffer,
    gbuf_depth: &wgpu::TextureView,
    gbuf_normal: &wgpu::TextureView,
    in_sh_r: &wgpu::TextureView,
    in_sh_g: &wgpu::TextureView,
    in_sh_b: &wgpu::TextureView,
    in_sh_meta: &wgpu::TextureView,
    ao_bent_tex: &wgpu::TextureView,
    out_diffuse: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrc_upsample_eval_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: lighting_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wrc_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: rec_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(gbuf_depth) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(gbuf_normal) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(in_sh_r) },
            wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(in_sh_g) },
            wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(in_sh_b) },
            wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(in_sh_meta) },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(ao_bent_tex) },
            wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(out_diffuse) },
        ],
    })
}
