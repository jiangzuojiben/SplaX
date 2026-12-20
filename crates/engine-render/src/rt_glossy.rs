//! P2: Half-Resolution 1-spp Cluster-BVH Glossy Ray-Gaussian Reflection System.
//!
//! Directly reuses `ShadowBvhSystem`'s 2-level TLAS + 8-Splat Sub-Cluster Micro-Tree
//! (zero extra acceleration structure!) to trace off-screen & occluded glossy reflections
//! for smooth/metallic surfaces (`eff_rough < rt_glossy_max_roughness`), followed by
//! virtual-reflection-point temporal reprojection + 2-pass roughness-adaptive À-Trous denoising.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::graph::{LayoutKey, PhysicalId};

/// 80-byte GPU uniform shared by `rt_glossy_trace.wgsl` and `rt_glossy_denoise.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RtGlossyUniform {
    /// `[trace_w, trace_h, full_w, full_h]`
    pub dims: [f32; 4],
    /// `[splat_scale, inv_splat_scale_sq, max_rough, max_trace_dist]`
    pub params_a: [f32; 4],
    /// `[frame_index, bvh_node_count, flags (bit0=active, bit1=hist_valid, bit2=anim_on), total_splats]`
    pub counts_flags: [u32; 4],
    /// `[sun_dir.xyz, sun_intensity]`
    pub sun_dir_int: [f32; 4],
    /// `[sun_color.rgb, atrous_step]`
    pub sun_col_step: [f32; 4],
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

fn tex_3d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn storage_tex_rgba16f_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn create_half_rgba16f(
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
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Per-viewport half-res ping-pong targets for 1-spp Glossy Ray-Gaussian Reflections.
pub struct RtGlossyViewTargets {
    pub half_w: u32,
    pub half_h: u32,
    pub target_gen: u64,
    pub raw_tex: wgpu::Texture,
    pub raw_view: wgpu::TextureView,
    pub hist_tex: [wgpu::Texture; 2],
    pub hist_view: [wgpu::TextureView; 2],
    pub atrous_tmp_tex: wgpu::Texture,
    pub atrous_tmp_view: wgpu::TextureView,
    pub out_tex: wgpu::Texture,
    pub out_view: wgpu::TextureView,
    pub geom_tex: [wgpu::Texture; 2],
    pub geom_view: [wgpu::TextureView; 2],
    pub output_pid: PhysicalId,

    pub history_valid: bool,
    pub ping: usize,
    pub frame_counter: u32,
}

impl RtGlossyViewTargets {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let (raw_tex, raw_view) = create_half_rgba16f(device, "rt_glossy_raw", 64, 64);
        let (h0, h0v) = create_half_rgba16f(device, "rt_glossy_hist_0", 64, 64);
        let (h1, h1v) = create_half_rgba16f(device, "rt_glossy_hist_1", 64, 64);
        let (at_tex, at_view) = create_half_rgba16f(device, "rt_glossy_atrous_tmp", 64, 64);
        let (out_tex, out_view) = create_half_rgba16f(device, "rt_glossy_out", 64, 64);
        let (g0, g0v) = create_half_rgba16f(device, "rt_glossy_geom_0", 64, 64);
        let (g1, g1v) = create_half_rgba16f(device, "rt_glossy_geom_1", 64, 64);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rt_glossy_init_clear"),
        });
        {
            let _rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt_glossy_out_clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        queue.submit(Some(enc.finish()));

        Self {
            half_w: 64,
            half_h: 64,
            target_gen: 1,
            raw_tex,
            raw_view,
            hist_tex: [h0, h1],
            hist_view: [h0v, h1v],
            atrous_tmp_tex: at_tex,
            atrous_tmp_view: at_view,
            out_tex,
            out_view,
            geom_tex: [g0, g1],
            geom_view: [g0v, g1v],
            output_pid: PhysicalId::next(),
            history_valid: false,
            ping: 0,
            frame_counter: 0,
        }
    }

    pub fn invalidate_history(&mut self) {
        self.history_valid = false;
    }

    pub fn ensure_trace_res(&mut self, device: &wgpu::Device, full_w: u32, full_h: u32) {
        let hw = full_w.div_ceil(2).max(1);
        let hh = full_h.div_ceil(2).max(1);
        if hw == self.half_w && hh == self.half_h {
            return;
        }
        let (raw_tex, raw_view) = create_half_rgba16f(device, "rt_glossy_raw", hw, hh);
        let (h0, h0v) = create_half_rgba16f(device, "rt_glossy_hist_0", hw, hh);
        let (h1, h1v) = create_half_rgba16f(device, "rt_glossy_hist_1", hw, hh);
        let (at_tex, at_view) = create_half_rgba16f(device, "rt_glossy_atrous_tmp", hw, hh);
        let (out_tex, out_view) = create_half_rgba16f(device, "rt_glossy_out", hw, hh);
        let (g0, g0v) = create_half_rgba16f(device, "rt_glossy_geom_0", hw, hh);
        let (g1, g1v) = create_half_rgba16f(device, "rt_glossy_geom_1", hw, hh);
        self.raw_tex = raw_tex;
        self.raw_view = raw_view;
        self.hist_tex = [h0, h1];
        self.hist_view = [h0v, h1v];
        self.atrous_tmp_tex = at_tex;
        self.atrous_tmp_view = at_view;
        self.out_tex = out_tex;
        self.out_view = out_view;
        self.geom_tex = [g0, g1];
        self.geom_view = [g0v, g1v];
        self.half_w = hw;
        self.half_h = hh;
        self.output_pid = PhysicalId::next();
        self.target_gen = self.target_gen.wrapping_add(1).max(1);
        self.history_valid = false;
    }

    pub fn active_view(&self) -> &wgpu::TextureView {
        &self.out_view
    }
}

/// Device-shared GPU compute pipelines & uniform buffers for 1-spp Glossy Ray-Gaussian Reflections.
pub struct RtGlossySystem {
    pub trace_bgl: wgpu::BindGroupLayout,
    pub trace_layout_key: LayoutKey,
    pub trace_pipeline: wgpu::ComputePipeline,

    pub denoise_bgl: wgpu::BindGroupLayout,
    pub denoise_layout_key: LayoutKey,
    pub temporal_pipeline: wgpu::ComputePipeline,
    pub atrous_pipeline: wgpu::ComputePipeline,

    pub glossy_u_buf: wgpu::Buffer,
    pub atrous_u_bufs: [wgpu::Buffer; 2],
    pub u_pid: PhysicalId,
}

impl RtGlossySystem {
    pub fn new(
        device: &wgpu::Device,
        trace_wgsl: &str,
        denoise_wgsl: &str,
    ) -> Self {
        let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_glossy_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(trace_wgsl.into()),
        });
        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_glossy_trace_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, true),
                tex_2d_entry(9, false),
                tex_2d_entry(10, false),
                tex_2d_entry(11, false),
                tex_2d_uint_entry(12),
                tex_2d_entry(13, false),
                tex_3d_entry(14),
                tex_2d_entry(15, true),
                sampler_entry(16),
                storage_tex_rgba16f_entry(17),
                uniform_entry(18),
                storage_entry(19, true),
                uniform_entry(20),
            ],
        });
        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_glossy_trace_layout"),
            bind_group_layouts: &[&trace_bgl],
            push_constant_ranges: &[],
        });
        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_rt_glossy_trace"),
            layout: Some(&trace_layout),
            module: &trace_shader,
            entry_point: Some("cs_rt_glossy_trace"),
            compilation_options: Default::default(),
            cache: None,
        });

        let denoise_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_glossy_denoise_wgsl"),
            source: wgpu::ShaderSource::Wgsl(denoise_wgsl.into()),
        });
        let denoise_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_glossy_denoise_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                tex_2d_entry(3, false),
                tex_2d_entry(4, false),
                tex_2d_entry(5, false),
                tex_2d_entry(6, false),
                tex_2d_uint_entry(7),
                tex_2d_entry(8, false),
                tex_2d_entry(9, false),
                storage_tex_rgba16f_entry(10),
                storage_tex_rgba16f_entry(11),
            ],
        });
        let denoise_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_glossy_denoise_layout"),
            bind_group_layouts: &[&denoise_bgl],
            push_constant_ranges: &[],
        });
        let temporal_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_rt_glossy_temporal"),
            layout: Some(&denoise_layout),
            module: &denoise_shader,
            entry_point: Some("cs_rt_glossy_temporal"),
            compilation_options: Default::default(),
            cache: None,
        });
        let atrous_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_rt_glossy_atrous"),
            layout: Some(&denoise_layout),
            module: &denoise_shader,
            entry_point: Some("cs_rt_glossy_atrous"),
            compilation_options: Default::default(),
            cache: None,
        });

        let glossy_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_glossy_u"),
            size: std::mem::size_of::<RtGlossyUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let atrous_u_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("rt_glossy_atrous_u_{i}")),
                size: std::mem::size_of::<RtGlossyUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        Self {
            trace_bgl,
            trace_layout_key: LayoutKey::next(),
            trace_pipeline,
            denoise_bgl,
            denoise_layout_key: LayoutKey::next(),
            temporal_pipeline,
            atrous_pipeline,
            glossy_u_buf,
            atrous_u_bufs,
            u_pid: PhysicalId::next(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &self,
        view: &mut RtGlossyViewTargets,
        queue: &wgpu::Queue,
        full_w: u32,
        full_h: u32,
        splat_scale: f32,
        max_rough: f32,
        max_trace_dist: f32,
        bvh_node_count: u32,
        total_splats: u32,
        sun_dir: Vec3,
        sun_color: [f32; 3],
        sun_intensity: f32,
        active: bool,
        allow_temporal_history: bool,
        anim_on: bool,
    ) -> (usize, usize) {
        let hist_valid = view.history_valid && allow_temporal_history && active;
        let mut flags = 0u32;
        if active {
            flags |= 1 << 0;
        }
        if hist_valid {
            flags |= 1 << 1;
        }
        if anim_on {
            flags |= 1 << 2;
        }
        let s_mult = splat_scale.max(0.2);
        let sun_n = sun_dir.normalize_or_zero();
        let sun_n = if sun_n.length_squared() > 1e-4 {
            sun_n
        } else {
            Vec3::new(0.4, 0.8, 0.4).normalize()
        };
        let base_u = RtGlossyUniform {
            dims: [
                view.half_w as f32,
                view.half_h as f32,
                full_w.max(1) as f32,
                full_h.max(1) as f32,
            ],
            params_a: [
                s_mult,
                1.0 / (s_mult * s_mult),
                max_rough.clamp(0.05, 0.75),
                max_trace_dist.clamp(8.0, 128.0),
            ],
            counts_flags: [view.frame_counter, bvh_node_count, flags, total_splats],
            sun_dir_int: [sun_n.x, sun_n.y, sun_n.z, sun_intensity.max(0.0)],
            sun_col_step: [sun_color[0], sun_color[1], sun_color[2], 1.0],
        };
        queue.write_buffer(&self.glossy_u_buf, 0, bytemuck::bytes_of(&base_u));
        let steps = if hist_valid { [1.0f32, 2.0] } else { [1.0f32, 3.0] };
        for (i, &step) in steps.iter().enumerate() {
            let mut au = base_u;
            au.sun_col_step[3] = step;
            queue.write_buffer(&self.atrous_u_bufs[i], 0, bytemuck::bytes_of(&au));
        }

        let prev_slot = view.ping;
        let cur_slot = 1 - view.ping;
        if active {
            view.ping = cur_slot;
            view.history_valid = allow_temporal_history;
            view.frame_counter = view.frame_counter.wrapping_add(1);
        } else {
            view.history_valid = false;
        }
        (cur_slot, prev_slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_glossy_uniform_is_80_bytes() {
        assert_eq!(std::mem::size_of::<RtGlossyUniform>(), 80);
    }
}
