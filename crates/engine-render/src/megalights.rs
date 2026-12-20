//! UE5 MegaLights-inspired Unified Stochastic Direct Lighting & Shadows for Punctual + Area Lights.
//!
//! Architecture (strictly WebGPU Core `Limits::default()` compliant: `<= 8` storage buffers,
//! `<= 16` sampled textures, `<= 4` storage textures per pass):
//! 1. `cs_megalights_sample` (`megalights_sample.wgsl`):
//!    Reads `16x9x24` Froxel LightGrid (`cluster_counts`/`cluster_indices`), computes perceptual
//!    `log2(1 + lum)` weights modulated by `GuideByHistory` visibility, uses a zero-variance
//!    deterministic fast-path when `active_lights <= K` and stratified RIS when `active_lights > K`,
//!    and writes `K` emitter-sampled 32-byte `LightSampleGpu` records per half-res pixel.
//! 2. `cs_megalights_trace` (`megalights_trace.wgsl`):
//!    Reuses the exact shared 8-Splat Sub-Cluster BVH (`ShadowBvhSystem`) to trace finite-distance
//!    analytical ray-Gaussian shadow transmittance for all Punctual (Point/Spot) + Area (Rect/Disk/Tube)
//!    samples in one unified pass (exact 7/8 storage buffers, 0 raster shadow atlas!).
//! 3. `cs_megalights_shade` (`megalights_shade.wgsl`):
//!    Evaluates UE5 PBR (Point/Spot + Gobo + MRP) + Analytic LTC (Rect/Disk/Tube + Barn Doors + Textures)
//!    + MBOIT volumetric shadows, outputs DEMODULATED diffuse irradiance & specular radiance, and updates
//!    the 4-bucket visibility guide texture for next frame's `GuideByHistory`.
//! 4. `cs_megalights_temporal` + `cs_megalights_atrous` (`megalights_denoise.wgsl`):
//!    Dual-channel (Diffuse + Specular) half-res spatiotemporal denoiser with Depth/Normal/InstanceID
//!    disocclusion, roughness-adaptive specular clamping, and 3-pass edge-avoiding À-Trous filtering.

use bytemuck::{Pod, Zeroable};
use crate::graph::{LayoutKey, PhysicalId};

/// WebGPU Core default `max_storage_buffer_binding_size` is 128 MiB; keep a safe 112 MiB cap.
pub const MAX_LIGHT_SAMPLES_BYTES: u64 = 112 * 1024 * 1024;

/// 32-byte per-sample GPU record passed between `sample -> trace -> shade`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LightSampleGpu {
    pub packed_meta: u32,
    pub ris_weight: f32,
    pub ray_dist: f32,
    pub hit_dist: f32,
    pub sample_pos: [f32; 3],
    pub sample_uv_packed: u32,
}

/// 48-byte ReSTIR DI reservoir per half-res pixel (`sample -> temporal -> spatial`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DiReservoirGpu {
    pub sample_pos_dist: [f32; 4],
    pub weights_pdf: [f32; 4],
    pub meta_uv: [u32; 4],
}

/// 80-byte uniform shared by all MegaLights compute passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct MegaLightsUniform {
    pub dims: [f32; 4],
    pub params_a: [f32; 4],
    pub counts_flags: [u32; 4],
    pub denoise_params: [f32; 4],
    /// `[jitter_delta_x_px, jitter_delta_y_px, jitter_active, 0.0]`
    pub jitter_params: [f32; 4],
}

/// Select MegaLights ray budget `K` per half-res pixel under Option A fallback policy,
/// automatically clamped so `light_samples_buf` stays strictly within WebGPU Core 128 MiB limit.
pub fn select_megalights_spp(
    is_crisp: bool,
    hist_valid: bool,
    is_offline_single_frame: bool,
    half_w: u32,
    half_h: u32,
) -> u32 {
    let desired: u32 = if is_crisp {
        if is_offline_single_frame { 4 } else { 2 }
    } else if hist_valid {
        2
    } else if is_offline_single_frame {
        8
    } else {
        4
    };
    let pixels = (half_w.max(1) as u64) * (half_h.max(1) as u64);
    let max_k = (MAX_LIGHT_SAMPLES_BYTES / (pixels * std::mem::size_of::<LightSampleGpu>() as u64))
        .clamp(1, 8) as u32;
    desired.min(max_k).max(1)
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

fn tex_2d_array_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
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

fn clear_rgba16f_black(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &str) {
    let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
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

/// Per-viewport half-resolution MegaLights sampling, ReSTIR DI reservoir & spatiotemporal denoiser target set.
pub struct MegaLightsViewTargets {
    pub light_samples_buf: wgpu::Buffer,
    pub light_samples_cap: u64,
    pub light_samples_pid: PhysicalId,
    pub light_samples_gen: u64,

    // P2: Ping-pong + temp 48B ReSTIR DI reservoir buffers (1 per half-res pixel)
    pub reservoirs_buf: [wgpu::Buffer; 2],
    pub reservoirs_tmp_buf: wgpu::Buffer,
    pub reservoirs_cap: u64,
    pub reservoirs_pid: PhysicalId,
    pub reservoirs_gen: u64,
    pub restir_enabled: bool,

    // Half-res textures (W/2 x H/2 Rgba16Float)
    pub half_w: u32,
    pub half_h: u32,
    pub target_gen: u64,
    pub diff_raw_tex: wgpu::Texture,
    pub diff_raw_view: wgpu::TextureView,
    pub spec_raw_tex: wgpu::Texture,
    pub spec_raw_view: wgpu::TextureView,
    pub diff_hist_tex: [wgpu::Texture; 2],
    pub diff_hist_view: [wgpu::TextureView; 2],
    pub spec_hist_tex: [wgpu::Texture; 2],
    pub spec_hist_view: [wgpu::TextureView; 2],
    pub diff_out_tex: wgpu::Texture,
    pub diff_out_view: wgpu::TextureView,
    pub spec_out_tex: wgpu::Texture,
    pub spec_out_view: wgpu::TextureView,
    pub geom_tex: [wgpu::Texture; 2],
    pub geom_view: [wgpu::TextureView; 2],
    pub guide_tex: [wgpu::Texture; 2],
    pub guide_view: [wgpu::TextureView; 2],

    pub diff_out_pid: PhysicalId,
    pub spec_out_pid: PhysicalId,

    // Temporal state
    pub history_valid: bool,
    pub ping: usize,
    pub frame_counter: u32,
    pub last_quad_offset: [u32; 2],
    pub last_light_sig: u64,
    pub had_output_cleared: bool,
}

impl MegaLightsViewTargets {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let init_cap = 64u64 * 64 * 4;
        let light_samples_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("megalights_samples"),
            size: init_cap * (std::mem::size_of::<LightSampleGpu>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_res_cap = 64u64 * 64;
        let make_res_buf = |label: &str, cap: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap * (std::mem::size_of::<DiReservoirGpu>() as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let reservoirs_buf = [
            make_res_buf("megalights_res_0", init_res_cap),
            make_res_buf("megalights_res_1", init_res_cap),
        ];
        let reservoirs_tmp_buf = make_res_buf("megalights_res_tmp", init_res_cap);

        let (diff_raw_tex, diff_raw_view) = create_half_rgba16f(device, "ml_diff_raw", 64, 64);
        let (spec_raw_tex, spec_raw_view) = create_half_rgba16f(device, "ml_spec_raw", 64, 64);
        let (dh0, dh0v) = create_half_rgba16f(device, "ml_diff_hist_0", 64, 64);
        let (dh1, dh1v) = create_half_rgba16f(device, "ml_diff_hist_1", 64, 64);
        let (sh0, sh0v) = create_half_rgba16f(device, "ml_spec_hist_0", 64, 64);
        let (sh1, sh1v) = create_half_rgba16f(device, "ml_spec_hist_1", 64, 64);
        let (diff_out_tex, diff_out_view) = create_half_rgba16f(device, "ml_diff_out", 64, 64);
        let (spec_out_tex, spec_out_view) = create_half_rgba16f(device, "ml_spec_out", 64, 64);
        let (g0, g0v) = create_half_rgba16f(device, "ml_geom_0", 64, 64);
        let (g1, g1v) = create_half_rgba16f(device, "ml_geom_1", 64, 64);
        let (gu0, gu0v) = create_half_rgba16f(device, "ml_guide_0", 64, 64);
        let (gu1, gu1v) = create_half_rgba16f(device, "ml_guide_1", 64, 64);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("megalights_init_clear"),
        });
        clear_rgba16f_black(&mut enc, &diff_out_view, "ml_diff_out_clear");
        clear_rgba16f_black(&mut enc, &spec_out_view, "ml_spec_out_clear");
        queue.submit(Some(enc.finish()));

        Self {
            light_samples_buf,
            light_samples_cap: init_cap,
            light_samples_pid: PhysicalId::next(),
            light_samples_gen: 1,
            reservoirs_buf,
            reservoirs_tmp_buf,
            reservoirs_cap: init_res_cap,
            reservoirs_pid: PhysicalId::next(),
            reservoirs_gen: 1,
            restir_enabled: true,
            half_w: 64,
            half_h: 64,
            target_gen: 1,
            diff_raw_tex,
            diff_raw_view,
            spec_raw_tex,
            spec_raw_view,
            diff_hist_tex: [dh0, dh1],
            diff_hist_view: [dh0v, dh1v],
            spec_hist_tex: [sh0, sh1],
            spec_hist_view: [sh0v, sh1v],
            diff_out_tex,
            diff_out_view,
            spec_out_tex,
            spec_out_view,
            geom_tex: [g0, g1],
            geom_view: [g0v, g1v],
            guide_tex: [gu0, gu1],
            guide_view: [gu0v, gu1v],
            diff_out_pid: PhysicalId::next(),
            spec_out_pid: PhysicalId::next(),
            history_valid: false,
            ping: 0,
            frame_counter: 0,
            last_quad_offset: [0, 0],
            last_light_sig: 0,
            had_output_cleared: true,
        }
    }

    pub fn invalidate_history(&mut self) {
        self.history_valid = false;
    }

    pub fn ensure_trace_res(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        full_w: u32,
        full_h: u32,
        force_full_res: bool,
    ) {
        let pixels = (full_w.max(1) as u64) * (full_h.max(1) as u64);
        let use_full =
            force_full_res || pixels <= crate::shadow_bvh::FULL_RES_SHADOW_PIXEL_THRESHOLD;
        let hw = if use_full {
            full_w.max(1)
        } else {
            full_w.div_ceil(2).max(1)
        };
        let hh = if use_full {
            full_h.max(1)
        } else {
            full_h.div_ceil(2).max(1)
        };
        if hw == self.half_w && hh == self.half_h {
            return;
        }
        let (diff_raw_tex, diff_raw_view) = create_half_rgba16f(device, "ml_diff_raw", hw, hh);
        let (spec_raw_tex, spec_raw_view) = create_half_rgba16f(device, "ml_spec_raw", hw, hh);
        let (dh0, dh0v) = create_half_rgba16f(device, "ml_diff_hist_0", hw, hh);
        let (dh1, dh1v) = create_half_rgba16f(device, "ml_diff_hist_1", hw, hh);
        let (sh0, sh0v) = create_half_rgba16f(device, "ml_spec_hist_0", hw, hh);
        let (sh1, sh1v) = create_half_rgba16f(device, "ml_spec_hist_1", hw, hh);
        let (diff_out_tex, diff_out_view) = create_half_rgba16f(device, "ml_diff_out", hw, hh);
        let (spec_out_tex, spec_out_view) = create_half_rgba16f(device, "ml_spec_out", hw, hh);
        let (g0, g0v) = create_half_rgba16f(device, "ml_geom_0", hw, hh);
        let (g1, g1v) = create_half_rgba16f(device, "ml_geom_1", hw, hh);
        let (gu0, gu0v) = create_half_rgba16f(device, "ml_guide_0", hw, hh);
        let (gu1, gu1v) = create_half_rgba16f(device, "ml_guide_1", hw, hh);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("megalights_resize_clear"),
        });
        clear_rgba16f_black(&mut enc, &diff_out_view, "ml_diff_out_clear");
        clear_rgba16f_black(&mut enc, &spec_out_view, "ml_spec_out_clear");
        queue.submit(Some(enc.finish()));

        self.diff_raw_tex = diff_raw_tex;
        self.diff_raw_view = diff_raw_view;
        self.spec_raw_tex = spec_raw_tex;
        self.spec_raw_view = spec_raw_view;
        self.diff_hist_tex = [dh0, dh1];
        self.diff_hist_view = [dh0v, dh1v];
        self.spec_hist_tex = [sh0, sh1];
        self.spec_hist_view = [sh0v, sh1v];
        self.diff_out_tex = diff_out_tex;
        self.diff_out_view = diff_out_view;
        self.spec_out_tex = spec_out_tex;
        self.spec_out_view = spec_out_view;
        self.geom_tex = [g0, g1];
        self.geom_view = [g0v, g1v];
        self.guide_tex = [gu0, gu1];
        self.guide_view = [gu0v, gu1v];
        self.half_w = hw;
        self.half_h = hh;
        self.diff_out_pid = PhysicalId::next();
        self.spec_out_pid = PhysicalId::next();
        self.target_gen = self.target_gen.wrapping_add(1).max(1);
        self.history_valid = false;
        self.had_output_cleared = true;
    }

    pub fn ensure_cleared_when_idle(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.had_output_cleared {
            return;
        }
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("megalights_idle_clear"),
        });
        clear_rgba16f_black(&mut enc, &self.diff_out_view, "ml_diff_out_clear");
        clear_rgba16f_black(&mut enc, &self.spec_out_view, "ml_spec_out_clear");
        queue.submit(Some(enc.finish()));
        self.had_output_cleared = true;
        self.history_valid = false;
    }

    fn ensure_samples_capacity(&mut self, device: &wgpu::Device, needed: u64) {
        let min_need = needed.max(1024);
        if min_need <= self.light_samples_cap {
            return;
        }
        let cap = min_need.next_power_of_two().min(
            MAX_LIGHT_SAMPLES_BYTES / (std::mem::size_of::<LightSampleGpu>() as u64),
        );
        let actual_cap = cap.max(min_need);
        self.light_samples_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("megalights_samples"),
            size: actual_cap * (std::mem::size_of::<LightSampleGpu>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.light_samples_cap = actual_cap;
        self.light_samples_pid = PhysicalId::next();
        self.light_samples_gen = self.light_samples_gen.wrapping_add(1).max(1);
    }

    fn ensure_reservoirs_capacity(&mut self, device: &wgpu::Device, needed_pixels: u64) {
        let min_need = needed_pixels.max(1024);
        if min_need <= self.reservoirs_cap {
            return;
        }
        let cap = min_need.next_power_of_two();
        let bytes = cap * (std::mem::size_of::<DiReservoirGpu>() as u64);
        let mk = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        self.reservoirs_buf = [mk("megalights_res_0"), mk("megalights_res_1")];
        self.reservoirs_tmp_buf = mk("megalights_res_tmp");
        self.reservoirs_cap = cap;
        self.reservoirs_pid = PhysicalId::next();
        self.reservoirs_gen = self.reservoirs_gen.wrapping_add(1).max(1);
        self.history_valid = false;
    }
}

/// Device-shared compute pipelines & uniform buffers for UE5 MegaLights unified Punctual + Area lighting.
pub struct MegaLightsSystem {
    pub sample_bgl: wgpu::BindGroupLayout,
    pub sample_layout_key: LayoutKey,
    pub sample_pipeline: wgpu::ComputePipeline,

    pub restir_bgl: wgpu::BindGroupLayout,
    pub restir_layout_key: LayoutKey,
    pub restir_temporal_pipeline: wgpu::ComputePipeline,
    pub restir_spatial_pipeline: wgpu::ComputePipeline,

    pub trace_bgl: wgpu::BindGroupLayout,
    pub trace_layout_key: LayoutKey,
    pub trace_pipeline: wgpu::ComputePipeline,

    pub shade_bgl0: wgpu::BindGroupLayout,
    pub shade_bgl1: wgpu::BindGroupLayout,
    pub shade_layout0_key: LayoutKey,
    pub shade_layout1_key: LayoutKey,
    pub shade_pipeline: wgpu::ComputePipeline,

    pub denoise_bgl: wgpu::BindGroupLayout,
    pub denoise_layout_key: LayoutKey,
    pub temporal_pipeline: wgpu::ComputePipeline,
    pub atrous_pipeline: wgpu::ComputePipeline,

    pub ml_u_buf: wgpu::Buffer,
    pub atrous_u_bufs: [wgpu::Buffer; 3],
    pub u_pid: PhysicalId,
}

impl MegaLightsSystem {
    pub fn new(
        device: &wgpu::Device,
        sample_wgsl: &str,
        restir_wgsl: &str,
        trace_wgsl: &str,
        shade_wgsl: &str,
        denoise_wgsl: &str,
    ) -> Self {
        let sample_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megalights_sample_wgsl"),
            source: wgpu::ShaderSource::Wgsl(sample_wgsl.into()),
        });
        let sample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("megalights_sample_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, false),
                tex_2d_entry(8, false),
                tex_2d_entry(9, false),
                tex_2d_entry(10, false),
                tex_2d_uint_entry(11),
                tex_2d_entry(12, false),
                tex_2d_entry(13, false),
                tex_2d_entry(14, false), // gbuf_velocity for GuideByHistory reprojection
                storage_entry(15, false), // P2: reservoirs_cur (ReSTIR DI seed)
            ],
        });
        let sample_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("megalights_sample_layout"),
            bind_group_layouts: &[&sample_bgl],
            push_constant_ranges: &[],
        });
        let sample_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_megalights_sample"),
            layout: Some(&sample_layout),
            module: &sample_shader,
            entry_point: Some("cs_megalights_sample"),
            compilation_options: Default::default(),
            cache: None,
        });

        let restir_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megalights_restir_reuse_wgsl"),
            source: wgpu::ShaderSource::Wgsl(restir_wgsl.into()),
        });
        let restir_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("megalights_restir_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, false),
                storage_entry(8, false),
                tex_2d_entry(9, false),
                tex_2d_entry(10, false),
                tex_2d_uint_entry(11),
                tex_2d_entry(12, false),
                tex_2d_entry(13, false),
                tex_2d_entry(14, false),
            ],
        });
        let restir_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("megalights_restir_layout"),
            bind_group_layouts: &[&restir_bgl],
            push_constant_ranges: &[],
        });
        let restir_temporal_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_megalights_restir_temporal"),
                layout: Some(&restir_layout),
                module: &restir_shader,
                entry_point: Some("cs_megalights_restir_temporal"),
                compilation_options: Default::default(),
                cache: None,
            });
        let restir_spatial_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_megalights_restir_spatial"),
                layout: Some(&restir_layout),
                module: &restir_shader,
                entry_point: Some("cs_megalights_restir_spatial"),
                compilation_options: Default::default(),
                cache: None,
            });

        let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megalights_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(trace_wgsl.into()),
        });
        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("megalights_trace_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
                tex_2d_entry(9, false),
                tex_2d_entry(10, false),
            ],
        });
        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("megalights_trace_layout"),
            bind_group_layouts: &[&trace_bgl],
            push_constant_ranges: &[],
        });
        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_megalights_trace"),
            layout: Some(&trace_layout),
            module: &trace_shader,
            entry_point: Some("cs_megalights_trace"),
            compilation_options: Default::default(),
            cache: None,
        });

        let shade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megalights_shade_wgsl"),
            source: wgpu::ShaderSource::Wgsl(shade_wgsl.into()),
        });
        let shade_bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("megalights_shade_bgl0"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                uniform_entry(3),
                uniform_entry(4),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, true),
                storage_entry(9, true),
            ],
        });
        let shade_bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("megalights_shade_bgl1"),
            entries: &[
                tex_2d_entry(0, false),
                tex_2d_entry(1, false),
                tex_2d_entry(2, false),
                tex_2d_uint_entry(3),
                tex_2d_uint_entry(4),
                tex_2d_array_entry(5),
                tex_2d_array_entry(6),
                tex_2d_entry(7, true),
                tex_2d_entry(8, true),
                tex_2d_entry(9, false),
                sampler_entry(10),
                storage_tex_rgba16f_entry(11),
                storage_tex_rgba16f_entry(12),
                storage_tex_rgba16f_entry(13),
                tex_2d_entry(14, false), // gbuf_velocity for GuideByHistory reprojection
            ],
        });
        let shade_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("megalights_shade_layout"),
            bind_group_layouts: &[&shade_bgl0, &shade_bgl1],
            push_constant_ranges: &[],
        });
        let shade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_megalights_shade"),
            layout: Some(&shade_layout),
            module: &shade_shader,
            entry_point: Some("cs_megalights_shade"),
            compilation_options: Default::default(),
            cache: None,
        });

        let denoise_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megalights_denoise_wgsl"),
            source: wgpu::ShaderSource::Wgsl(denoise_wgsl.into()),
        });
        let denoise_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("megalights_denoise_bgl"),
            entries: &[
                uniform_entry(0),
                tex_2d_entry(1, false),
                tex_2d_entry(2, false),
                tex_2d_entry(3, false),
                tex_2d_entry(4, false),
                tex_2d_entry(5, false),
                tex_2d_entry(6, false),
                tex_2d_entry(7, false),
                tex_2d_entry(8, false),
                tex_2d_uint_entry(9),
                storage_tex_rgba16f_entry(10),
                storage_tex_rgba16f_entry(11),
                storage_tex_rgba16f_entry(12),
            ],
        });
        let denoise_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("megalights_denoise_layout"),
            bind_group_layouts: &[&denoise_bgl],
            push_constant_ranges: &[],
        });
        let temporal_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_megalights_temporal"),
            layout: Some(&denoise_layout),
            module: &denoise_shader,
            entry_point: Some("cs_megalights_temporal"),
            compilation_options: Default::default(),
            cache: None,
        });
        let atrous_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_megalights_atrous"),
            layout: Some(&denoise_layout),
            module: &denoise_shader,
            entry_point: Some("cs_megalights_atrous"),
            compilation_options: Default::default(),
            cache: None,
        });

        let ml_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("megalights_u"),
            size: std::mem::size_of::<MegaLightsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let atrous_u_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("megalights_atrous_u_{i}")),
                size: std::mem::size_of::<MegaLightsUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        Self {
            sample_bgl,
            sample_layout_key: LayoutKey::next(),
            sample_pipeline,
            restir_bgl,
            restir_layout_key: LayoutKey::next(),
            restir_temporal_pipeline,
            restir_spatial_pipeline,
            trace_bgl,
            trace_layout_key: LayoutKey::next(),
            trace_pipeline,
            shade_bgl0,
            shade_bgl1,
            shade_layout0_key: LayoutKey::next(),
            shade_layout1_key: LayoutKey::next(),
            shade_pipeline,
            denoise_bgl,
            denoise_layout_key: LayoutKey::next(),
            temporal_pipeline,
            atrous_pipeline,
            ml_u_buf,
            atrous_u_bufs,
            u_pid: PhysicalId::next(),
        }
    }

    /// Prepare MegaLights uniforms and advance the given viewport's temporal state.
    /// Returns `(cur_slot, prev_slot, is_crisp)`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &self,
        view: &mut MegaLightsViewTargets,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        full_w: u32,
        full_h: u32,
        splat_scale: f32,
        bvh_node_count: u32,
        shadows_enabled: bool,
        show_local: bool,
        is_crisp: bool,
        footprint_override: u32,
        allow_temporal_history: bool,
        is_offline_single_frame: bool,
        light_sig: u64,
        animate_enabled: bool,
        restir_di_enabled: bool,
        jitter_delta_px: [f32; 2],
        jitter_active: bool,
    ) -> (usize, usize, bool) {
        view.ensure_trace_res(device, queue, full_w, full_h, is_crisp);

        if !allow_temporal_history {
            view.history_valid = false;
        }
        let hist_valid = view.history_valid && allow_temporal_history;
        let spp = select_megalights_spp(
            is_crisp,
            hist_valid,
            is_offline_single_frame,
            view.half_w,
            view.half_h,
        );
        let half_pixels = (view.half_w as u64) * (view.half_h as u64);
        let needed_samples = half_pixels * (spp as u64);
        view.ensure_samples_capacity(device, needed_samples);
        view.ensure_reservoirs_capacity(device, half_pixels);
        view.restir_enabled = restir_di_enabled;

        // Fixed quadrant (0, 0) eliminates 4-frame cross-quadrant temporal disocclusion & period-4 flicker
        let quad_phase = 0u32;
        view.last_quad_offset = [0, 0];

        let mut flags = 0u32;
        if shadows_enabled {
            flags |= 1 << 0;
        }
        if hist_valid {
            flags |= 1 << 1;
        }
        if is_crisp {
            flags |= 1 << 2;
        }
        if show_local {
            flags |= 1 << 3;
        }
        flags |= (quad_phase & 3) << 4;
        flags |= (footprint_override & 7) << 8;
        if animate_enabled {
            flags |= 1 << 11;
        }
        if restir_di_enabled {
            flags |= 1 << 12;
        }

        let s_mult = splat_scale.max(0.2);
        let base_u = MegaLightsUniform {
            dims: [
                view.half_w as f32,
                view.half_h as f32,
                full_w.max(1) as f32,
                full_h.max(1) as f32,
            ],
            params_a: [s_mult, 1.0 / (s_mult * s_mult), 0.004, 0.15],
            counts_flags: [spp, view.frame_counter, bvh_node_count, flags],
            denoise_params: [1.0, 0.05, 0.04, 32.0],
            jitter_params: [
                jitter_delta_px[0],
                jitter_delta_px[1],
                if jitter_active { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        queue.write_buffer(&self.ml_u_buf, 0, bytemuck::bytes_of(&base_u));

        let steps = [1.0f32, 2.0, 4.0];
        for (i, &step) in steps.iter().enumerate() {
            let mut au = base_u;
            au.denoise_params[0] = step;
            queue.write_buffer(&self.atrous_u_bufs[i], 0, bytemuck::bytes_of(&au));
        }

        let prev_slot = view.ping;
        let cur_slot = 1 - view.ping;
        view.ping = cur_slot;
        view.history_valid = allow_temporal_history;
        view.frame_counter = view.frame_counter.wrapping_add(1);
        view.last_light_sig = light_sig;
        view.had_output_cleared = false;
        (cur_slot, prev_slot, is_crisp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_struct_sizes_match_wgsl_layout() {
        assert_eq!(std::mem::size_of::<LightSampleGpu>(), 32);
        assert_eq!(std::mem::size_of::<DiReservoirGpu>(), 48);
        assert_eq!(std::mem::size_of::<MegaLightsUniform>(), 80);
    }

    #[test]
    fn spp_policy_matches_option_a_and_respects_webgpu_buffer_cap() {
        // 720p half-res = 640x360
        assert_eq!(select_megalights_spp(false, true, false, 640, 360), 2);
        assert_eq!(select_megalights_spp(false, false, false, 640, 360), 4);
        assert_eq!(select_megalights_spp(false, false, true, 640, 360), 8);
        // 4K half-res = 1920x1080 -> 1920*1080*32 = 66.3 MB per sample -> safely clamped to 1 spp (<= 112 MB)
        let spp_4k = select_megalights_spp(false, false, true, 1920, 1080);
        assert!(
            (1920u64 * 1080 * (spp_4k as u64) * 32) <= MAX_LIGHT_SAMPLES_BYTES,
            "4K sample buffer must stay under 112 MiB WebGPU cap (got spp={spp_4k})"
        );
    }
}
