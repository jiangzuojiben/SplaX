//! 3-Cascade WebGPU Compute Ocean FFT Solver (`GpuOceanFft`).
//!
//! Computes JONSWAP/TMA 2D ocean wave spectra + Stockham Radix-2 2D Inverse FFT
//! on GPU across 1..=3 cascades (`64x64` Low / `128x128` Medium & High), producing:
//! - `disp_fold_view`:   `texture_2d_array<f32>` (`Rgba16Float`, mipmapped: `[dx, dy, dz, folding]`)
//! - `normal_foam_view`: `texture_2d_array<f32>` (`Rgba16Float`, mipmapped: `[nx, nz, foam, rough_boost]`)
//! - Zero-stall double-buffered `32x32` Cascade-0 async readback for exact CPU ocean buoyancy!

use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use wgpu::util::DeviceExt;

static NEXT_FFT_GEN: AtomicU64 = AtomicU64::new(1);

fn next_gen() -> u64 {
    NEXT_FFT_GEN.fetch_add(1, Ordering::Relaxed)
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FftUniform {
    dims_stage: [u32; 4],
    lengths_time: [f32; 4],
    wind_params: [f32; 4],
    wave_params: [f32; 4],
    pass_flags: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FftMipUniform {
    src_dims: [u32; 2],
    dst_dims: [u32; 2],
    cascades: u32,
    is_normal: u32,
    _pad: [u32; 2],
}

/// CPU parameters controlling `GpuOceanFft`.
#[derive(Clone, Debug, PartialEq)]
pub struct OceanFftParams {
    /// Grid resolution per cascade (`64` or `128`).
    pub resolution: u32,
    /// Active cascade count (`1..=3`).
    pub cascades: u32,
    /// Patch lengths in meters `[L0, L1, L2]`.
    pub cascade_lengths: [f32; 3],
    pub wind_speed: f32,
    pub wind_angle_rad: f32,
    pub fetch: f32,
    pub swell: f32,
    pub choppiness: f32,
    pub wave_scale: f32,
    pub foam_bias: f32,
}

impl Default for OceanFftParams {
    fn default() -> Self {
        Self {
            resolution: 128,
            cascades: 3,
            cascade_lengths: [250.0, 45.0, 7.0],
            wind_speed: 9.5,
            wind_angle_rad: 28.0f32.to_radians(),
            fetch: 100_000.0,
            swell: 0.45,
            choppiness: 1.25,
            wave_scale: 1.0,
            foam_bias: 0.35,
        }
    }
}

struct ReadbackSlot {
    buf: wgpu::Buffer,
    state: Arc<Mutex<u8>>, // 0 = idle, 1 = pending map, 2 = mapped ready
}

/// Multi-cascade WebGPU Compute Ocean FFT solver with mipmaps & async buoyancy readback.
pub struct GpuOceanFft {
    fft_bgl: wgpu::BindGroupLayout,
    init_pipeline: wgpu::ComputePipeline,
    evolve_pipeline: wgpu::ComputePipeline,
    ifft_pipeline: wgpu::ComputePipeline,

    _pack_bgl: wgpu::BindGroupLayout,
    pack_pipeline: wgpu::ComputePipeline,

    mip_bgl: wgpu::BindGroupLayout,
    mip_pipeline: wgpu::ComputePipeline,

    uniform_buf: wgpu::Buffer,
    stage_uniform_bufs: Vec<wgpu::Buffer>,
    mip_uniform_buf: wgpu::Buffer,

    h0_buf: wgpu::Buffer,
    ping_a: wgpu::Buffer,
    ping_b: wgpu::Buffer,
    pong_a: wgpu::Buffer,
    pong_b: wgpu::Buffer,
    readback_gpu_buf: wgpu::Buffer,
    readback_slots: [ReadbackSlot; 2],
    readback_cursor: usize,
    latest_readback32: Option<Vec<[f32; 4]>>,

    _disp_fold_tex: wgpu::Texture,
    disp_fold_view: wgpu::TextureView,
    disp_fold_mip_views: Vec<wgpu::TextureView>,

    _normal_foam_tex: wgpu::Texture,
    normal_foam_view: wgpu::TextureView,
    normal_foam_mip_views: Vec<wgpu::TextureView>,

    fft_bg: wgpu::BindGroup,
    pack_bg_ping: wgpu::BindGroup,
    pack_bg_pong: wgpu::BindGroup,

    resolution: u32,
    cascades: u32,
    mip_count: u32,
    spectrum_dirty: bool,
    last_spectrum_sig: u64,
    generation: u64,
    dispatch_count: u64,
}

impl GpuOceanFft {
    pub fn new(device: &wgpu::Device, resolution: u32, cascades: u32) -> Self {
        let res: u32 = if resolution <= 64 { 64 } else { 128 };
        let cas = cascades.clamp(1, 3);
        let mip_count = (32 - res.leading_zeros()).clamp(1, 8);

        let fft_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_fft_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/ocean_fft.wgsl").into()),
        });
        let pack_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_fft_pack_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/ocean_fft_pack.wgsl").into()),
        });
        let mip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_fft_mip_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/ocean_fft_mip.wgsl").into()),
        });

        let sb_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let sb_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let fft_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_fft_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                sb_rw(1),
                sb_rw(2),
                sb_rw(3),
                sb_rw(4),
                sb_rw(5),
            ],
        });
        let fft_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_fft_pl"),
            bind_group_layouts: &[&fft_bgl],
            push_constant_ranges: &[],
        });
        let init_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ocean_fft_init_pl"),
            layout: Some(&fft_pl),
            module: &fft_shader,
            entry_point: Some("cs_init_spectrum"),
            compilation_options: Default::default(),
            cache: None,
        });
        let evolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ocean_fft_evolve_pl"),
            layout: Some(&fft_pl),
            module: &fft_shader,
            entry_point: Some("cs_time_evolve"),
            compilation_options: Default::default(),
            cache: None,
        });
        let ifft_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ocean_fft_ifft_pl"),
            layout: Some(&fft_pl),
            module: &fft_shader,
            entry_point: Some("cs_ifft_stockham"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_fft_pack_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                sb_ro(1),
                sb_ro(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                sb_rw(5),
            ],
        });
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_fft_pack_pl"),
            bind_group_layouts: &[&pack_bgl],
            push_constant_ranges: &[],
        });
        let pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ocean_fft_pack_pipeline"),
            layout: Some(&pack_pl),
            module: &pack_shader,
            entry_point: Some("cs_pack_spatial"),
            compilation_options: Default::default(),
            cache: None,
        });

        let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_fft_mip_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let mip_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_fft_mip_pl"),
            bind_group_layouts: &[&mip_bgl],
            push_constant_ranges: &[],
        });
        let mip_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ocean_fft_mip_pipeline"),
            layout: Some(&mip_pl),
            module: &mip_shader,
            entry_point: Some("cs_fft_mip"),
            compilation_options: Default::default(),
            cache: None,
        });

        let zero_u = FftUniform {
            dims_stage: [res, cas, res.trailing_zeros(), 0],
            lengths_time: [250.0, 45.0, 7.0, 0.0],
            wind_params: [9.5, 0.5, 100_000.0, 0.45],
            wave_params: [1.25, 1.0, 0.35, 1.0 / 60.0],
            pass_flags: [0; 4],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_fft_uniform"),
            contents: bytemuck::bytes_of(&zero_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let total_stages = (res.trailing_zeros() * 2) as usize;
        let stage_uniform_bufs: Vec<wgpu::Buffer> = (0..total_stages)
            .map(|i| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("ocean_fft_stage_u_{i}")),
                    contents: bytemuck::bytes_of(&zero_u),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                })
            })
            .collect();
        let mip_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_fft_mip_u"),
            contents: bytemuck::bytes_of(&FftMipUniform {
                src_dims: [res, res],
                dst_dims: [res / 2, res / 2],
                cascades: cas,
                is_normal: 0,
                _pad: [0; 2],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let buf_bytes = (res as u64) * (res as u64) * (cas as u64) * 16;
        let mk_sb = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: buf_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let h0_buf = mk_sb("ocean_fft_h0");
        let ping_a = mk_sb("ocean_fft_ping_a");
        let ping_b = mk_sb("ocean_fft_ping_b");
        let pong_a = mk_sb("ocean_fft_pong_a");
        let pong_b = mk_sb("ocean_fft_pong_b");

        let rb_bytes = (32 * 32 * 16) as u64;
        let readback_gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_fft_readback32_gpu"),
            size: rb_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mk_rb_slot = |idx: usize| ReadbackSlot {
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("ocean_fft_readback32_staging_{idx}")),
                size: rb_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(Mutex::new(0)),
        };
        let readback_slots = [mk_rb_slot(0), mk_rb_slot(1)];

        // Always allocate at least 3 array layers so D2Array shader bindings work identically for 1/2/3 cascades!
        let array_layers = 3u32;
        let (disp_fold_tex, disp_fold_view, disp_fold_mip_views) =
            Self::alloc_array_tex(device, res, array_layers, mip_count, "ocean_fft_disp_fold");
        let (normal_foam_tex, normal_foam_view, normal_foam_mip_views) =
            Self::alloc_array_tex(device, res, array_layers, mip_count, "ocean_fft_normal_foam");

        let fft_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean_fft_bg"),
            layout: &fft_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: h0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ping_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ping_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pong_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pong_b.as_entire_binding(),
                },
            ],
        });

        let mk_pack_bg = |a: &wgpu::Buffer, b: &wgpu::Buffer, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pack_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&disp_fold_mip_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&normal_foam_mip_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: readback_gpu_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let pack_bg_ping = mk_pack_bg(&ping_a, &ping_b, "ocean_fft_pack_ping");
        let pack_bg_pong = mk_pack_bg(&pong_a, &pong_b, "ocean_fft_pack_pong");

        Self {
            fft_bgl,
            init_pipeline,
            evolve_pipeline,
            ifft_pipeline,
            _pack_bgl: pack_bgl,
            pack_pipeline,
            mip_bgl,
            mip_pipeline,
            uniform_buf,
            stage_uniform_bufs,
            mip_uniform_buf,
            h0_buf,
            ping_a,
            ping_b,
            pong_a,
            pong_b,
            readback_gpu_buf,
            readback_slots,
            readback_cursor: 0,
            latest_readback32: None,
            _disp_fold_tex: disp_fold_tex,
            disp_fold_view,
            disp_fold_mip_views,
            _normal_foam_tex: normal_foam_tex,
            normal_foam_view,
            normal_foam_mip_views,
            fft_bg,
            pack_bg_ping,
            pack_bg_pong,
            resolution: res,
            cascades: cas,
            mip_count,
            spectrum_dirty: true,
            last_spectrum_sig: 0,
            generation: next_gen(),
            dispatch_count: 0,
        }
    }

    fn alloc_array_tex(
        device: &wgpu::Device,
        res: u32,
        layers: u32,
        mip_count: u32,
        label: &str,
    ) -> (wgpu::Texture, wgpu::TextureView, Vec<wgpu::TextureView>) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: layers,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let full_view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let mut mip_views = Vec::with_capacity(mip_count as usize);
        for m in 0..mip_count {
            mip_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            }));
        }
        (tex, full_view, mip_views)
    }

    #[inline]
    pub fn disp_fold_view(&self) -> &wgpu::TextureView {
        &self.disp_fold_view
    }

    #[inline]
    pub fn normal_foam_view(&self) -> &wgpu::TextureView {
        &self.normal_foam_view
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    #[inline]
    pub fn cascades(&self) -> u32 {
        self.cascades
    }

    #[inline]
    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    #[inline]
    pub fn latest_readback32(&self) -> Option<&[[f32; 4]]> {
        self.latest_readback32.as_deref()
    }

    /// Reconfigure resolution / cascade count when `WaterQualityTier` changes.
    pub fn ensure_config(&mut self, device: &wgpu::Device, resolution: u32, cascades: u32) {
        let res: u32 = if resolution <= 64 { 64 } else { 128 };
        let cas = cascades.clamp(1, 3);
        if self.resolution != res || self.cascades != cas {
            *self = Self::new(device, res, cas);
        }
    }

    /// Step the ocean FFT for `time_sec`, updating `disp_fold_tex` + `normal_foam_tex` mip chains
    /// and polling the non-blocking 32x32 Cascade-0 CPU buoyancy readback ring buffer.
    pub fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &OceanFftParams,
        time_sec: f32,
        dt: f32,
    ) {
        self.ensure_config(device, params.resolution, params.cascades);
        self.poll_readback();

        let n = self.resolution;
        let log2_n = n.trailing_zeros();
        let cas = self.cascades;

        // Check if JONSWAP spectrum H0 needs re-initialization (wind speed/dir/fetch/swell/lengths changed)
        let mut sig: u64 = 0x517C_C1B7_2722_0A95;
        let mut mix = |v: u32| {
            sig = sig.wrapping_mul(6364136223846793005).wrapping_add(v as u64);
        };
        mix(n);
        mix(cas);
        mix(params.wind_speed.to_bits());
        mix(params.wind_angle_rad.to_bits());
        mix(params.fetch.to_bits());
        mix(params.swell.to_bits());
        mix(params.wave_scale.to_bits());
        mix(params.cascade_lengths[0].to_bits());
        mix(params.cascade_lengths[1].to_bits());
        mix(params.cascade_lengths[2].to_bits());
        if sig != self.last_spectrum_sig {
            self.spectrum_dirty = true;
            self.last_spectrum_sig = sig;
        }

        let base_u = FftUniform {
            dims_stage: [n, cas, log2_n, 0],
            lengths_time: [
                params.cascade_lengths[0],
                params.cascade_lengths[1],
                params.cascade_lengths[2],
                time_sec,
            ],
            wind_params: [
                params.wind_speed,
                params.wind_angle_rad,
                params.fetch,
                params.swell,
            ],
            wave_params: [params.choppiness, params.wave_scale, params.foam_bias, dt],
            pass_flags: [0, 1, 0, 0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&base_u));

        let wg = n.div_ceil(8);

        // 1. Optional H0 spectrum initialization
        if self.spectrum_dirty {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ocean_fft_init_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.init_pipeline);
            cpass.set_bind_group(0, &self.fft_bg, &[]);
            cpass.dispatch_workgroups(wg, wg, cas);
            self.spectrum_dirty = false;
        }

        // 2. Time evolution -> ping_a, ping_b
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ocean_fft_evolve_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.evolve_pipeline);
            cpass.set_bind_group(0, &self.fft_bg, &[]);
            cpass.dispatch_workgroups(wg, wg, cas);
        }

        // 3. Stockham Radix-2 2D Inverse FFT: `log2_n` horizontal + `log2_n` vertical passes
        let mut ping_is_src = true;
        let mut stage_buf_idx = 0usize;
        for is_vert in [0u32, 1u32] {
            for stage in 0..log2_n {
                let mut su = base_u;
                su.dims_stage[3] = stage;
                su.pass_flags = [is_vert, u32::from(ping_is_src), 0, 0];
                let sbuf = &self.stage_uniform_bufs[stage_buf_idx];
                queue.write_buffer(sbuf, 0, bytemuck::bytes_of(&su));

                let sbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ocean_fft_stage_bg"),
                    layout: &self.fft_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: sbuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.h0_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.ping_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.ping_b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.pong_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.pong_b.as_entire_binding(),
                        },
                    ],
                });

                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ocean_fft_stockham_stage"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.ifft_pipeline);
                cpass.set_bind_group(0, &sbg, &[]);
                cpass.dispatch_workgroups(wg, wg, cas);

                ping_is_src = !ping_is_src;
                stage_buf_idx += 1;
            }
        }

        // 4. Spatial packing (Displacement + Jacobian Folding + Normal + Foam + 32x32 Readback)
        {
            let pbg = if ping_is_src {
                &self.pack_bg_ping
            } else {
                &self.pack_bg_pong
            };
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ocean_fft_pack_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pack_pipeline);
            cpass.set_bind_group(0, pbg, &[]);
            cpass.dispatch_workgroups(wg, wg, cas);
        }

        // 5. Queue non-blocking 32x32 Cascade-0 copy into idle staging ring slot
        let slot_idx = self.readback_cursor & 1;
        let is_idle = *self.readback_slots[slot_idx].state.lock().unwrap() == 0;
        if is_idle {
            encoder.copy_buffer_to_buffer(
                &self.readback_gpu_buf,
                0,
                &self.readback_slots[slot_idx].buf,
                0,
                (32 * 32 * 16) as u64,
            );
        }

        self.dispatch_count = self.dispatch_count.saturating_add(1);
    }

    /// Generate hardware-filterable mip chains for both `disp_fold_tex` and `normal_foam_tex`
    /// AND kick off async `map_async` on the staging slot copied during `dispatch`.
    /// Call immediately after submitting the encoder containing `dispatch(...)`.
    pub fn post_submit_mips_and_readback(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        // Generate mipmaps for disp_fold and normal_foam (compact separate submission so each level sees written uniform)
        if self.mip_count > 1 {
            for is_normal in [0u32, 1u32] {
                let views = if is_normal == 0 {
                    &self.disp_fold_mip_views
                } else {
                    &self.normal_foam_mip_views
                };
                let mut sw = self.resolution;
                for level in 1..self.mip_count as usize {
                    let dw = (sw / 2).max(1);
                    let mu = FftMipUniform {
                        src_dims: [sw, sw],
                        dst_dims: [dw, dw],
                        cascades: self.cascades,
                        is_normal,
                        _pad: [0; 2],
                    };
                    queue.write_buffer(&self.mip_uniform_buf, 0, bytemuck::bytes_of(&mu));
                    let mbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ocean_fft_mip_bg"),
                        layout: &self.mip_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.mip_uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&views[level - 1]),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&views[level]),
                            },
                        ],
                    });
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ocean_fft_mip_enc"),
                    });
                    {
                        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ocean_fft_mip_pass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.mip_pipeline);
                        cpass.set_bind_group(0, &mbg, &[]);
                        cpass.dispatch_workgroups(dw.div_ceil(8), dw.div_ceil(8), self.cascades);
                    }
                    queue.submit(Some(enc.finish()));
                    sw = dw;
                }
            }
        }

        // Kick non-blocking map_async on the slot copied in `dispatch`
        let slot_idx = self.readback_cursor & 1;
        let slot = &self.readback_slots[slot_idx];
        let mut st = slot.state.lock().unwrap();
        if *st == 0 {
            *st = 1;
            let state_cl = Arc::clone(&slot.state);
            slot.buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let mut g = state_cl.lock().unwrap();
                *g = if res.is_ok() { 2 } else { 0 };
            });
            self.readback_cursor = self.readback_cursor.wrapping_add(1);
        }
    }

    fn poll_readback(&mut self) {
        for slot in &self.readback_slots {
            let mut st = slot.state.lock().unwrap();
            if *st == 2 {
                let view = slot.buf.slice(..).get_mapped_range();
                let floats: &[[f32; 4]] = bytemuck::cast_slice(&view);
                self.latest_readback32 = Some(floats.to_vec());
                drop(view);
                slot.buf.unmap();
                *st = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;

    #[test]
    fn gpu_ocean_fft_3_cascade_produces_finite_waves_and_async_buoyancy_readback() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let mut fft = GpuOceanFft::new(&gpu.device, 64, 3);
        let params = OceanFftParams {
            resolution: 64,
            cascades: 3,
            wind_speed: 14.0,
            ..Default::default()
        };

        for step in 0..3 {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("test_fft_enc"),
                });
            fft.dispatch(&gpu.device, &gpu.queue, &mut enc, &params, step as f32 * 0.5, 1.0 / 60.0);
            gpu.queue.submit(Some(enc.finish()));
            fft.post_submit_mips_and_readback(&gpu.device, &gpu.queue);
            gpu.device.poll(wgpu::Maintain::Wait);
        }

        // Poll one more time to harvest completed async readback
        fft.poll_readback();
        let rb = fft
            .latest_readback32()
            .expect("32x32 Cascade-0 buoyancy readback must populate");
        assert_eq!(rb.len(), 32 * 32);

        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for px in rb {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite() && px[3].is_finite());
            min_y = min_y.min(px[1]);
            max_y = max_y.max(px[1]);
        }
        assert!(
            max_y - min_y > 0.02,
            "JONSWAP FFT spectrum should produce non-flat wave elevations (min={min_y}, max={max_y})"
        );
        assert_eq!(fft.dispatch_count(), 3);
    }
}
