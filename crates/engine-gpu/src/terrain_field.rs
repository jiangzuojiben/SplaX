//! Shared GPU World Terrain Field (`GpuTerrainField`).
//!
//! Stores compact `Rgba16Float` world-space terrain textures (with hardware-filterable mipmaps):
//! - `height_normal_tex`: `[world_height, nx, ny, nz]` (with full mip chain for alias-free Clipmap & Water sampling)
//! - `biome_flow_tex`:    `[biome_id_f32, moisture_01, flow_x, flow_z]`
//!
//! Shared across four subsystems with zero duplication:
//! 1. `GpuTerrainClipmap` (concentric ring dynamic terrain splat generation)
//! 2. Water System (shallow-water shoaling, shoreline SDF/depth, Wave Particles boundary reflection, river FlowMap)
//! 3. MLS-MPM terrain collision & flow drag
//! 4. Chemistry & Wind ground coupling

use bytemuck::{Pod, Zeroable};
use std::sync::atomic::{AtomicU64, Ordering};
use wgpu::util::DeviceExt;

static NEXT_TERRAIN_FIELD_GEN: AtomicU64 = AtomicU64::new(1);

fn next_gen() -> u64 {
    NEXT_TERRAIN_FIELD_GEN.fetch_add(1, Ordering::Relaxed)
}

/// Convert `f32` to IEEE-754 binary16 (`u16`) without external crate dependencies.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // NaN or Inf -> clamp safely to 0 for NaN or max finite half for Inf
        if frac != 0 {
            return 0;
        }
        return sign | 0x7BFF;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7BFF; // clamp to max finite f16 (~65504.0)
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - half_exp);
        return sign | (mant as u16);
    }
    let rounded = (frac + 0x0000_1000) >> 13;
    if rounded == 0x0400 {
        let e = half_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded as u16)
}

/// Pack `[f32; 4]` RGBA pixels into `Rgba16Float` raw bytes (`8 bytes / pixel`).
pub fn pack_rgba16f_bytes(pixels: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 8);
    for px in pixels {
        for &c in px {
            let h = f32_to_f16_bits(if c.is_finite() { c } else { 0.0 });
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
    out
}

/// GPU uniform describing the active shared terrain field domain.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainFieldUniform {
    /// `xy = world_min_xz`, `zw = world_size_xz`
    pub world_min_size: [f32; 4],
    /// `x = min_y`, `y = max_y`, `z = water_level (or -1e5 if none)`, `w = has_water (1.0/0.0)`
    pub height_water: [f32; 4],
    /// `x = grid_x`, `y = grid_z`, `z = mip_count`, `w = valid (1/0)`
    pub dims_flags: [u32; 4],
}

impl Default for TerrainFieldUniform {
    fn default() -> Self {
        Self {
            world_min_size: [-1.0, -1.0, 2.0, 2.0],
            height_water: [-1.0, 1.0, -100_000.0, 0.0],
            dims_flags: [1, 1, 1, 0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct MipUniform {
    src_dims: [u32; 2],
    dst_dims: [u32; 2],
    mode: u32,
    _pad: [u32; 3],
}

/// CPU upload descriptor (decoupled from `engine-terrain` so `engine-gpu` stays minimal).
#[derive(Clone, Debug)]
pub struct TerrainFieldUpload<'a> {
    pub grid_x: u32,
    pub grid_z: u32,
    pub world_min_x: f32,
    pub world_min_z: f32,
    pub world_size_x: f32,
    pub world_size_z: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub water_level: Option<f32>,
    pub height_normal_rgba: &'a [[f32; 4]],
    pub biome_flow_rgba: &'a [[f32; 4]],
}

/// Shared GPU terrain field holding `height_normal_tex` (mipmapped) + `biome_flow_tex`.
pub struct GpuTerrainField {
    height_normal_tex: wgpu::Texture,
    height_normal_view: wgpu::TextureView,
    height_normal_mip_views: Vec<wgpu::TextureView>,
    biome_flow_tex: wgpu::Texture,
    biome_flow_view: wgpu::TextureView,
    biome_flow_mip_views: Vec<wgpu::TextureView>,
    uniform_buf: wgpu::Buffer,
    mip_bgl: wgpu::BindGroupLayout,
    mip_pipeline: wgpu::ComputePipeline,
    mip_uniform_buf: wgpu::Buffer,
    dims: [u32; 2],
    mip_count: u32,
    valid: bool,
    generation: u64,
    uniform_cpu: TerrainFieldUniform,
}

impl GpuTerrainField {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_field_mip_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/terrain_field_mip.wgsl").into()),
        });
        let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_field_mip_bgl"),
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
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let mip_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain_field_mip_pl"),
            bind_group_layouts: &[&mip_bgl],
            push_constant_ranges: &[],
        });
        let mip_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain_field_mip_pipeline"),
            layout: Some(&mip_pl),
            module: &shader,
            entry_point: Some("cs_downsample_mip"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform_cpu = TerrainFieldUniform::default();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_field_uniform"),
            contents: bytemuck::bytes_of(&uniform_cpu),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let mip_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_field_mip_uniform"),
            contents: bytemuck::bytes_of(&MipUniform {
                src_dims: [1, 1],
                dst_dims: [1, 1],
                mode: 0,
                _pad: [0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (height_normal_tex, height_normal_view, height_normal_mip_views) =
            Self::alloc_tex(device, 1, 1, 1, "terrain_field_height_normal");
        let (biome_flow_tex, biome_flow_view, biome_flow_mip_views) =
            Self::alloc_tex(device, 1, 1, 1, "terrain_field_biome_flow");

        Self {
            height_normal_tex,
            height_normal_view,
            height_normal_mip_views,
            biome_flow_tex,
            biome_flow_view,
            biome_flow_mip_views,
            uniform_buf,
            mip_bgl,
            mip_pipeline,
            mip_uniform_buf,
            dims: [1, 1],
            mip_count: 1,
            valid: false,
            generation: next_gen(),
            uniform_cpu,
        }
    }

    fn alloc_tex(
        device: &wgpu::Device,
        w: u32,
        h: u32,
        mip_count: u32,
        label: &str,
    ) -> (wgpu::Texture, wgpu::TextureView, Vec<wgpu::TextureView>) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count.max(1),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let full_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut mip_views = Vec::with_capacity(mip_count as usize);
        for m in 0..mip_count.max(1) {
            mip_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            }));
        }
        (tex, full_view, mip_views)
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn dims(&self) -> [u32; 2] {
        self.dims
    }

    #[inline]
    pub fn mip_count(&self) -> u32 {
        self.mip_count
    }

    #[inline]
    pub fn uniform_data(&self) -> TerrainFieldUniform {
        self.uniform_cpu
    }

    #[inline]
    pub fn uniform_buf(&self) -> &wgpu::Buffer {
        &self.uniform_buf
    }

    #[inline]
    pub fn height_normal_view(&self) -> &wgpu::TextureView {
        &self.height_normal_view
    }

    #[inline]
    pub fn biome_flow_view(&self) -> &wgpu::TextureView {
        &self.biome_flow_view
    }

    /// Clear field to invalid state (keeps 1x1 fallback textures safely bindable).
    pub fn clear(&mut self, queue: &wgpu::Queue) {
        self.valid = false;
        self.uniform_cpu.dims_flags[3] = 0;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.uniform_cpu));
    }

    /// Upload full world-space terrain field and regenerate mip chains on GPU.
    pub fn upload_full(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &TerrainFieldUpload<'_>,
    ) {
        let w = upload.grid_x.clamp(2, 2048);
        let h = upload.grid_z.clamp(2, 2048);
        let expected = (w as usize) * (h as usize);
        if upload.height_normal_rgba.len() < expected || upload.biome_flow_rgba.len() < expected {
            return;
        }
        let max_dim = w.max(h);
        let mips = (32 - max_dim.leading_zeros()).clamp(1, 8);
        if self.dims != [w, h] || self.mip_count != mips {
            let (hn_t, hn_v, hn_mv) =
                Self::alloc_tex(device, w, h, mips, "terrain_field_height_normal");
            let (bf_t, bf_v, bf_mv) =
                Self::alloc_tex(device, w, h, mips, "terrain_field_biome_flow");
            self.height_normal_tex = hn_t;
            self.height_normal_view = hn_v;
            self.height_normal_mip_views = hn_mv;
            self.biome_flow_tex = bf_t;
            self.biome_flow_view = bf_v;
            self.biome_flow_mip_views = bf_mv;
            self.dims = [w, h];
            self.mip_count = mips;
            self.generation = next_gen();
        }

        let hn_bytes = pack_rgba16f_bytes(&upload.height_normal_rgba[..expected]);
        let bf_bytes = pack_rgba16f_bytes(&upload.biome_flow_rgba[..expected]);

        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 8),
            rows_per_image: Some(h),
        };
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.height_normal_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &hn_bytes,
            layout,
            extent,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.biome_flow_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bf_bytes,
            layout,
            extent,
        );

        self.uniform_cpu = TerrainFieldUniform {
            world_min_size: [
                upload.world_min_x,
                upload.world_min_z,
                upload.world_size_x.max(1e-3),
                upload.world_size_z.max(1e-3),
            ],
            height_water: [
                upload.min_y,
                upload.max_y,
                upload.water_level.unwrap_or(-100_000.0),
                if upload.water_level.is_some() { 1.0 } else { 0.0 },
            ],
            dims_flags: [w, h, mips, 1],
        };
        self.valid = true;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.uniform_cpu));
        self.regenerate_mips(device, queue);
    }

    /// O(brush_area) incremental sub-rectangle upload for real-time brush/river edits.
    pub fn upload_dirty_rect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        min_x: u32,
        min_z: u32,
        width: u32,
        height: u32,
        height_normal_rgba: &[[f32; 4]],
        biome_flow_rgba: &[[f32; 4]],
    ) {
        if !self.valid || width == 0 || height == 0 {
            return;
        }
        if min_x + width > self.dims[0] || min_z + height > self.dims[1] {
            return;
        }
        let expected = (width as usize) * (height as usize);
        if height_normal_rgba.len() < expected || biome_flow_rgba.len() < expected {
            return;
        }
        let hn_bytes = pack_rgba16f_bytes(&height_normal_rgba[..expected]);
        let bf_bytes = pack_rgba16f_bytes(&biome_flow_rgba[..expected]);

        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 8),
            rows_per_image: Some(height),
        };
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let origin = wgpu::Origin3d {
            x: min_x,
            y: min_z,
            z: 0,
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.height_normal_tex,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            &hn_bytes,
            layout,
            extent,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.biome_flow_tex,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            &bf_bytes,
            layout,
            extent,
        );
        self.regenerate_mips(device, queue);
    }

    fn regenerate_mips(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.mip_count <= 1 {
            return;
        }
        for mode in 0..2u32 {
            let views = if mode == 0 {
                &self.height_normal_mip_views
            } else {
                &self.biome_flow_mip_views
            };
            let mut src_w = self.dims[0];
            let mut src_h = self.dims[1];
            for level in 1..self.mip_count as usize {
                let dst_w = (src_w / 2).max(1);
                let dst_h = (src_h / 2).max(1);
                let mu = MipUniform {
                    src_dims: [src_w, src_h],
                    dst_dims: [dst_w, dst_h],
                    mode,
                    _pad: [0; 3],
                };
                queue.write_buffer(&self.mip_uniform_buf, 0, bytemuck::bytes_of(&mu));
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("terrain_field_mip_bg"),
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
                    label: Some("terrain_field_mip_enc"),
                });
                {
                    let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("terrain_field_mip_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.mip_pipeline);
                    cpass.set_bind_group(0, &bg, &[]);
                    cpass.dispatch_workgroups(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
                }
                queue.submit(Some(enc.finish()));
                src_w = dst_w;
                src_h = dst_h;
            }
        }
    }
}
