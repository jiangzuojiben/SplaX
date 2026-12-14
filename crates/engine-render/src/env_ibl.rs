//! P0: HDRI / Equirectangular Environment Map -> 6-Mip Octahedral GGX PMREM IBL Cache.
//!
//! Converts any equirectangular image (`.hdr` Radiance RGBE, `.png`, `.jpg`, `.webp`) into:
//! - A 256×256 6-mip `Rgba16Float` Octahedral PMREM texture for roughness-convolved specular IBL.
//! - Exact Sloan L2 Spherical Harmonics (`[[f32; 4]; 7]`) for diffuse IBL & Surfel GI sky coherence.
//! When `env_hdri_uri` is empty or fails to load, falls back cleanly to a 1×1 black dummy texture
//! (`active == false`), preserving the existing procedural sky IBL with zero overhead.

use bytemuck::{Pod, Zeroable};
use std::path::Path;

pub const ENV_PMREM_DIM: u32 = 256;
pub const ENV_PMREM_MIPS: u32 = 6; // 256, 128, 64, 32, 16, 8

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct PmremUniform {
    dims_mip: [u32; 4],
    params: [f32; 4],
}

pub struct EnvIblCache {
    _pmrem_tex: wgpu::Texture,
    pmrem_full_view: wgpu::TextureView,
    pmrem_mip_views: [wgpu::TextureView; ENV_PMREM_MIPS as usize],
    equirect_pipeline: wgpu::ComputePipeline,
    convolve_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    loaded_uri: String,
    active: bool,
    sh_thumb: Option<(u32, u32, Vec<[f32; 3]>)>,
    cached_sh_yaw_bits: u32,
    cached_sh: Option<[[f32; 4]; 7]>,
    generation: u64,
}

impl EnvIblCache {
    pub fn new(device: &wgpu::Device) -> Self {
        let pmrem_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env_oct_pmrem_tex"),
            size: wgpu::Extent3d {
                width: ENV_PMREM_DIM,
                height: ENV_PMREM_DIM,
                depth_or_array_layers: 1,
            },
            mip_level_count: ENV_PMREM_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let pmrem_full_view = pmrem_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("env_oct_pmrem_full_view"),
            ..Default::default()
        });
        let pmrem_mip_views = std::array::from_fn(|mip| {
            pmrem_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("env_oct_pmrem_mip_view"),
                base_mip_level: mip as u32,
                mip_level_count: Some(1),
                ..Default::default()
            })
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("env_pmrem_gen_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/env_pmrem_gen.wgsl").into(),
            ),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("env_pmrem_gen_bgl"),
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("env_pmrem_gen_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let equirect_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("env_equirect_to_oct_pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_equirect_to_oct"),
                compilation_options: Default::default(),
                cache: None,
            });
        let convolve_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("env_pmrem_convolve_pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_pmrem_convolve"),
                compilation_options: Default::default(),
                cache: None,
            });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("env_pmrem_uniform"),
            size: std::mem::size_of::<PmremUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("env_pmrem_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            _pmrem_tex: pmrem_tex,
            pmrem_full_view,
            pmrem_mip_views,
            equirect_pipeline,
            convolve_pipeline,
            bgl,
            uniform_buf,
            linear_sampler,
            loaded_uri: String::new(),
            active: false,
            sh_thumb: None,
            cached_sh_yaw_bits: u32::MAX,
            cached_sh: None,
            generation: 1,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.pmrem_full_view
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Optional Sloan L2 diffuse SH pre-integrated from the active HDRI (rotated by `yaw_rad`).
    pub fn sky_sh(&self) -> Option<[[f32; 4]; 7]> {
        self.cached_sh
    }

    /// Synchronize the cached PMREM texture with `uri` and update diffuse SH for `yaw_rad`.
    /// Reloads & GPU-convolves ONLY when `uri` changes; yaw changes only re-project the tiny 64×32 thumbnail (~15µs).
    pub fn sync_uri_and_yaw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uri: &str,
        yaw_rad: f32,
    ) {
        let trimmed = uri.trim();
        let yaw_bits = yaw_rad.to_bits();
        if trimmed == self.loaded_uri {
            if self.active && yaw_bits != self.cached_sh_yaw_bits {
                if let Some((tw, th, ref thumb)) = self.sh_thumb {
                    self.cached_sh = Some(project_equirect_to_sloan_l2_sh(tw, th, thumb, yaw_rad));
                    self.cached_sh_yaw_bits = yaw_bits;
                }
            }
            return;
        }
        self.loaded_uri = trimmed.to_string();
        if trimmed.is_empty() {
            self.active = false;
            self.sh_thumb = None;
            self.cached_sh = None;
            self.cached_sh_yaw_bits = u32::MAX;
            return;
        }

        let resolved = trimmed
            .strip_prefix("res://")
            .or_else(|| trimmed.strip_prefix("RES://"))
            .unwrap_or(trimmed);
        let Ok(bytes) = std::fs::read(Path::new(resolved)) else {
            self.active = false;
            self.sh_thumb = None;
            self.cached_sh = None;
            self.cached_sh_yaw_bits = u32::MAX;
            return;
        };
        let Ok((w, h, linear_rgb)) = decode_equirect_linear_rgb(&bytes) else {
            self.active = false;
            self.sh_thumb = None;
            self.cached_sh = None;
            self.cached_sh_yaw_bits = u32::MAX;
            return;
        };
        self.upload_and_prefilter(device, queue, w, h, &linear_rgb, yaw_rad);
    }

    /// Upload linear float RGB equirectangular pixels (`w * h * 3`) and pre-filter into 6-mip Oct PMREM.
    pub fn upload_and_prefilter(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        linear_rgb: &[[f32; 3]],
        yaw_rad: f32,
    ) {
        if width == 0 || height == 0 || linear_rgb.len() < (width as usize * height as usize) {
            self.active = false;
            self.sh_thumb = None;
            self.cached_sh = None;
            self.cached_sh_yaw_bits = u32::MAX;
            return;
        }
        // Pack to Rgba16Float host staging bytes
        let mut rgba16: Vec<u16> = Vec::with_capacity((width * height * 4) as usize);
        let one_f16 = f32_to_f16_bits(1.0);
        for px in &linear_rgb[..(width * height) as usize] {
            rgba16.push(f32_to_f16_bits(px[0].clamp(0.0, 64.0)));
            rgba16.push(f32_to_f16_bits(px[1].clamp(0.0, 64.0)));
            rgba16.push(f32_to_f16_bits(px[2].clamp(0.0, 64.0)));
            rgba16.push(one_f16);
        }

        let src_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env_equirect_src_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&rgba16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Pass 0: Equirectangular -> Octahedral Mip 0 (256x256)
        {
            let u0 = PmremUniform {
                dims_mip: [ENV_PMREM_DIM, 0, 1, 0],
                params: [0.0, 32.0, 0.0, 0.0],
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u0));
            let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("env_equirect_to_oct_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.pmrem_mip_views[0]),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("env_pmrem_mip0_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("env_equirect_to_oct_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.equirect_pipeline);
                cpass.set_bind_group(0, &bg0, &[]);
                cpass.dispatch_workgroups(ENV_PMREM_DIM.div_ceil(8), ENV_PMREM_DIM.div_ceil(8), 1);
            }
            queue.submit(Some(enc.finish()));
        }

        // Passes 1..5: GGX Importance-Sampled PMREM Convolution from Mip 0 -> Mips 1..5
        for mip in 1..ENV_PMREM_MIPS {
            let dim = (ENV_PMREM_DIM >> mip).max(1);
            let roughness = (mip as f32) / ((ENV_PMREM_MIPS - 1) as f32);
            let samples = match mip {
                1 => 48,
                2 => 64,
                3 => 80,
                _ => 96,
            };
            let u = PmremUniform {
                dims_mip: [dim, mip, samples, 0],
                params: [roughness, 32.0, 0.0, 0.0],
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("env_pmrem_convolve_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.pmrem_mip_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            &self.pmrem_mip_views[mip as usize],
                        ),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("env_pmrem_mip_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("env_pmrem_convolve_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.convolve_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(dim.div_ceil(8), dim.div_ceil(8), 1);
            }
            queue.submit(Some(enc.finish()));
        }

        // Build a compact 64x32 thumbnail for instant yaw-rotated diffuse SH re-projection
        let tw = width.min(64).max(1);
        let th = height.min(32).max(1);
        let mut thumb = Vec::with_capacity((tw * th) as usize);
        for ty in 0..th {
            let sy = (((ty as f32 + 0.5) / th as f32) * height as f32)
                .floor()
                .clamp(0.0, (height - 1) as f32) as u32;
            for tx in 0..tw {
                let sx = (((tx as f32 + 0.5) / tw as f32) * width as f32)
                    .floor()
                    .clamp(0.0, (width - 1) as f32) as u32;
                thumb.push(linear_rgb[(sy * width + sx) as usize]);
            }
        }
        self.cached_sh = Some(project_equirect_to_sloan_l2_sh(tw, th, &thumb, yaw_rad));
        self.cached_sh_yaw_bits = yaw_rad.to_bits();
        self.sh_thumb = Some((tw, th, thumb));
        self.active = true;
        self.generation = self.generation.wrapping_add(1);
    }
}

/// Decode equirectangular `.hdr` (Radiance RGBE), `.png`, `.jpg`, or `.webp` into linear RGB floats.
fn decode_equirect_linear_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<[f32; 3]>), String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("Failed to decode environment image: {e}"))?;
    let rgb32 = img.to_rgb32f();
    let w = rgb32.width();
    let h = rgb32.height();
    let raw = rgb32.as_raw();
    let mut out = Vec::with_capacity((w * h) as usize);
    for ch in raw.chunks_exact(3) {
        out.push([
            if ch[0].is_finite() { ch[0].max(0.0) } else { 0.0 },
            if ch[1].is_finite() { ch[1].max(0.0) } else { 0.0 },
            if ch[2].is_finite() { ch[2].max(0.0) } else { 0.0 },
        ]);
    }
    Ok((w, h, out))
}

/// Project equirectangular linear RGB radiance into UE 5.9 Sloan pre-convolved L2 SH (`7 x vec4`),
/// applying Y-axis environment rotation `yaw_rad` matching `gi_ssr_composite.wgsl` (`rotate_y(r_dir, -yaw)`).
pub fn project_equirect_to_sloan_l2_sh(
    width: u32,
    height: u32,
    linear_rgb: &[[f32; 3]],
    yaw_rad: f32,
) -> [[f32; 4]; 7] {
    // Subsample up to 128x64 for fast (<1ms) deterministic integration
    let step_x = (width / 128).max(1);
    let step_y = (height / 64).max(1);
    let mut c = [[0.0f64; 3]; 9];
    let mut w_total = 0.0f64;
    let (sy, cy) = (yaw_rad as f64).sin_cos();

    let mut y = 0u32;
    while y < height {
        let v = (y as f64 + 0.5) / (height as f64);
        let theta = v * std::f64::consts::PI;
        let sin_t = theta.sin().max(1e-5);
        let cos_t = theta.cos();
        let mut x = 0u32;
        while x < width {
            let u = (x as f64 + 0.5) / (width as f64);
            let phi = (u - 0.5) * std::f64::consts::TAU;
            let ex = sin_t * phi.cos();
            let ey = cos_t;
            let ez = sin_t * phi.sin();
            // Rotate unrotated env direction by +yaw around Y into world space
            let dx = ex * cy + ez * sy;
            let dy = ey;
            let dz = -ex * sy + ez * cy;
            let px = linear_rgb[(y * width + x) as usize];
            let weight = sin_t;
            w_total += weight;

            let y00 = 0.28209479177387814;
            let y1m1 = 0.4886025119029199 * dy;
            let y10 = 0.4886025119029199 * dz;
            let y11 = 0.4886025119029199 * dx;
            let y2m2 = 1.0925484305920792 * dx * dy;
            let y2m1 = 1.0925484305920792 * dy * dz;
            let y20 = 0.31539156525252005 * (3.0 * dz * dz - 1.0);
            let y21 = 1.0925484305920792 * dx * dz;
            let y22 = 0.5462742152960396 * (dx * dx - dy * dy);
            let basis = [y00, y1m1, y10, y11, y2m2, y2m1, y20, y21, y22];

            for k in 0..9 {
                let bw = basis[k] * weight;
                c[k][0] += (px[0] as f64).min(32.0) * bw;
                c[k][1] += (px[1] as f64).min(32.0) * bw;
                c[k][2] += (px[2] as f64).min(32.0) * bw;
            }
            x += step_x;
        }
        y += step_y;
    }

    let norm = (4.0 * std::f64::consts::PI) / w_total.max(1e-6);
    for row in &mut c {
        for ch in row.iter_mut() {
            *ch *= norm;
        }
    }

    // Ramamoorthi/Sloan cosine-lobe irradiance convolution factors divided by PI:
    // A0/PI = 1.0, A1/PI = 2/3, A2/PI = 1/4 (uniform white radiance integrates to (1,1,1)).
    let a0 = 0.28209479177387814 * 1.0;
    let a1 = 0.4886025119029199 * (2.0 / 3.0);
    let a2_xy = 1.0925484305920792 * 0.25;
    let a2_z = 0.31539156525252005 * 0.25;
    let a2_d = 0.5462742152960396 * 0.25;

    let mut out = [[0.0f32; 4]; 7];
    for ch in 0..3 {
        out[ch] = [
            (a1 * c[3][ch]) as f32,
            (a1 * c[1][ch]) as f32,
            (a1 * c[2][ch]) as f32,
            (a0 * c[0][ch] - a2_z * c[6][ch]) as f32,
        ];
        out[3 + ch] = [
            (a2_xy * c[4][ch]) as f32,
            (a2_xy * c[5][ch]) as f32,
            (3.0 * a2_z * c[6][ch]) as f32,
            (a2_xy * c[7][ch]) as f32,
        ];
    }
    out[6] = [
        (a2_d * c[8][0]) as f32,
        (a2_d * c[8][1]) as f32,
        (a2_d * c[8][2]) as f32,
        0.0,
    ];
    out
}

/// IEEE-754 float32 -> float16 bit conversion (safe, finite, non-negative).
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7BFF; // clamp Inf/NaN to max finite f16
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::lighting::eval_sky_sh_diffuse_cpu;
    use glam::Vec3;

    #[test]
    fn uniform_white_equirect_integrates_to_one() {
        let w = 64u32;
        let h = 32u32;
        let white = vec![[1.0f32, 1.0, 1.0]; (w * h) as usize];
        let sh = project_equirect_to_sloan_l2_sh(w, h, &white, 0.0);
        for n in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::new(0.4, 0.8, -0.4).normalize(),
        ] {
            let irr = eval_sky_sh_diffuse_cpu(&sh, n);
            assert!(
                (irr - Vec3::ONE).length() < 0.02,
                "Expected ~(1,1,1) for uniform white HDRI along {n:?}, got {irr:?}"
            );
        }
    }

    #[test]
    fn hdri_yaw_rotation_shifts_lobe_consistently() {
        // Place a bright directional sun spot at phi=0 (+X, u=0.5, v=0.5)
        let w = 64u32;
        let h = 32u32;
        let mut img = vec![[0.0f32; 3]; (w * h) as usize];
        for y in 14..18 {
            for x in 30..34 {
                img[(y * w + x) as usize] = [10.0, 8.0, 6.0];
            }
        }
        let sh0 = project_equirect_to_sloan_l2_sh(w, h, &img, 0.0);
        assert!(
            eval_sky_sh_diffuse_cpu(&sh0, Vec3::X).x > eval_sky_sh_diffuse_cpu(&sh0, Vec3::NEG_X).x * 2.0,
            "unrotated spot should illuminate +X strongly"
        );
        // Rotate by +90 deg around Y: (+1, 0, 0) -> (0, 0, -1) under dx=ex*cy+ez*sy, dz=-ex*sy+ez*cy
        let sh90 = project_equirect_to_sloan_l2_sh(w, h, &img, std::f32::consts::FRAC_PI_2);
        let at_neg_z = eval_sky_sh_diffuse_cpu(&sh90, Vec3::NEG_Z).x;
        let at_pos_z = eval_sky_sh_diffuse_cpu(&sh90, Vec3::Z).x;
        assert!(
            at_neg_z > at_pos_z * 2.0,
            "rotated spot (+90 deg) should illuminate -Z strongly (neg_z={at_neg_z}, pos_z={at_pos_z})"
        );
    }
}
