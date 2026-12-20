//! Water Wet-Shoreline & Fullscreen Underwater Meniscus Renderer (`WaterRenderer`).
//!
//! Surface water (Ocean Clipmap, Lake, Pond, Sloping River) and Waterfalls now render
//! natively as 3D Gaussian Splats (`GpuWaterSplats` + `MpmSolver` into `GpuSplatPool::live_splats_buf`).
//! `WaterRenderer` retains zero-mesh-rasterization wet-shoreline modulation (`primary_wet_shoreline`)
//! and conditional fullscreen `water_underwater_pass` (Snell's Window + split-line meniscus + Beer-Lambert fog).

use bytemuck::{Pod, Zeroable};
use engine_water::{WaterBodyComp, WaterKind};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

const WATER_UNDERWATER_SRC: &str = include_str!("../shaders/water_underwater.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct UnderwaterUniform {
    pub absorb_level: [f32; 4],
    pub scatter_fog: [f32; 4],
    pub sun_amp: [f32; 4],
    pub sun_col_en: [f32; 4],
}

/// CPU descriptor for one active water body tracked for wet shoreline & underwater meniscus passes.
#[derive(Clone, Debug)]
pub struct WaterBodyDrawSpec {
    pub entity_id: u64,
    pub model: Mat4,
    pub comp: WaterBodyComp,
}

/// Cached GPU resources & pipeline for fullscreen `water_underwater_pass` and wet-shoreline state.
pub struct WaterRenderer {
    pub underwater_bgl: wgpu::BindGroupLayout,
    pub underwater_pipeline: wgpu::RenderPipeline,
    pub underwater_uniform_buf: wgpu::Buffer,
    pub linear_clamp_sampler: wgpu::Sampler,
    active_draws: Vec<WaterBodyDrawSpec>,
    active_underwater: Option<UnderwaterUniform>,
}

impl WaterRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        let underwater_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water_underwater_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WATER_UNDERWATER_SRC.into()),
        });

        let u_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_2d = |binding: u32, vis: wgpu::ShaderStages, filterable: bool| {
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility: vis,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }
        };

        let underwater_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water_underwater_bgl"),
            entries: &[
                u_entry(0, wgpu::ShaderStages::FRAGMENT),
                u_entry(1, wgpu::ShaderStages::FRAGMENT),
                tex_2d(2, wgpu::ShaderStages::FRAGMENT, true),
                tex_2d(3, wgpu::ShaderStages::FRAGMENT, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let underwater_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water_underwater_pl"),
            bind_group_layouts: &[&underwater_bgl],
            push_constant_ranges: &[],
        });
        let underwater_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water_underwater_pipeline"),
            layout: Some(&underwater_pl),
            vertex: wgpu::VertexState {
                module: &underwater_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &underwater_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: crate::targets::VirtualTargets::SCENE_HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let linear_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water_linear_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let underwater_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water_underwater_uniform"),
            contents: bytemuck::bytes_of(&UnderwaterUniform {
                absorb_level: [0.42, 0.14, 0.06, 0.0],
                scatter_fog: [0.02, 0.14, 0.19, 0.16],
                sun_amp: [0.3, 0.85, 0.4, 0.25],
                sun_col_en: [1.0, 0.95, 0.85, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            underwater_bgl,
            underwater_pipeline,
            underwater_uniform_buf,
            linear_clamp_sampler,
            active_draws: Vec::new(),
            active_underwater: None,
        }
    }

    /// Update active water body metadata for wet shoreline darkening & underwater meniscus post-FX.
    pub fn sync_frame(
        &mut self,
        queue: &wgpu::Queue,
        draws: Vec<WaterBodyDrawSpec>,
        camera_pos: Vec3,
        sun_dir: Vec3,
        sun_color: Vec3,
    ) {
        self.active_draws = draws;
        self.sync_view_camera(queue, camera_pos, sun_dir, sun_color);
    }

    /// Re-evaluate ONLY the per-camera underwater meniscus uniform against the current frame's
    /// already-synced `active_draws` (allows multi-viewport cameras on opposite sides of a water
    /// surface to render independently without re-dispatching ocean FFT or water splats).
    pub fn sync_view_camera(
        &mut self,
        queue: &wgpu::Queue,
        camera_pos: Vec3,
        sun_dir: Vec3,
        sun_color: Vec3,
    ) {
        self.active_underwater =
            Self::check_underwater(&self.active_draws, camera_pos, sun_dir, sun_color);
        if let Some(ref uw) = self.active_underwater {
            queue.write_buffer(&self.underwater_uniform_buf, 0, bytemuck::bytes_of(uw));
        }
    }

    pub fn clear_frame(&mut self) {
        self.active_draws.clear();
        self.active_underwater = None;
    }

    #[inline]
    pub fn active_draws(&self) -> &[WaterBodyDrawSpec] {
        &self.active_draws
    }

    #[inline]
    pub fn has_underwater(&self) -> bool {
        self.active_underwater.is_some()
    }

    /// Compute `(active_water_y, wet_band_height)` for `deferred_pbr` & `gi_ssr_composite` wet shoreline band.
    pub fn primary_wet_shoreline(draws: &[WaterBodyDrawSpec]) -> (f32, f32) {
        for d in draws {
            if matches!(d.comp.kind, WaterKind::Ocean | WaterKind::Lake | WaterKind::Pond)
                && d.comp.material.wet_band_height > 1e-4
            {
                return (d.model.w_axis.y, d.comp.material.wet_band_height.clamp(0.0, 1.5));
            }
        }
        (0.0, 0.0)
    }

    /// Return `Some(UnderwaterUniform)` when the camera is submerged or within `±2.2m` of a water surface.
    pub fn check_underwater(
        draws: &[WaterBodyDrawSpec],
        camera_pos: Vec3,
        sun_dir: Vec3,
        sun_color: Vec3,
    ) -> Option<UnderwaterUniform> {
        for d in draws {
            if !matches!(d.comp.kind, WaterKind::Ocean | WaterKind::Lake | WaterKind::Pond) {
                continue;
            }
            let wy = d.model.w_axis.y;
            if camera_pos.y > wy + 2.2 {
                continue;
            }
            if d.comp.kind != WaterKind::Ocean {
                let loc = d.model.inverse().transform_point3(camera_pos);
                let hx = d.comp.size_xz[0] * 0.5 + 1.0;
                let hz = d.comp.size_xz[1] * 0.5 + 1.0;
                if loc.x.abs() > hx || loc.z.abs() > hz {
                    continue;
                }
            }
            let mat = d.comp.material.sanitized();
            let amp = (d.comp.ocean_spectrum.wave_scale * 0.18).clamp(0.02, 0.8);
            return Some(UnderwaterUniform {
                absorb_level: [
                    mat.absorption_rgb[0],
                    mat.absorption_rgb[1],
                    mat.absorption_rgb[2],
                    wy,
                ],
                scatter_fog: [
                    mat.scatter_rgb[0],
                    mat.scatter_rgb[1],
                    mat.scatter_rgb[2],
                    mat.underwater_fog_density,
                ],
                sun_amp: [sun_dir.x, sun_dir.y, sun_dir.z, amp],
                sun_col_en: [sun_color.x, sun_color.y, sun_color.z, 1.0],
            });
        }
        None
    }
}
