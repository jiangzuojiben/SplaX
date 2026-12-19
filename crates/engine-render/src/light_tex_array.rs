//! Unified 512x512x16 `Rgba8UnormSrgb` Light Texture Array with full 10-level GPU mipmap chain.
//!
//! Shared by:
//! - LTC Textured / Video Area Lights (roughness-convolved specular + diffuse + GI + VolFog)
//! - `visible_to_camera` emissive Area Light panels (mip 0 display)
//! - SpotLight Gobo / Cookie projections (deferred PBR + volumetric fog god-rays)
//!
//! Mip generation uses `RenderPipeline` fullscreen passes (`light_tex_mip.wgsl`) rather than compute
//! `STORAGE_BINDING` to stay 100% compliant with WebGPU `Limits::default()` on `Rgba8UnormSrgb`.

use crate::dynamic_textures::{DynamicTexturePool, normalize_slot_name};
use crate::graph::PhysicalId;
use engine_render_config::render_ext::DynamicTextureFormat;

pub const MAX_LIGHT_TEX_LAYERS: usize = 16;
pub const LIGHT_TEX_DIM: u32 = 512;
pub const LIGHT_TEX_MIPS: u32 = 10; // 512 -> 256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
pub const LIGHT_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LightTexLayerSlot {
    pub source_slot_name: Option<String>,
    pub last_generation: u64,
    pub last_content_version: u64,
    pub last_used_frame: u64,
}

/// Pure CPU LRU layer allocator & dirty-version tracker for the 16-layer Light Texture Array.
#[derive(Clone, Debug)]
pub struct LightTexSlotTracker {
    slots: [LightTexLayerSlot; MAX_LIGHT_TEX_LAYERS],
}

impl Default for LightTexSlotTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl LightTexSlotTracker {
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| LightTexLayerSlot::default()),
        }
    }

    /// Resolve an existing layer for `slot_name`, or assign a free / LRU-evicted layer in `0..16`.
    pub fn resolve_or_assign(&mut self, slot_name: &str, frame_idx: u64) -> Option<u32> {
        let key = normalize_slot_name(slot_name).trim();
        if key.is_empty() {
            return None;
        }
        // 1. Reuse already-assigned layer
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.source_slot_name.as_deref() == Some(key) {
                slot.last_used_frame = frame_idx;
                return Some(idx as u32);
            }
        }
        // 2. Claim first empty layer
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.source_slot_name.is_none() {
                slot.source_slot_name = Some(key.to_string());
                slot.last_generation = 0;
                slot.last_content_version = 0;
                slot.last_used_frame = frame_idx;
                return Some(idx as u32);
            }
        }
        // 3. LRU eviction (avoid evicting a slot already touched in the current frame)
        let candidate = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.last_used_frame < frame_idx)
            .min_by_key(|(_, s)| s.last_used_frame)
            .map(|(i, _)| i)?;
        let slot = &mut self.slots[candidate];
        slot.source_slot_name = Some(key.to_string());
        slot.last_generation = 0;
        slot.last_content_version = 0;
        slot.last_used_frame = frame_idx;
        Some(candidate as u32)
    }

    /// Resolve a dynamic texture slot name to a `LightTextureArray` layer (`0..15`), only if the
    /// slot currently exists in `dyn_pool` and has a float-filterable format.
    pub fn resolve_slot(
        &mut self,
        slot_name: &str,
        dyn_pool: &DynamicTexturePool,
        frame_idx: u64,
    ) -> Option<u32> {
        let entry = dyn_pool.get(slot_name)?;
        if entry.format == DynamicTextureFormat::R32Float {
            return None;
        }
        self.resolve_or_assign(&entry.name, frame_idx)
    }

    /// Check all assigned layers against `(generation, content_version)` from `query` and return
    /// dirty `(layer_index, source_slot_name)` pairs that require blit + mipmap regeneration.
    pub fn collect_dirty<F>(&mut self, mut query: F) -> Vec<(u32, String)>
    where
        F: FnMut(&str) -> Option<(u64, u64)>,
    {
        let mut dirty = Vec::new();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            let Some(ref name) = slot.source_slot_name else {
                continue;
            };
            let Some((tex_gen, ver)) = query(name) else {
                continue;
            };
            if slot.last_generation != tex_gen || slot.last_content_version != ver {
                slot.last_generation = tex_gen;
                slot.last_content_version = ver;
                dirty.push((idx as u32, name.clone()));
            }
        }
        dirty
    }

    /// Collect all assigned layers whose dynamic texture has been created or updated since the
    /// last GPU blit/mipgen pass.
    pub fn collect_dirty_layers(&mut self, dyn_pool: &DynamicTexturePool) -> Vec<(u32, String)> {
        self.collect_dirty(|name| {
            let e = dyn_pool.get(name)?;
            if e.format == DynamicTextureFormat::R32Float {
                return None;
            }
            Some((e.generation, e.content_version))
        })
    }

    pub fn slot(&self, layer: usize) -> Option<&LightTexLayerSlot> {
        self.slots.get(layer)
    }

    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = LightTexLayerSlot::default();
        }
    }
}

/// GPU-resident `512x512x16` sRGB mipmapped texture array + fullscreen mip-generation pipelines.
pub struct LightTextureArray {
    _texture: wgpu::Texture,
    array_view: wgpu::TextureView,
    array_view_id: PhysicalId,
    mip_views: Vec<Vec<wgpu::TextureView>>, // [layer][mip]
    /// Pre-created immutable mip-downsample bind groups `[layer][mip - 1]` for `mip in 1..LIGHT_TEX_MIPS`.
    mip_down_bgs: Vec<Vec<wgpu::BindGroup>>,
    bgl: wgpu::BindGroupLayout,
    blit_pipeline: wgpu::RenderPipeline,
    mip_down_pipeline: wgpu::RenderPipeline,
    linear_sampler: wgpu::Sampler,
}

impl LightTextureArray {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("light_tex_array_512x16"),
            size: wgpu::Extent3d {
                width: LIGHT_TEX_DIM,
                height: LIGHT_TEX_DIM,
                depth_or_array_layers: MAX_LIGHT_TEX_LAYERS as u32,
            },
            mip_level_count: LIGHT_TEX_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: LIGHT_TEX_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("light_tex_array_view"),
            format: Some(LIGHT_TEX_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(LIGHT_TEX_MIPS),
            base_array_layer: 0,
            array_layer_count: Some(MAX_LIGHT_TEX_LAYERS as u32),
            usage: None,
        });

        let mut mip_views = Vec::with_capacity(MAX_LIGHT_TEX_LAYERS);
        for layer in 0..MAX_LIGHT_TEX_LAYERS as u32 {
            let mut layer_mips = Vec::with_capacity(LIGHT_TEX_MIPS as usize);
            for mip in 0..LIGHT_TEX_MIPS {
                layer_mips.push(texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("light_tex_layer_mip_view"),
                    format: Some(LIGHT_TEX_FORMAT),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    aspect: wgpu::TextureAspect::All,
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    usage: None,
                }));
            }
            mip_views.push(layer_mips);
        }

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light_tex_mip_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light_tex_mip_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_tex_mip_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/light_tex_mip.wgsl").into()),
        });

        let make_pipeline = |label: &str, fs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: LIGHT_TEX_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let blit_pipeline = make_pipeline("light_tex_blit_pipeline", "fs_blit_to_mip0");
        let mip_down_pipeline = make_pipeline("light_tex_mip_down_pipeline", "fs_gaussian_mip_down");

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("light_tex_mip_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mut mip_down_bgs = Vec::with_capacity(MAX_LIGHT_TEX_LAYERS);
        for layer in 0..MAX_LIGHT_TEX_LAYERS {
            let mut layer_bgs = Vec::with_capacity((LIGHT_TEX_MIPS as usize).saturating_sub(1));
            for mip in 1..(LIGHT_TEX_MIPS as usize) {
                layer_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("light_tex_mip_down_bg"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&mip_views[layer][mip - 1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&linear_sampler),
                        },
                    ],
                }));
            }
            mip_down_bgs.push(layer_bgs);
        }

        Self {
            _texture: texture,
            array_view,
            array_view_id: PhysicalId::next(),
            mip_views,
            mip_down_bgs,
            bgl,
            blit_pipeline,
            mip_down_pipeline,
            linear_sampler,
        }
    }

    pub fn array_view(&self) -> &wgpu::TextureView {
        &self.array_view
    }

    pub fn array_view_id(&self) -> PhysicalId {
        self.array_view_id
    }

    /// Encode fullscreen blit (source -> mip 0) and 9-tap tent/Gaussian mip downsamples (mip 1..9)
    /// strictly for dirty layers.
    pub fn encode_update_dirty_layers(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        dyn_pool: &DynamicTexturePool,
        dirty_layers: &[(u32, String)],
    ) {
        for (layer_u32, slot_name) in dirty_layers {
            let layer = *layer_u32 as usize;
            if layer >= MAX_LIGHT_TEX_LAYERS {
                continue;
            }
            let Some(src_entry) = dyn_pool.get(slot_name) else {
                continue;
            };

            // Pass 0: Blit source dynamic texture into `mip_views[layer][0]` (512x512)
            let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light_tex_blit_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_entry.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("light_tex_blit_mip0"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.mip_views[layer][0],
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&self.blit_pipeline);
                rpass.set_bind_group(0, &blit_bg, &[]);
                rpass.draw(0..3, 0..1);
            }

            // Passes 1..9: 9-tap tent/Gaussian downsample mip `m-1` -> mip `m` (pre-created bind groups)
            for mip in 1..(LIGHT_TEX_MIPS as usize) {
                let down_bg = &self.mip_down_bgs[layer][mip - 1];
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("light_tex_mip_down"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.mip_views[layer][mip],
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&self.mip_down_pipeline);
                rpass.set_bind_group(0, down_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn tracker_allocates_reuses_and_evicts_lru() {
        let mut tracker = LightTexSlotTracker::new();
        // Fill all 16 layers on frames 1..=16
        for i in 0..MAX_LIGHT_TEX_LAYERS {
            let layer = tracker
                .resolve_or_assign(&format!("slot_{i}"), (i + 1) as u64)
                .unwrap();
            assert_eq!(layer, i as u32);
        }
        // Reusing slot_0 refreshes its last_used_frame to 20
        assert_eq!(tracker.resolve_or_assign("dyn://slot_0", 20), Some(0));
        // Assigning a 17th slot on frame 21 should evict slot_1 (least recently used: frame 2)
        assert_eq!(tracker.resolve_or_assign("slot_new", 21), Some(1));
        assert_eq!(
            tracker.slot(1).unwrap().source_slot_name.as_deref(),
            Some("slot_new")
        );
    }

    #[test]
    fn tracker_only_marks_layers_dirty_when_version_changes() {
        let mut tracker = LightTexSlotTracker::new();
        let mut versions: HashMap<String, (u64, u64)> = HashMap::new();
        versions.insert("led_wall".into(), (1, 1));
        versions.insert("gobo_grid".into(), (1, 1));

        let l0 = tracker.resolve_or_assign("led_wall", 1).unwrap();
        let l1 = tracker.resolve_or_assign("gobo_grid", 1).unwrap();
        assert_eq!((l0, l1), (0, 1));

        // Initial pass: both layers dirty
        let d0 = tracker.collect_dirty(|k| versions.get(k).copied());
        assert_eq!(d0.len(), 2);

        // Next frame without changes: 0 dirty layers!
        let d1 = tracker.collect_dirty(|k| versions.get(k).copied());
        assert!(d1.is_empty());

        // Video frame updates `led_wall` content_version only -> only layer 0 dirty!
        versions.insert("led_wall".into(), (1, 2));
        let d2 = tracker.collect_dirty(|k| versions.get(k).copied());
        assert_eq!(d2, vec![(0, "led_wall".to_string())]);
    }
}
