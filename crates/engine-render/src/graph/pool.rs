use crate::graph::handle::{ExtractionSlot, PhysicalId, RgBufferDesc, RgTextureDesc};
use std::collections::HashMap;
use std::sync::Arc;

/// Persistent handle to a physical GPU texture retained past frame end (e.g. for 1x1 GPU picking,
/// PNG export, or temporal history).
#[derive(Clone, Debug)]
pub struct RetainedTexture {
    pub id: PhysicalId,
    pub texture: Arc<wgpu::Texture>,
    pub view: Arc<wgpu::TextureView>,
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub format: wgpu::TextureFormat,
    pub mip_count: u32,
    pub usage: wgpu::TextureUsages,
}

/// Persistent handle to a physical GPU buffer.
#[derive(Clone, Debug)]
pub struct RetainedBuffer {
    pub id: PhysicalId,
    pub buffer: Arc<wgpu::Buffer>,
    pub size: u64,
    pub usage: wgpu::BufferUsages,
}

/// Post-frame map of extracted textures populated by `RenderGraph::execute`.
#[derive(Default, Clone, Debug)]
pub struct ExtractedTargets {
    pub textures: HashMap<ExtractionSlot, RetainedTexture>,
}

impl ExtractedTargets {
    pub fn get(&self, slot: ExtractionSlot) -> Option<&RetainedTexture> {
        self.textures.get(&slot)
    }

    pub fn insert(&mut self, slot: ExtractionSlot, tex: RetainedTexture) {
        self.textures.insert(slot, tex);
    }

    pub fn clear(&mut self) {
        self.textures.clear();
    }
}

/// Lifetime interval `[first_exec, last_exec]` (inclusive) in compiled topological execution indices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LifetimeInterval {
    pub first: usize,
    pub last: usize,
}

impl LifetimeInterval {
    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TexturePoolKey {
    width: u32,
    height: u32,
    depth_or_layers: u32,
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    mip_count: u32,
}

impl TexturePoolKey {
    fn from_desc(desc: &RgTextureDesc) -> Self {
        Self {
            width: desc.width.max(1),
            height: desc.height.max(1),
            depth_or_layers: desc.depth_or_layers.max(1),
            dimension: desc.dimension,
            format: desc.format,
            mip_count: desc.mip_count.max(1),
        }
    }
}

struct PooledTexture {
    key: TexturePoolKey,
    retained: RetainedTexture,
    last_used_frame: u64,
    frame_intervals: Vec<LifetimeInterval>,
}

struct PooledBuffer {
    retained: RetainedBuffer,
    last_used_frame: u64,
    frame_intervals: Vec<LifetimeInterval>,
}

/// Per-frame allocation & aliasing metrics for diagnostics and unit tests.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TransientPoolStats {
    pub frame_index: u64,
    pub pooled_textures: usize,
    pub pooled_buffers: usize,
    pub textures_allocated_this_frame: usize,
    pub textures_reused_this_frame: usize,
    pub textures_aliased_this_frame: usize,
    pub buffers_allocated_this_frame: usize,
    pub buffers_reused_this_frame: usize,
    pub buffers_aliased_this_frame: usize,
    pub evicted_this_frame: usize,
}

/// Descriptor-matched transient resource pool with intra-frame lifetime aliasing and LRU eviction.
/// Two transient virtual textures/buffers with identical geometry/format and non-overlapping
/// `[first_exec, last_exec]` lifetimes safely share one underlying `wgpu::Texture`/`wgpu::Buffer`.
pub struct TransientResourcePool {
    textures: Vec<PooledTexture>,
    buffers: Vec<PooledBuffer>,
    frame_index: u64,
    last_stats: TransientPoolStats,
}

impl Default for TransientResourcePool {
    fn default() -> Self {
        Self::new()
    }
}

impl TransientResourcePool {
    pub fn new() -> Self {
        Self {
            textures: Vec::new(),
            buffers: Vec::new(),
            frame_index: 0,
            last_stats: TransientPoolStats::default(),
        }
    }

    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    pub fn last_stats(&self) -> TransientPoolStats {
        self.last_stats
    }

    /// Begin a new RenderGraph frame, resetting intra-frame interval reservations.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
        for t in &mut self.textures {
            t.frame_intervals.clear();
        }
        for b in &mut self.buffers {
            b.frame_intervals.clear();
        }
        self.last_stats = TransientPoolStats {
            frame_index: self.frame_index,
            ..Default::default()
        };
    }

    /// Reserve a pooled physical texture that has been re-imported as `ExternalTexture::Retained`
    /// so no transient texture in the current graph can alias it during this frame.
    pub fn reserve_imported_texture(&mut self, id: PhysicalId) {
        for entry in &mut self.textures {
            if entry.retained.id == id {
                entry.frame_intervals.push(LifetimeInterval {
                    first: 0,
                    last: usize::MAX,
                });
                entry.last_used_frame = self.frame_index;
                break;
            }
        }
    }

    /// Acquire (or alias) a pooled `wgpu::Texture` matching `desc` and containing `required_usage`
    /// that does not overlap `lifetime` with any other virtual resource already assigned to it this frame.
    pub fn acquire_texture(
        &mut self,
        device: &wgpu::Device,
        desc: &RgTextureDesc,
        required_usage: wgpu::TextureUsages,
        lifetime: LifetimeInterval,
    ) -> RetainedTexture {
        let key = TexturePoolKey::from_desc(desc);
        let usage = required_usage | desc.extra_usage;

        for entry in &mut self.textures {
            if entry.key == key
                && entry.retained.usage.contains(usage)
                && entry.frame_intervals.iter().all(|iv| !iv.overlaps(lifetime))
            {
                let aliased = !entry.frame_intervals.is_empty();
                entry.frame_intervals.push(lifetime);
                entry.last_used_frame = self.frame_index;
                self.last_stats.textures_reused_this_frame += 1;
                if aliased {
                    self.last_stats.textures_aliased_this_frame += 1;
                }
                return entry.retained.clone();
            }
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(desc.label),
            size: wgpu::Extent3d {
                width: key.width,
                height: key.height,
                depth_or_array_layers: key.depth_or_layers,
            },
            mip_level_count: key.mip_count,
            sample_count: 1,
            dimension: key.dimension,
            format: key.format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let retained = RetainedTexture {
            id: PhysicalId::next(),
            texture: Arc::new(texture),
            view: Arc::new(view),
            width: key.width,
            height: key.height,
            depth_or_layers: key.depth_or_layers,
            format: key.format,
            mip_count: key.mip_count,
            usage,
        };

        self.textures.push(PooledTexture {
            key,
            retained: retained.clone(),
            last_used_frame: self.frame_index,
            frame_intervals: vec![lifetime],
        });
        self.last_stats.textures_allocated_this_frame += 1;
        retained
    }

    /// Acquire (or alias) a pooled `wgpu::Buffer` of at least `desc.size` containing `required_usage`.
    pub fn acquire_buffer(
        &mut self,
        device: &wgpu::Device,
        desc: &RgBufferDesc,
        required_usage: wgpu::BufferUsages,
        lifetime: LifetimeInterval,
    ) -> RetainedBuffer {
        let min_size = desc.size.max(16);
        let usage = required_usage | desc.extra_usage;

        for entry in &mut self.buffers {
            if entry.retained.size >= min_size
                && entry.retained.size <= min_size.saturating_mul(2).max(256)
                && entry.retained.usage.contains(usage)
                && entry.frame_intervals.iter().all(|iv| !iv.overlaps(lifetime))
            {
                let aliased = !entry.frame_intervals.is_empty();
                entry.frame_intervals.push(lifetime);
                entry.last_used_frame = self.frame_index;
                self.last_stats.buffers_reused_this_frame += 1;
                if aliased {
                    self.last_stats.buffers_aliased_this_frame += 1;
                }
                return entry.retained.clone();
            }
        }

        let aligned_size = min_size.div_ceil(16) * 16;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(desc.label),
            size: aligned_size,
            usage,
            mapped_at_creation: false,
        });
        let retained = RetainedBuffer {
            id: PhysicalId::next(),
            buffer: Arc::new(buffer),
            size: aligned_size,
            usage,
        };
        self.buffers.push(PooledBuffer {
            retained: retained.clone(),
            last_used_frame: self.frame_index,
            frame_intervals: vec![lifetime],
        });
        self.last_stats.buffers_allocated_this_frame += 1;
        retained
    }

    /// Evict transient textures/buffers that have not been touched for more than `max_idle_frames`.
    pub fn end_frame_evict(&mut self, max_idle_frames: u64) {
        let cur = self.frame_index;
        let before = self.textures.len() + self.buffers.len();
        self.textures
            .retain(|e| cur.saturating_sub(e.last_used_frame) <= max_idle_frames);
        self.buffers
            .retain(|e| cur.saturating_sub(e.last_used_frame) <= max_idle_frames);
        let after = self.textures.len() + self.buffers.len();
        self.last_stats.evicted_this_frame = before.saturating_sub(after);
        self.last_stats.pooled_textures = self.textures.len();
        self.last_stats.pooled_buffers = self.buffers.len();
    }

    pub fn clear(&mut self) {
        self.textures.clear();
        self.buffers.clear();
    }
}
