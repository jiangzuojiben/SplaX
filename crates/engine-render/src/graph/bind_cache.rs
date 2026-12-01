use crate::graph::handle::{LayoutKey, PhysicalId};
use std::collections::HashMap;
use std::sync::Arc;

/// Hashable identity of a single binding slot inside a `wgpu::BindGroup`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PhysicalBindingKey {
    Buffer {
        id: PhysicalId,
        generation: u64,
        offset: u64,
        size: u64,
    },
    TextureView {
        id: PhysicalId,
        generation: u64,
        mip: u32,
        layer: u32,
    },
    Sampler {
        id: PhysicalId,
    },
}

impl PhysicalBindingKey {
    pub fn buffer(id: PhysicalId, generation: u64) -> Self {
        Self::Buffer {
            id,
            generation,
            offset: 0,
            size: 0,
        }
    }

    pub fn texture(id: PhysicalId, generation: u64) -> Self {
        Self::TextureView {
            id,
            generation,
            mip: 0,
            layer: 0,
        }
    }

    pub fn sampler(id: PhysicalId) -> Self {
        Self::Sampler { id }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CacheKey {
    layout: LayoutKey,
    bindings: Vec<PhysicalBindingKey>,
}

struct CachedEntry {
    bind_group: Arc<wgpu::BindGroup>,
    last_used_frame: u64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BindGroupCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
}

/// Frame-aware cache for `wgpu::BindGroup` keyed by `(LayoutKey, PhysicalBindingKey[])`.
/// Eliminates per-frame `create_bind_group` churn in steady state while automatically
/// invalidating whenever transient aliasing, resize, or `GpuSplatPool::generation` changes.
#[derive(Default)]
pub struct BindGroupCache {
    entries: HashMap<CacheKey, CachedEntry>,
    frame_index: u64,
    hits: u64,
    misses: u64,
}

impl BindGroupCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin_frame(&mut self, frame_index: u64) {
        self.frame_index = frame_index;
    }

    pub fn stats(&self) -> BindGroupCacheStats {
        BindGroupCacheStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.entries.len(),
        }
    }

    pub fn get_or_create<F>(
        &mut self,
        layout: LayoutKey,
        bindings: &[PhysicalBindingKey],
        create: F,
    ) -> Arc<wgpu::BindGroup>
    where
        F: FnOnce() -> wgpu::BindGroup,
    {
        let key = CacheKey {
            layout,
            bindings: bindings.to_vec(),
        };
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_frame = self.frame_index;
            self.hits = self.hits.wrapping_add(1);
            return entry.bind_group.clone();
        }

        self.misses = self.misses.wrapping_add(1);
        let bg = Arc::new(create());
        self.entries.insert(
            key,
            CachedEntry {
                bind_group: bg.clone(),
                last_used_frame: self.frame_index,
            },
        );
        bg
    }

    pub fn evict_stale(&mut self, max_idle_frames: u64) {
        let cur = self.frame_index;
        self.entries
            .retain(|_, v| cur.saturating_sub(v.last_used_frame) <= max_idle_frames);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}
