use crate::graph::bind_cache::{BindGroupCache, PhysicalBindingKey};
use crate::graph::blackboard::RgBlackboard;
use crate::graph::builder::{
    BufferNode, ExternalBuffer, ExternalTexture, RenderGraphBuilder, TextureNode,
};
use crate::graph::compile::{CompiledGraph, GraphStats, compile_graph};
use crate::graph::handle::{PhysicalId, RgBufferId, RgTextureId};
use crate::graph::pool::{
    ExtractedTargets, RetainedBuffer, RetainedTexture, TransientPoolStats, TransientResourcePool,
};

enum ResolvedTexture<'a> {
    Transient(RetainedTexture),
    Imported(ExternalTexture<'a>),
    Culled,
}

enum ResolvedBuffer<'a> {
    Transient(RetainedBuffer),
    Imported(ExternalBuffer<'a>),
    Culled,
}

/// Read-only view over all resolved physical textures and buffers for the current pass.
/// Stored as a separate field on `RgPassContext` so callers can simultaneously borrow
/// `ctx.encoder` / `ctx.bind_cache` mutably and `ctx.resources` immutably.
pub struct RgPassResources<'a, 'b> {
    textures: &'b [ResolvedTexture<'a>],
    buffers: &'b [ResolvedBuffer<'a>],
}

impl<'a, 'b> RgPassResources<'a, 'b> {
    pub fn texture_view(&self, id: RgTextureId) -> &'b wgpu::TextureView {
        match &self.textures[id.0 as usize] {
            ResolvedTexture::Transient(r) => r.view.as_ref(),
            ResolvedTexture::Imported(ext) => ext.view(),
            ResolvedTexture::Culled => panic!("Accessed culled RgTextureId({})", id.0),
        }
    }

    pub fn texture(&self, id: RgTextureId) -> Option<&'b wgpu::Texture> {
        match &self.textures[id.0 as usize] {
            ResolvedTexture::Transient(r) => Some(r.texture.as_ref()),
            ResolvedTexture::Imported(ext) => ext.texture(),
            ResolvedTexture::Culled => panic!("Accessed culled RgTextureId({})", id.0),
        }
    }

    pub fn texture_physical_id(&self, id: RgTextureId) -> (PhysicalId, u64) {
        match &self.textures[id.0 as usize] {
            ResolvedTexture::Transient(r) => (r.id, 0),
            ResolvedTexture::Imported(ext) => (ext.physical_id(), ext.generation()),
            ResolvedTexture::Culled => panic!("Accessed culled RgTextureId({})", id.0),
        }
    }

    pub fn tex_binding_key(&self, id: RgTextureId) -> PhysicalBindingKey {
        let (pid, generation) = self.texture_physical_id(id);
        PhysicalBindingKey::texture(pid, generation)
    }

    pub fn texture_dims(&self, id: RgTextureId) -> (u32, u32) {
        match &self.textures[id.0 as usize] {
            ResolvedTexture::Transient(r) => (r.width, r.height),
            ResolvedTexture::Imported(ext) => ext.dimensions(),
            ResolvedTexture::Culled => panic!("Accessed culled RgTextureId({})", id.0),
        }
    }

    pub fn buffer(&self, id: RgBufferId) -> &'b wgpu::Buffer {
        match &self.buffers[id.0 as usize] {
            ResolvedBuffer::Transient(r) => r.buffer.as_ref(),
            ResolvedBuffer::Imported(ext) => ext.buffer,
            ResolvedBuffer::Culled => panic!("Accessed culled RgBufferId({})", id.0),
        }
    }

    pub fn buffer_physical_id(&self, id: RgBufferId) -> (PhysicalId, u64) {
        match &self.buffers[id.0 as usize] {
            ResolvedBuffer::Transient(r) => (r.id, 0),
            ResolvedBuffer::Imported(ext) => (ext.id, ext.generation),
            ResolvedBuffer::Culled => panic!("Accessed culled RgBufferId({})", id.0),
        }
    }

    pub fn buf_binding_key(&self, id: RgBufferId) -> PhysicalBindingKey {
        let (pid, generation) = self.buffer_physical_id(id);
        PhysicalBindingKey::buffer(pid, generation)
    }
}

/// Execution context passed to each live RenderGraph pass closure.
pub struct RgPassContext<'a, 'b> {
    pub device: &'b wgpu::Device,
    pub queue: &'b wgpu::Queue,
    pub encoder: &'b mut wgpu::CommandEncoder,
    pub bind_cache: &'b mut BindGroupCache,
    pub blackboard: &'b RgBlackboard,
    pub resources: RgPassResources<'a, 'b>,
}

/// Summary returned after `RenderGraphBuilder::execute`.
#[derive(Clone, Debug)]
pub struct ExecutionResult {
    pub graph_stats: GraphStats,
    pub pool_stats: TransientPoolStats,
    pub compiled: CompiledGraph,
}

const DEFAULT_IDLE_EVICT_FRAMES: u64 = 60;

pub(crate) fn execute_graph<'a>(
    mut builder: RenderGraphBuilder<'a>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    pool: &mut TransientResourcePool,
    bind_cache: &mut BindGroupCache,
    extracted: &mut ExtractedTargets,
) -> ExecutionResult {
    let compiled = compile_graph(&builder);
    pool.begin_frame();
    bind_cache.begin_frame(pool.frame_index());

    // 0. Reserve any pooled textures re-imported via `ExternalTexture::Retained` before acquiring transients
    for node in &builder.textures {
        if let TextureNode::Imported {
            external: ExternalTexture::Retained { retained, .. },
            ..
        } = node
        {
            pool.reserve_imported_texture(retained.id);
        }
    }

    // 1. Resolve/allocate physical transient textures & buffers for surviving passes only
    let mut resolved_textures: Vec<ResolvedTexture<'a>> =
        Vec::with_capacity(builder.textures.len());
    for (idx, node) in builder.textures.into_iter().enumerate() {
        let ct = &compiled.textures[idx];
        match node {
            TextureNode::Imported { external, .. } => {
                resolved_textures.push(ResolvedTexture::Imported(external));
            }
            TextureNode::Transient(desc) => {
                if let Some(lifetime) = ct.lifetime {
                    let retained =
                        pool.acquire_texture(device, &desc, ct.required_usage, lifetime);
                    resolved_textures.push(ResolvedTexture::Transient(retained));
                } else {
                    resolved_textures.push(ResolvedTexture::Culled);
                }
            }
        }
    }

    let mut resolved_buffers: Vec<ResolvedBuffer<'a>> = Vec::with_capacity(builder.buffers.len());
    for (idx, node) in builder.buffers.into_iter().enumerate() {
        let cb = &compiled.buffers[idx];
        match node {
            BufferNode::Imported(ext) => {
                resolved_buffers.push(ResolvedBuffer::Imported(ext));
            }
            BufferNode::Transient(desc) => {
                if let Some(lifetime) = cb.lifetime {
                    let retained =
                        pool.acquire_buffer(device, &desc, cb.required_usage, lifetime);
                    resolved_buffers.push(ResolvedBuffer::Transient(retained));
                } else {
                    resolved_buffers.push(ResolvedBuffer::Culled);
                }
            }
        }
    }

    // 2. Execute live passes in topological order with GPU debug markers
    for &p_idx in &compiled.exec_order {
        let pass = &mut builder.passes[p_idx];
        let name = pass.name;
        if let Some(exec_fn) = pass.execute.take() {
            encoder.push_debug_group(name);
            let mut ctx = RgPassContext {
                device,
                queue,
                encoder,
                bind_cache,
                blackboard: &builder.blackboard,
                resources: RgPassResources {
                    textures: &resolved_textures,
                    buffers: &resolved_buffers,
                },
            };
            exec_fn(&mut ctx);
            encoder.pop_debug_group();
        }
    }

    // 3. Populate post-frame extracted textures
    for (tid, slot) in builder.extractions {
        if let Some(ResolvedTexture::Transient(retained)) = resolved_textures.get(tid.0 as usize) {
            extracted.insert(slot, retained.clone());
        } else if let Some(ResolvedTexture::Imported(ExternalTexture::Retained { retained, .. })) =
            resolved_textures.get(tid.0 as usize)
        {
            extracted.insert(slot, (*retained).clone());
        }
    }

    // 4. LRU eviction of idle pooled resources & stale bind groups
    pool.end_frame_evict(DEFAULT_IDLE_EVICT_FRAMES);
    bind_cache.evict_stale(DEFAULT_IDLE_EVICT_FRAMES);

    let graph_stats = compiled.stats.clone();
    let pool_stats = pool.last_stats();

    ExecutionResult {
        graph_stats,
        pool_stats,
        compiled,
    }
}
