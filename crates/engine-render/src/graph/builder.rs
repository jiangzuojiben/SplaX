use crate::graph::blackboard::RgBlackboard;
use crate::graph::compile::{CompiledGraph, compile_graph};
use crate::graph::execute::{ExecutionResult, RgPassContext, execute_graph};
use crate::graph::handle::{
    ExtractionSlot, PhysicalId, RgBufferDesc, RgBufferId, RgBufferUse, RgPassFlags, RgPassId,
    RgTextureDesc, RgTextureId, RgTextureUse,
};
use crate::graph::pool::{ExtractedTargets, RetainedTexture, TransientResourcePool};
use crate::graph::bind_cache::BindGroupCache;

/// An externally owned texture imported into the RenderGraph for a single frame.
pub enum ExternalTexture<'a> {
    /// Borrowed view only (e.g. swapchain surface view or `EditorViewport.view`).
    ViewOnly {
        view: &'a wgpu::TextureView,
        id: PhysicalId,
        generation: u64,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    },
    /// Retained texture with both `wgpu::Texture` and `wgpu::TextureView` (supports `COPY_SRC`/`COPY_DST`).
    Retained {
        retained: &'a RetainedTexture,
        generation: u64,
    },
}

impl<'a> ExternalTexture<'a> {
    pub fn view_only(
        view: &'a wgpu::TextureView,
        id: PhysicalId,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self::ViewOnly {
            view,
            id,
            generation: 0,
            width,
            height,
            format,
        }
    }

    pub fn retained(retained: &'a RetainedTexture) -> Self {
        Self::Retained {
            retained,
            generation: 0,
        }
    }

    pub fn with_generation(mut self, generation: u64) -> Self {
        match &mut self {
            Self::ViewOnly { generation: g, .. } | Self::Retained { generation: g, .. } => {
                *g = generation;
            }
        }
        self
    }

    pub fn view(&self) -> &'a wgpu::TextureView {
        match self {
            Self::ViewOnly { view, .. } => view,
            Self::Retained { retained, .. } => retained.view.as_ref(),
        }
    }

    pub fn texture(&self) -> Option<&'a wgpu::Texture> {
        match self {
            Self::ViewOnly { .. } => None,
            Self::Retained { retained, .. } => Some(retained.texture.as_ref()),
        }
    }

    pub fn physical_id(&self) -> PhysicalId {
        match self {
            Self::ViewOnly { id, .. } => *id,
            Self::Retained { retained, .. } => retained.id,
        }
    }

    pub fn generation(&self) -> u64 {
        match self {
            Self::ViewOnly { generation, .. } | Self::Retained { generation, .. } => *generation,
        }
    }

    pub fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::ViewOnly { width, height, .. } => (*width, *height),
            Self::Retained { retained, .. } => (retained.width, retained.height),
        }
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        match self {
            Self::ViewOnly { format, .. } => *format,
            Self::Retained { retained, .. } => retained.format,
        }
    }
}

pub(crate) struct ExternalBuffer<'a> {
    #[allow(dead_code)]
    pub label: &'static str,
    pub buffer: &'a wgpu::Buffer,
    pub id: PhysicalId,
    pub generation: u64,
}

pub(crate) enum TextureNode<'a> {
    Transient(RgTextureDesc),
    Imported {
        #[allow(dead_code)]
        label: &'static str,
        external: ExternalTexture<'a>,
    },
}

pub(crate) enum BufferNode<'a> {
    Transient(RgBufferDesc),
    Imported(ExternalBuffer<'a>),
}

pub(crate) struct PassTextureAccess {
    pub id: RgTextureId,
    pub usage: RgTextureUse,
}

pub(crate) struct PassBufferAccess {
    pub id: RgBufferId,
    pub usage: RgBufferUse,
}

pub(crate) type PassExecFn<'a> = Box<dyn FnOnce(&mut RgPassContext<'a, '_>) + 'a>;

pub(crate) struct PassNode<'a> {
    pub name: &'static str,
    pub flags: RgPassFlags,
    pub tex_accesses: Vec<PassTextureAccess>,
    pub buf_accesses: Vec<PassBufferAccess>,
    pub explicit_deps: Vec<RgPassId>,
    pub execute: Option<PassExecFn<'a>>,
}

/// Declarative pass setup builder used inside `RenderGraphBuilder::add_pass`.
#[derive(Default)]
pub struct RgPassBuilder {
    pub(crate) tex_accesses: Vec<PassTextureAccess>,
    pub(crate) buf_accesses: Vec<PassBufferAccess>,
    pub(crate) explicit_deps: Vec<RgPassId>,
}

impl RgPassBuilder {
    pub fn use_tex(&mut self, id: RgTextureId, usage: RgTextureUse) -> &mut Self {
        self.tex_accesses.push(PassTextureAccess { id, usage });
        self
    }

    pub fn sample_tex(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::Sampled)
    }

    pub fn color_target(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::ColorAttachment)
    }

    pub fn color_target_blend(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::ColorAttachmentBlend)
    }

    pub fn depth_target(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::DepthStencilWrite)
    }

    pub fn depth_read(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::DepthStencilRead)
    }

    pub fn storage_tex_read(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::StorageRead)
    }

    pub fn storage_tex_write(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::StorageWrite)
    }

    pub fn copy_src_tex(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::CopySrc)
    }

    pub fn copy_dst_tex(&mut self, id: RgTextureId) -> &mut Self {
        self.use_tex(id, RgTextureUse::CopyDst)
    }

    pub fn use_buf(&mut self, id: RgBufferId, usage: RgBufferUse) -> &mut Self {
        self.buf_accesses.push(PassBufferAccess { id, usage });
        self
    }

    pub fn uniform_buf(&mut self, id: RgBufferId) -> &mut Self {
        self.use_buf(id, RgBufferUse::Uniform)
    }

    pub fn read_buf(&mut self, id: RgBufferId) -> &mut Self {
        self.use_buf(id, RgBufferUse::StorageRead)
    }

    pub fn write_buf(&mut self, id: RgBufferId) -> &mut Self {
        self.use_buf(id, RgBufferUse::StorageWrite)
    }

    pub fn read_write_buf(&mut self, id: RgBufferId) -> &mut Self {
        self.use_buf(id, RgBufferUse::StorageReadWrite)
    }

    pub fn indirect_buf(&mut self, id: RgBufferId) -> &mut Self {
        self.use_buf(id, RgBufferUse::Indirect)
    }

    pub fn copy_src_buf(&mut self, id: RgBufferId) -> &mut Self {
        self.use_buf(id, RgBufferUse::CopySrc)
    }

    pub fn copy_dst_buf(&mut self, id: RgBufferId) -> &mut Self {
        self.use_buf(id, RgBufferUse::CopyDst)
    }

    pub fn depends_on(&mut self, pass: RgPassId) -> &mut Self {
        self.explicit_deps.push(pass);
        self
    }
}

/// Per-frame declarative RenderGraph builder (modeled after UE 5.9 `FRDGBuilder`).
pub struct RenderGraphBuilder<'a> {
    pub(crate) textures: Vec<TextureNode<'a>>,
    pub(crate) buffers: Vec<BufferNode<'a>>,
    pub(crate) passes: Vec<PassNode<'a>>,
    pub(crate) extractions: Vec<(RgTextureId, ExtractionSlot)>,
    pub(crate) blackboard: RgBlackboard,
}

impl<'a> Default for RenderGraphBuilder<'a> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> RenderGraphBuilder<'a> {
    pub fn new() -> Self {
        Self {
            textures: Vec::new(),
            buffers: Vec::new(),
            passes: Vec::new(),
            extractions: Vec::new(),
            blackboard: RgBlackboard::new(),
        }
    }

    pub fn blackboard(&self) -> &RgBlackboard {
        &self.blackboard
    }

    pub fn blackboard_mut(&mut self) -> &mut RgBlackboard {
        &mut self.blackboard
    }

    pub fn create_texture(&mut self, desc: RgTextureDesc) -> RgTextureId {
        let id = RgTextureId(self.textures.len() as u32);
        self.textures.push(TextureNode::Transient(desc));
        id
    }

    pub fn import_texture(
        &mut self,
        label: &'static str,
        external: ExternalTexture<'a>,
    ) -> RgTextureId {
        let id = RgTextureId(self.textures.len() as u32);
        self.textures.push(TextureNode::Imported { label, external });
        id
    }

    pub fn create_buffer(&mut self, desc: RgBufferDesc) -> RgBufferId {
        let id = RgBufferId(self.buffers.len() as u32);
        self.buffers.push(BufferNode::Transient(desc));
        id
    }

    pub fn import_buffer(
        &mut self,
        label: &'static str,
        buffer: &'a wgpu::Buffer,
        id: PhysicalId,
        generation: u64,
    ) -> RgBufferId {
        let handle = RgBufferId(self.buffers.len() as u32);
        self.buffers.push(BufferNode::Imported(ExternalBuffer {
            label,
            buffer,
            id,
            generation,
        }));
        handle
    }

    /// Mark a virtual texture for post-frame retention under `slot`.
    /// This also marks producers of `tex` as cull roots and automatically ensures `COPY_SRC` usage.
    pub fn extract_texture(&mut self, tex: RgTextureId, slot: ExtractionSlot) {
        self.extractions.push((tex, slot));
    }

    /// Register a pass with declarative Setup (`setup`) and deferred Execute (`execute`) closures.
    pub fn add_pass<S, E>(
        &mut self,
        name: &'static str,
        flags: RgPassFlags,
        setup: S,
        execute: E,
    ) -> RgPassId
    where
        S: FnOnce(&mut RgPassBuilder),
        E: FnOnce(&mut RgPassContext<'a, '_>) + 'a,
    {
        let mut pb = RgPassBuilder::default();
        setup(&mut pb);
        let id = RgPassId(self.passes.len() as u32);
        self.passes.push(PassNode {
            name,
            flags,
            tex_accesses: pb.tex_accesses,
            buf_accesses: pb.buf_accesses,
            explicit_deps: pb.explicit_deps,
            execute: Some(Box::new(execute)),
        });
        id
    }

    /// Compile DAG dependencies, perform dead-pass culling, topological sort, usage unioning,
    /// and transient lifetime analysis without executing GPU commands (useful for tests & inspection).
    pub fn compile(&self) -> CompiledGraph {
        compile_graph(self)
    }

    /// Compile and execute all surviving passes into `encoder`, populating `extracted`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &mut TransientResourcePool,
        bind_cache: &mut BindGroupCache,
        extracted: &mut ExtractedTargets,
    ) -> ExecutionResult {
        execute_graph(self, device, queue, encoder, pool, bind_cache, extracted)
    }
}
