use bitflags::bitflags;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_PHYSICAL_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_LAYOUT_KEY: AtomicU64 = AtomicU64::new(1);

/// Opaque handle to a virtual texture inside a single `RenderGraphBuilder` frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RgTextureId(pub u32);

/// Opaque handle to a virtual buffer inside a single `RenderGraphBuilder` frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RgBufferId(pub u32);

/// Opaque handle to a pass registered on a `RenderGraphBuilder`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RgPassId(pub u32);

/// Stable identity for an underlying physical `wgpu::Texture`, `wgpu::Buffer`, or `wgpu::Sampler`.
/// Used as part of `BindGroupCache` keys so pooled/reused physical resources hit cache with zero churn.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PhysicalId(pub u64);

impl PhysicalId {
    pub fn next() -> Self {
        Self(NEXT_PHYSICAL_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Stable identity for a `wgpu::BindGroupLayout` used by `BindGroupCache`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LayoutKey(pub u64);

impl LayoutKey {
    pub fn next() -> Self {
        Self(NEXT_LAYOUT_KEY.fetch_add(1, Ordering::Relaxed))
    }
}

/// Descriptor for a transient virtual texture allocated by the RenderGraph.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RgTextureDesc {
    pub label: &'static str,
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub dimension: wgpu::TextureDimension,
    pub format: wgpu::TextureFormat,
    pub mip_count: u32,
    pub extra_usage: wgpu::TextureUsages,
}

impl RgTextureDesc {
    pub fn d2(label: &'static str, width: u32, height: u32, format: wgpu::TextureFormat) -> Self {
        Self {
            label,
            width: width.max(1),
            height: height.max(1),
            depth_or_layers: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            mip_count: 1,
            extra_usage: wgpu::TextureUsages::empty(),
        }
    }

    pub fn d3(
        label: &'static str,
        width: u32,
        height: u32,
        depth: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            label,
            width: width.max(1),
            height: height.max(1),
            depth_or_layers: depth.max(1),
            dimension: wgpu::TextureDimension::D3,
            format,
            mip_count: 1,
            extra_usage: wgpu::TextureUsages::empty(),
        }
    }

    pub fn with_mips(mut self, mip_count: u32) -> Self {
        self.mip_count = mip_count.max(1);
        self
    }

    pub fn with_layers(mut self, layers: u32) -> Self {
        self.depth_or_layers = layers.max(1);
        self
    }

    pub fn with_usage(mut self, usage: wgpu::TextureUsages) -> Self {
        self.extra_usage |= usage;
        self
    }
}

/// Descriptor for a transient virtual GPU buffer allocated by the RenderGraph.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RgBufferDesc {
    pub label: &'static str,
    pub size: u64,
    pub extra_usage: wgpu::BufferUsages,
}

impl RgBufferDesc {
    pub fn new(label: &'static str, size: u64) -> Self {
        Self {
            label,
            size: size.max(16),
            extra_usage: wgpu::BufferUsages::empty(),
        }
    }

    pub fn with_usage(mut self, usage: wgpu::BufferUsages) -> Self {
        self.extra_usage |= usage;
        self
    }
}

/// Logical read/write classification for DAG edge inference.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RgAccess {
    Read,
    Write,
    ReadWrite,
}

impl RgAccess {
    #[inline]
    pub fn is_read(self) -> bool {
        matches!(self, RgAccess::Read | RgAccess::ReadWrite)
    }

    #[inline]
    pub fn is_write(self) -> bool {
        matches!(self, RgAccess::Write | RgAccess::ReadWrite)
    }
}

/// How a pass accesses a virtual texture. Used for both DAG edge inference and `wgpu::TextureUsages` unioning.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RgTextureUse {
    Sampled,
    ColorAttachment,
    ColorAttachmentBlend,
    DepthStencilRead,
    DepthStencilWrite,
    StorageRead,
    StorageWrite,
    StorageReadWrite,
    CopySrc,
    CopyDst,
}

impl RgTextureUse {
    pub fn access(self) -> RgAccess {
        match self {
            Self::Sampled | Self::DepthStencilRead | Self::StorageRead | Self::CopySrc => {
                RgAccess::Read
            }
            Self::ColorAttachment | Self::DepthStencilWrite | Self::StorageWrite | Self::CopyDst => {
                RgAccess::Write
            }
            Self::ColorAttachmentBlend | Self::StorageReadWrite => RgAccess::ReadWrite,
        }
    }

    pub fn wgpu_usage(self) -> wgpu::TextureUsages {
        match self {
            Self::Sampled => wgpu::TextureUsages::TEXTURE_BINDING,
            Self::ColorAttachment
            | Self::ColorAttachmentBlend
            | Self::DepthStencilRead
            | Self::DepthStencilWrite => wgpu::TextureUsages::RENDER_ATTACHMENT,
            Self::StorageRead | Self::StorageWrite | Self::StorageReadWrite => {
                wgpu::TextureUsages::STORAGE_BINDING
            }
            Self::CopySrc => wgpu::TextureUsages::COPY_SRC,
            Self::CopyDst => wgpu::TextureUsages::COPY_DST,
        }
    }
}

/// How a pass accesses a virtual buffer. Used for both DAG edge inference and `wgpu::BufferUsages` unioning.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RgBufferUse {
    Uniform,
    StorageRead,
    StorageWrite,
    StorageReadWrite,
    Indirect,
    CopySrc,
    CopyDst,
}

impl RgBufferUse {
    pub fn access(self) -> RgAccess {
        match self {
            Self::Uniform | Self::StorageRead | Self::Indirect | Self::CopySrc => RgAccess::Read,
            Self::StorageWrite | Self::CopyDst => RgAccess::Write,
            Self::StorageReadWrite => RgAccess::ReadWrite,
        }
    }

    pub fn wgpu_usage(self) -> wgpu::BufferUsages {
        match self {
            Self::Uniform => wgpu::BufferUsages::UNIFORM,
            Self::StorageRead | Self::StorageWrite | Self::StorageReadWrite => {
                wgpu::BufferUsages::STORAGE
            }
            Self::Indirect => wgpu::BufferUsages::INDIRECT,
            Self::CopySrc => wgpu::BufferUsages::COPY_SRC,
            Self::CopyDst => wgpu::BufferUsages::COPY_DST,
        }
    }
}

bitflags! {
    /// Pass scheduling flags (modeled after UE 5.9 `ERDGPassFlags`).
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct RgPassFlags: u32 {
        const NONE       = 0;
        /// Prevents dead-pass culling even when no imported/extracted resource depends on this pass
        /// (e.g., side-effect compute passes, MPM physics, or explicit readback copies).
        const NEVER_CULL = 1 << 0;
    }
}

/// Named retention slot for post-frame extracted textures (e.g. G-Buffer picking, PNG export, temporal history).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExtractionSlot {
    Color,
    NormalKind,
    DepthRamp,
    EntityId,
    GBufAlbedo,
    GBufNormal,
    GBufDepth,
    GBufPbr,
    GBufMatKind,
    GBufInstance,
    GBufVelocity,
    SceneHdr,
    SurfelRadianceVolume,
    Custom(u32),
}
