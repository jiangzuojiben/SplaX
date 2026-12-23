//! Multi-viewport ownership model (`ViewportId` + `ViewportRenderState`).
//!
//! Isolates all per-viewport GPU/CPU state (transient pools, bind-group caches, TAA/FSR2 and
//! Painterly 4.0 history pairs, half-res RT shadow / MegaLights / RT Glossy targets, per-view
//! Auto-Exposure, RT5 picking extractions, and debug-resolve uniforms) from device-shared
//! pipelines and world-shared acceleration/GI/simulation structures.

use crate::dynamic_textures::normalize_slot_name;
use crate::graph::{
    BindGroupCache, ExtractedTargets, GraphStats, PhysicalId, TransientPoolStats,
    TransientResourcePool,
};
use crate::lighting::LightingUniform;
use crate::megalights::MegaLightsViewTargets;
use crate::postfx::FinalCompositeUniform;
use crate::rt_glossy::RtGlossyViewTargets;
use crate::settings::{DebugCompareMode, DebugView, UpscalerMode};
use crate::shadow_bvh::ShadowViewTargets;
use crate::targets::VirtualTargets;
use engine_core::camera::CameraUniform;
use engine_render_config::render_settings::StyleUniform;
use wgpu::util::DeviceExt;

/// Number of idle world frames before a non-primary `ViewportRenderState` is automatically evicted.
pub const VIEWPORT_IDLE_EVICT_FRAMES: u64 = 120;

/// Stable logical identifier for an independent viewport rendered by `SplatRenderer`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ViewportId {
    /// Default primary viewport (shipping players, CLI, tests, and Studio's `Scene` tab).
    Primary,
    /// Studio's dedicated `RunTime` (Game) viewport.
    Runtime,
    /// Named in-world RTT `CameraComp` slot (canonicalized FNV-1a 64-bit hash).
    SubCamera(u64),
    /// Caller-defined viewport slot (e.g. split-screen player N or custom preview).
    Custom(u64),
}

impl ViewportId {
    /// Derive a stable `ViewportId::SubCamera` from a `DynamicTexturePool` slot name,
    /// applying the exact same `dyn://` prefix stripping and whitespace trimming.
    pub fn sub_camera(slot: &str) -> Self {
        let canonical = normalize_slot_name(slot);
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in canonical.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        Self::SubCamera(h)
    }
}

/// Controls which transient RenderGraph textures are retained in a viewport's `ExtractedTargets`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExtractPolicy {
    /// Retain nothing (lowest overhead for non-picking, non-recording secondary/RTT views).
    None,
    /// Retain only G-Buffer targets (RT0..RT5) needed for O(1) GPU picking & retained debug resolve.
    PickingOnly,
    /// Retain full G-Buffer + lighting/bloom/stylized targets needed for Debug Sheets & live capture.
    FullDebugAndCapture,
}

impl ExtractPolicy {
    #[inline]
    pub fn extract_gbuffer(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub fn extract_debug_sheets(self) -> bool {
        matches!(self, Self::FullDebugAndCapture)
    }
}

/// Per-viewport render descriptor passed to `SplatRenderer::encode_viewport_frame`.
pub struct ViewportRenderDesc<'a> {
    pub id: ViewportId,
    pub output_view: &'a wgpu::TextureView,
    pub output_w: u32,
    pub output_h: u32,
    pub output_format: wgpu::TextureFormat,
    pub target_generation: u64,
    /// Exactly ONE viewport per world frame updates Option 2B World RC Clipmap & GI signatures.
    pub is_gi_anchor: bool,
    /// Whether this viewport uses shared `OcclusionHiZ` + `GpuClusterCuller`.
    pub allow_cluster_cull: bool,
    /// Whether project-level `.rgraph.ron` `CustomRenderHook` passes execute on this viewport.
    pub allow_custom_hooks: bool,
    /// Extraction retention policy for this viewport's isolated `ExtractedTargets`.
    pub extract_policy: ExtractPolicy,
    /// Whether to draw this viewport's UI overlay batch on top of `output_view`.
    pub render_ui_overlay: bool,
    /// Select the `Rgba8UnormSrgb` export resolve pipeline instead of `res.output_format`.
    pub use_export_pipeline: bool,
    /// Whether to collect GPU timestamp queries on this viewport (only ONE anchor view per frame).
    pub profile_gpu: bool,
    /// Scene epoch stamp stored with extracted RT5 picking data to detect scene/entity reuse.
    pub scene_epoch: u64,
}

/// Frozen world-level inputs prepared ONCE per frame before any viewport executes.
#[derive(Clone, Debug)]
pub struct WorldFrameSnapshot {
    pub world_frame_seq: u64,
    pub frame_idx: u64,
    pub dt: f32,
    pub elapsed_time: f32,
    pub dyn_changed: bool,
    pub has_anim_shadows: bool,
    pub bvh_rebuilt: bool,
    pub static_topology_changed: bool,
    pub shadow_casters_changed: bool,
    pub gi_dynamic_casters_changed: bool,
    /// Whether `DynamicVolumePool` has valid simulation output available for shading this frame.
    pub sim_output_available: bool,
    /// Ping slot holding the latest stepped `DynamicVolumePool` scalar volume.
    pub sim_read_ping: bool,
    /// True once the GI anchor viewport has published its updated Option 2B World RC state this frame.
    pub wrc_published: bool,
    pub wrc_published_ping: bool,
    pub wrc_published_bounds: [[f32; 4]; 4],
    pub wrc_published_origin: [[i32; 4]; 4],
    pub wrc_published_ready: bool,
    pub sc_published_bounds: [[f32; 4]; 2],
    pub sc_published_origin: [[i32; 4]; 2],
}

impl Default for WorldFrameSnapshot {
    fn default() -> Self {
        Self {
            world_frame_seq: 0,
            frame_idx: 0,
            dt: 1.0 / 60.0,
            elapsed_time: 0.0,
            dyn_changed: false,
            has_anim_shadows: false,
            bvh_rebuilt: false,
            static_topology_changed: false,
            shadow_casters_changed: false,
            gi_dynamic_casters_changed: false,
            sim_output_available: false,
            sim_read_ping: false,
            wrc_published: false,
            wrc_published_ping: false,
            wrc_published_bounds: [[0.0; 4]; 4],
            wrc_published_origin: [[0; 4]; 4],
            wrc_published_ready: false,
            sc_published_bounds: [[0.0; 4]; 2],
            sc_published_origin: [[0; 4]; 2],
        }
    }
}

/// Read-only diagnostic snapshot of a viewport's private render state (for tests & observability).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewportDiagnostics {
    pub virtual_size: (u32, u32),
    pub temporal_history_dims: Option<(u32, u32)>,
    pub temporal_history_gen: Option<u64>,
    pub temporal_history_valid: bool,
    pub painterly_history_dims: Option<(u32, u32)>,
    pub painterly_history_gen: Option<u64>,
    pub painterly_history_valid: bool,
    pub shadow_half_dims: (u32, u32),
    pub shadow_target_gen: u64,
    pub shadow_history_valid: bool,
    pub megalights_allocated: bool,
    pub rt_glossy_allocated: bool,
    pub extracted_gbuf_dims: Option<(u32, u32)>,
    pub extracted_scene_epoch: u64,
    pub last_used_world_frame: u64,
}

#[derive(Default, Clone)]
pub(crate) struct PendingUiBatch {
    pub vertices: Vec<engine_ui::UiQuadVertex>,
    pub indices: Vec<u32>,
}

#[derive(Copy, Clone)]
pub(crate) struct TemporalHistoryGpuRefs<'a> {
    pub prev_view: &'a wgpu::TextureView,
    pub prev_id: PhysicalId,
    pub next_view: &'a wgpu::TextureView,
    pub next_id: PhysicalId,
    pub prev_state_view: &'a wgpu::TextureView,
    pub prev_state_id: PhysicalId,
    pub next_state_view: &'a wgpu::TextureView,
    pub next_state_id: PhysicalId,
    pub width: u32,
    pub height: u32,
    pub tex_gen: u64,
}

pub(crate) struct TemporalHistoryPair {
    pub width: u32,
    pub height: u32,
    _tex: [wgpu::Texture; 2],
    view: [wgpu::TextureView; 2],
    id: [PhysicalId; 2],
    _state_tex: [wgpu::Texture; 2],
    state_view: [wgpu::TextureView; 2],
    state_id: [PhysicalId; 2],
    ping: usize,
    pub valid: bool,
    pub tex_gen: u64,
}

impl TemporalHistoryPair {
    pub const STATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

    pub fn create(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let make = |label: &str, format: wgpu::TextureFormat| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view, PhysicalId::next())
        };
        let (t0, v0, i0) = make("temporal_history_a", VirtualTargets::SCENE_HDR_FORMAT);
        let (t1, v1, i1) = make("temporal_history_b", VirtualTargets::SCENE_HDR_FORMAT);
        let (st0, sv0, si0) = make("temporal_state_a", Self::STATE_FORMAT);
        let (st1, sv1, si1) = make("temporal_state_b", Self::STATE_FORMAT);
        Self {
            width: width.max(1),
            height: height.max(1),
            _tex: [t0, t1],
            view: [v0, v1],
            id: [i0, i1],
            _state_tex: [st0, st1],
            state_view: [sv0, sv1],
            state_id: [si0, si1],
            ping: 0,
            valid: false,
            tex_gen: 1,
        }
    }

    pub fn gpu_refs(&self) -> TemporalHistoryGpuRefs<'_> {
        let prev = self.ping & 1;
        let next = prev ^ 1;
        TemporalHistoryGpuRefs {
            prev_view: &self.view[prev],
            prev_id: self.id[prev],
            next_view: &self.view[next],
            next_id: self.id[next],
            prev_state_view: &self.state_view[prev],
            prev_state_id: self.state_id[prev],
            next_state_view: &self.state_view[next],
            next_state_id: self.state_id[next],
            width: self.width,
            height: self.height,
            tex_gen: self.tex_gen,
        }
    }

    pub fn advance(&mut self) {
        self.ping ^= 1;
        self.valid = true;
    }

    pub fn reset(&mut self) {
        self.ping = 0;
        self.valid = false;
        self.tex_gen = self.tex_gen.wrapping_add(1).max(1);
    }
}

#[derive(Copy, Clone)]
pub(crate) struct PainterlyHistoryGpuRefs<'a> {
    pub prev_color_view: &'a wgpu::TextureView,
    pub prev_color_id: PhysicalId,
    pub prev_height_view: &'a wgpu::TextureView,
    pub prev_height_id: PhysicalId,
    pub next_color_view: &'a wgpu::TextureView,
    pub next_color_id: PhysicalId,
    pub next_height_view: &'a wgpu::TextureView,
    pub next_height_id: PhysicalId,
    pub width: u32,
    pub height: u32,
    pub tex_gen: u64,
}

pub(crate) struct PainterlyHistoryPair {
    pub width: u32,
    pub height: u32,
    _color_tex: [wgpu::Texture; 2],
    color_view: [wgpu::TextureView; 2],
    color_id: [PhysicalId; 2],
    _height_tex: [wgpu::Texture; 2],
    height_view: [wgpu::TextureView; 2],
    height_id: [PhysicalId; 2],
    ping: usize,
    pub valid: bool,
    pub tex_gen: u64,
}

impl PainterlyHistoryPair {
    pub fn create(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let make = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: VirtualTargets::SCENE_HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view, PhysicalId::next())
        };
        let (c0, cv0, ci0) = make("painterly_hist_color_a");
        let (c1, cv1, ci1) = make("painterly_hist_color_b");
        let (h0, hv0, hi0) = make("painterly_hist_height_a");
        let (h1, hv1, hi1) = make("painterly_hist_height_b");
        Self {
            width: width.max(1),
            height: height.max(1),
            _color_tex: [c0, c1],
            color_view: [cv0, cv1],
            color_id: [ci0, ci1],
            _height_tex: [h0, h1],
            height_view: [hv0, hv1],
            height_id: [hi0, hi1],
            ping: 0,
            valid: false,
            tex_gen: 1,
        }
    }

    pub fn gpu_refs(&self) -> PainterlyHistoryGpuRefs<'_> {
        let prev = self.ping & 1;
        let next = prev ^ 1;
        PainterlyHistoryGpuRefs {
            prev_color_view: &self.color_view[prev],
            prev_color_id: self.color_id[prev],
            prev_height_view: &self.height_view[prev],
            prev_height_id: self.height_id[prev],
            next_color_view: &self.color_view[next],
            next_color_id: self.color_id[next],
            next_height_view: &self.height_view[next],
            next_height_id: self.height_id[next],
            width: self.width,
            height: self.height,
            tex_gen: self.tex_gen,
        }
    }

    pub fn advance(&mut self) {
        self.ping ^= 1;
        self.valid = true;
    }

    pub fn reset(&mut self) {
        self.ping = 0;
        self.valid = false;
        self.tex_gen = self.tex_gen.wrapping_add(1).max(1);
    }
}

/// Self-contained per-viewport render state (Tier 3 ownership).
pub(crate) struct ViewportRenderState {
    pub rg_pool: TransientResourcePool,
    pub bind_cache: BindGroupCache,
    pub virtual_w: u32,
    pub virtual_h: u32,

    pub temporal_history: Option<TemporalHistoryPair>,
    pub painterly_history: Option<PainterlyHistoryPair>,
    pub temporal_frame_idx: u32,
    pub prev_upscaler_mode: UpscalerMode,
    pub prev_render_dims: (u32, u32),
    pub prev_cam_eye: glam::Vec3,
    pub prev_cam_forward: glam::Vec3,
    pub prev_jitter_px: [f32; 2],
    pub has_prev_frame: bool,
    pub prev_view_proj: glam::Mat4,
    pub prev_frame_time: f32,

    pub shadow_view: ShadowViewTargets,
    pub megalights_view: Option<MegaLightsViewTargets>,
    pub rt_glossy_view: Option<RtGlossyViewTargets>,

    pub exposure_state_buf: wgpu::Buffer,
    pub exposure_state_pid: PhysicalId,
    pub exposure_needs_reset: bool,

    pub extracted: ExtractedTargets,
    pub extracted_scene_epoch: u64,
    pub extracted_entity_ids: Vec<u64>,

    pub output_pid: PhysicalId,
    pub last_graph_stats: GraphStats,
    pub last_pool_stats: TransientPoolStats,
    pub last_camera_uniform: Option<CameraUniform>,
    pub last_style_uniform: Option<StyleUniform>,
    pub last_style_final_uniform: Option<StyleUniform>,
    pub last_lighting_uniform: Option<LightingUniform>,
    pub last_composite_uniform: Option<FinalCompositeUniform>,
    pub last_visible_estimate: u32,
    pub last_debug_view: DebugView,
    pub last_compare_mode: DebugCompareMode,
    pub last_bloom_active: bool,
    pub pending_ui: PendingUiBatch,
    pub last_used_world_frame: u64,
}

impl ViewportRenderState {
    pub fn new(
        device: &wgpu::Device,
        virtual_w: u32,
        virtual_h: u32,
        world_frame_seq: u64,
    ) -> Self {
        let exposure_init: [f32; 4] = [1.0, 1.0, 0.18, 0.0];
        let exposure_state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("viewport_exposure_state_storage"),
            contents: bytemuck::cast_slice(&exposure_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            rg_pool: TransientResourcePool::new(),
            bind_cache: BindGroupCache::new(),
            virtual_w: virtual_w.max(32),
            virtual_h: virtual_h.max(32),
            temporal_history: None,
            painterly_history: None,
            temporal_frame_idx: 0,
            prev_upscaler_mode: UpscalerMode::Off,
            prev_render_dims: (virtual_w.max(32), virtual_h.max(32)),
            prev_cam_eye: glam::Vec3::ZERO,
            prev_cam_forward: glam::Vec3::NEG_Z,
            prev_jitter_px: [0.0, 0.0],
            has_prev_frame: false,
            prev_view_proj: glam::Mat4::IDENTITY,
            prev_frame_time: 0.0,
            shadow_view: ShadowViewTargets::new(device),
            megalights_view: None,
            rt_glossy_view: None,
            exposure_state_buf,
            exposure_state_pid: PhysicalId::next(),
            exposure_needs_reset: true,
            extracted: ExtractedTargets::default(),
            extracted_scene_epoch: 0,
            extracted_entity_ids: Vec::new(),
            output_pid: PhysicalId::next(),
            last_graph_stats: GraphStats::default(),
            last_pool_stats: TransientPoolStats::default(),
            last_camera_uniform: None,
            last_style_uniform: None,
            last_style_final_uniform: None,
            last_lighting_uniform: None,
            last_composite_uniform: None,
            last_visible_estimate: 0,
            last_debug_view: DebugView::Final,
            last_compare_mode: DebugCompareMode::Single,
            last_bloom_active: false,
            pending_ui: PendingUiBatch::default(),
            last_used_world_frame: world_frame_seq,
        }
    }

    pub fn ensure_virtual_size(&mut self, win_w: u32, win_h: u32, pixel_scale: u32) {
        let vw = (win_w / pixel_scale.max(1)).max(32);
        let vh = (win_h / pixel_scale.max(1)).max(32);
        if (self.virtual_w, self.virtual_h) != (vw, vh) {
            self.reset_painterly_history();
            self.reset_temporal_history();
            self.bind_cache.clear();
        }
        self.virtual_w = vw;
        self.virtual_h = vh;
    }

    pub fn reset_temporal_history(&mut self) {
        if let Some(ref mut h) = self.temporal_history {
            h.reset();
        }
        self.has_prev_frame = false;
        self.prev_jitter_px = [0.0, 0.0];
        self.shadow_view.invalidate_history();
        if let Some(ref mut ml) = self.megalights_view {
            ml.invalidate_history();
        }
        if let Some(ref mut rtg) = self.rt_glossy_view {
            rtg.invalidate_history();
        }
    }

    pub fn reset_painterly_history(&mut self) {
        if let Some(ref mut p) = self.painterly_history {
            p.reset();
        }
    }

    pub fn reset_all_histories(&mut self) {
        self.reset_temporal_history();
        self.reset_painterly_history();
        self.exposure_needs_reset = true;
    }

    pub fn ensure_megalights_targets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> &mut MegaLightsViewTargets {
        self.megalights_view
            .get_or_insert_with(|| MegaLightsViewTargets::new(device, queue))
    }

    pub fn ensure_rt_glossy_targets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> &mut RtGlossyViewTargets {
        self.rt_glossy_view
            .get_or_insert_with(|| RtGlossyViewTargets::new(device, queue))
    }

    pub fn diagnostics(&self) -> ViewportDiagnostics {
        use crate::graph::ExtractionSlot;
        ViewportDiagnostics {
            virtual_size: (self.virtual_w, self.virtual_h),
            temporal_history_dims: self.temporal_history.as_ref().map(|h| (h.width, h.height)),
            temporal_history_gen: self.temporal_history.as_ref().map(|h| h.tex_gen),
            temporal_history_valid: self.temporal_history.as_ref().is_some_and(|h| h.valid),
            painterly_history_dims: self.painterly_history.as_ref().map(|p| (p.width, p.height)),
            painterly_history_gen: self.painterly_history.as_ref().map(|p| p.tex_gen),
            painterly_history_valid: self.painterly_history.as_ref().is_some_and(|p| p.valid),
            shadow_half_dims: (self.shadow_view.half_w, self.shadow_view.half_h),
            shadow_target_gen: self.shadow_view.target_gen,
            shadow_history_valid: self.shadow_view.history_valid,
            megalights_allocated: self.megalights_view.is_some(),
            rt_glossy_allocated: self.rt_glossy_view.is_some(),
            extracted_gbuf_dims: self
                .extracted
                .get(ExtractionSlot::GBufInstance)
                .map(|t| (t.width, t.height)),
            extracted_scene_epoch: self.extracted_scene_epoch,
            last_used_world_frame: self.last_used_world_frame,
        }
    }
}
