use crate::audio::{
    apply_manifest_audio_config, apply_script_audio_actions, dispatch_gameplay_cue_audio,
    step_play_audio_tick, sync_audio_bank_for_play, sync_luau_audio_telemetry,
};
use crate::gameplay::{
    CharMoveHold, bake_auto_nav_grids, rebuild_play_nav_for_dirty_static_entities,
    rebuild_play_nav_region, refresh_play_nav_chemistry_costs, step_play_gameplay_tick,
};
use crate::ipc::PendingRpc;
use crate::mpm_builder::{MpmSceneMeta, rebuild_mpm_from_world_with_assets, world_has_mpm};
use crate::native_plugins::NativePluginHost;
use crate::schedule::EngineSchedule;
use engine_anim::{
    AnimNotifyKind, AnimPlayerComp, BoneSocketComp, SkeletonComp,
    skeleton::{extract_world_quat, quat_to_euler_deg},
};
use engine_assets::asset_server::AssetServer;
use engine_assets::codecs::{
    AssetExportOptions, AssetFileStats, AssetFormat, AssetImportOptions, GltfExportMode,
    export_splats_to_path, vox_codec,
};
use engine_assets::hot_reload::SceneHotReloader;
use engine_assets::spxg_v2::{
    SPXG_V2_FLAG_BOUNDARY_ORDERED, SPXG_V2_FLAG_HAS_GSTEX, SPXG_V2_FLAG_HAS_PBR_SIDEBAND,
    SPXG_V2_FLAG_KD_SPLIT, SPXG_V2_FLAG_OCT12_NORMALS, SpxgV2OpenMode, SpxgV2Streamer,
    is_spxg_v2_bytes,
};
use engine_audio::{
    AudioBackendKind, AudioDriverMode, AudioEngine, AudioTransform3D, VoiceSpatialParams,
    measure_energy, render_waveform_spectrum_rgba8, write_wav_file,
};
use engine_chemistry::{
    ChemistryEventKind, ElementKind, EnvironmentFieldComp, render_heatmap_rgba8,
    step_environment_field, texture::pack_chemistry_rgba32f_into,
};
use engine_command::bus::{CommandBus, EngineState, PresetLoaderFn};
use engine_command::command::{CommandReceipt, CommandSource, EngineCommand, EngineQuery};
use engine_core::camera::OrbitCamera;
use engine_core::clock::FixedTimestep;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_core::input::InputState;
use engine_render_config::render_settings::RenderSettings;
use engine_destruct::{BlastResult, DestructibleVoxelComp};
use engine_ecs::components::{
    CsgGroupComp, DirectionalLightComp, EffectiveActive, EntityId, GlobalTransform, MpmBodyComp,
    MpmMaterialKind, Name, Parent, SplatAssetRefComp, Transform,
};
use engine_ecs::plugin::{EngineHookRegistry, PluginRegistry, Resources};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_gameplay::{
    CharacterControllerComp, NavAgentComp, NavGridComp, NavGoal, TriggerVolumeComp,
};
use engine_gas::{
    AbilitySystemComp, GameplayCueEvent, GameplayCueOp, GameplayEffectDef, GameplayEvent,
    GameplayTag,
};
use engine_gpu::chemistry_surface::{
    ChemSplatMetaGpu, GpuChemistrySurface, MAX_GPU_CHEM_MODELS,
};
use engine_gpu::ocean_fft::GpuOceanFft;
use engine_gpu::skinning::{GpuSplatSkinner, SkinnedEntitySlice, SplatSkinWeightGpu};
use engine_gpu::splat_pool::{
    GpuInstance, GpuSplatPool, GstexInstanceMetaGpu, GstexMaterialLayer, INSTANCE_FLAG_ACTIVE,
    INSTANCE_FLAG_HAS_GSTEX, INSTANCE_FLAG_HAS_PBR_SIDEBAND, INSTANCE_FLAG_MAT_OVERRIDE,
    INSTANCE_FLAG_NO_GI, INSTANCE_FLAG_NO_SHADOW, INSTANCE_FLAG_OCT12_NORMALS,
    INSTANCE_FLAG_PER_SPLAT_MAT, INSTANCE_FLAG_VOLUMETRIC_MEDIA,
    PbrInstanceMetaGpu, SplatGstexUvGpu,
};
use engine_gpu::terrain_clipmap::GpuTerrainClipmap;
use engine_gpu::terrain_field::GpuTerrainField;
use engine_gpu::terrain_trails::{
    GpuTerrainTrails, MAX_GPU_TRAIL_TERRAINS, TrailContactGpu, TrailSplatMetaGpu,
    TrailTerrainTransformGpu,
};
use engine_gpu::semantic_motion::GpuSemanticMotion;
use engine_gpu::vfx_gpu::GpuVfxSim;
use engine_gpu::water_splats::GpuWaterSplats;
use engine_gpu::wind_field::{GpuWindField, WindMotorGpu, WindObstacleGpu};
use engine_gpu::wind_foliage::GpuWindFoliage;
use engine_pcg::PcgWorldComp;
use engine_physics_mpm::builder::{SdfColliderGpu, extract_mpm_terrain_field};
use engine_physics_mpm::solver::MpmSolver;
use engine_render::observability::{render_diagnostic_passes, render_turnaround_contact_sheet};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::DebugView;
use engine_scene::collision::build_gameplay_collision_world;
use engine_scene::scene_doc::{
    ChemistrySurfaceBinding, SceneDoc, SkinnedSplatBinding, TerrainTrailBinding,
    apply_entity_paint_layer_in_place, apply_pixel_material_to_external_splat,
    assemble_scene_instances, build_entity_gpu_instance_with_mat, build_entity_material_gpu,
    collect_scene_lighting_input, collect_world_export_splats, compute_instances_world_bounds,
    hydrate_world_destructibles, resolve_active_directional_light,
    resolve_effective_render_settings, resolve_entity_destruct_bricks,
    resolve_entity_local_asset, resolve_entity_terrain_chunks,
    resolve_entity_unpainted_local_asset, resolve_picked_entity, resolve_primary_camera,
    world_from_external_splat_file,
};
use engine_scene::spatial::{
    EntityExcludeFilter, RaycastHit, compute_entity_subtree_world_aabb,
    query_splats_aabb_instanced, raycast_world_with_assets, raycast_world_with_assets_filter,
};
use crate::script_shim::{LuauRuntime, ScriptLogLevel, ScriptStepOutput};
use engine_splat::baker::{DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES};
use engine_splat::paint::{
    BuiltInStamp, MAX_PAINT_PALETTE, PaintBlendMode, PaintDab, PaintOp, PaintStrokeStyle,
    SplatPaintLayerComp, apply_single_dab_incremental_with_offset,
};
use engine_splat::sdf::{CsgOp, SdfShape, bounds_with_modifiers};
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeComp, SpriteExtrudeProfile};
use engine_splat::types::{
    FootprintShape, INSTANCE_FLAG_TINT_OVERRIDE, SplatGpu, unpack_kind_footprint_mat,
    unpack_rgb_ramp,
};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::{TerrainComp, TerrainTrailContact, TrailChannel};
use engine_vfs::{AudioCueRoute, ProjectContext, Vfs};
use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Bridges `engine_vfs::Vfs` (both `DirVfs` and `SplaxPakVfs`) into `engine_assets::AssetByteSource`
/// so external `.glb`/`.gltf`/`.obj`/`.vox`/`.ply`/`.spz`/`.cvol` assets load seamlessly inside `.splaxpak` and WebGPU!
pub(crate) struct VfsAssetByteSource(pub Arc<dyn Vfs>);

impl engine_assets::asset_server::AssetByteSource for VfsAssetByteSource {
    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        self.0.read_res_bytes(uri)
    }

    fn exists(&self, uri: &str) -> bool {
        self.0.exists_res(uri)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EngineMode {
    Edit,
    Play { paused: bool },
}

impl EngineMode {
    pub fn label(self) -> &'static str {
        match self {
            EngineMode::Edit => "EDIT",
            EngineMode::Play { paused: false } => "PLAY",
            EngineMode::Play { paused: true } => "PAUSED",
        }
    }

    pub fn is_playing(self) -> bool {
        matches!(self, EngineMode::Play { .. })
    }
}

/// Per-unique-source live `SPXG v2` coarse-first background streamer state owned by `EngineHost`.
/// When multiple entities reference the same `.spxg2` source, a single `ActiveSpxgV2Stream`
/// streams physical geometry ONCE into `GpuSplatPool` and fans out lightweight `SplatClusterGpu`
/// descriptors across all `instance_refs`.
struct ActiveSpxgV2Stream {
    instance_refs: Vec<engine_gpu::splat_pool::InstancedSourceRef>,
    inv_models: Vec<Mat4>,
    streamer: SpxgV2Streamer,
    chunk_to_gpu_cluster: Vec<u32>,
    boundary_ordered: bool,
    completed: bool,
}

/// Runtime telemetry for active `SPXG v2` coarse-first startup streaming (exposed in `render.stats`).
#[derive(Clone, Debug, Default)]
pub struct SpxgStreamRuntimeStats {
    pub active: bool,
    pub instanced_geometry: bool,
    /// Number of unique physical SPXG v2 source streams.
    pub stream_count: usize,
    /// Number of logical entity references across all SPXG v2 streams.
    pub logical_stream_references: usize,
    pub ttff_ms: f32,
    pub ttff_open_ms: f32,
    pub ttff_upload_ms: f32,
    pub total_stream_ms: f32,
    /// Physical coarse splats resident in `rest_splats_buf` (deduplicated when instanced).
    pub coarse_splats: u32,
    /// Logical coarse splats summed across all referencing instances.
    pub logical_coarse_splats: u32,
    /// Physical splats currently resident in `rest_splats_buf` (deduplicated when instanced).
    pub resident_splats: u32,
    /// Logical splats currently resident summed across all referencing instances.
    pub logical_resident_splats: u32,
    /// Physical total splats across unique sources (all LODs).
    pub total_splats: u32,
    /// Logical total splats across all referencing instances (all LODs).
    pub logical_total_splats: u32,
    /// Logical leaf splats summed across all referencing instances (matches offline `scene validate` budget).
    pub leaf_splats: u32,
    /// Physical unique leaf splats across unique sources.
    pub physical_leaf_splats: u32,
    /// Physical resident chunks across unique sources.
    pub resident_chunks: u32,
    /// Logical resident chunks across all referencing instances.
    pub logical_resident_chunks: u32,
    /// Physical total chunks across unique sources.
    pub total_chunks: u32,
    /// Logical total chunks across all referencing instances.
    pub logical_total_chunks: u32,
    pub subdivided_parents: u32,
    /// Physical unique geometry bytes currently resident in `rest_splats_buf`.
    pub unique_geometry_bytes: u64,
    /// Physical coarse root splat bytes resident at TTFF.
    pub coarse_resident_bytes: u64,
    /// Number of small SPXG v2 sources (`<= 2048` leaf splats) opened in deferred direct-leaf mode.
    pub deferred_small_sources: usize,
    /// Number of small SPXG v2 sources (`<= 2048` leaf splats) opened in immediate direct-leaf mode.
    pub direct_leaf_sources: usize,
    pub complete: bool,
}

pub use engine_render::{ExtractPolicy, ViewportId};

/// Selects which viewport drives world-level camera-anchored producers (terrain clipmap ring
/// center, ocean FFT LOD, and Option 2B World RC Clipmap anchor) in a multi-viewport frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AnchorViewportPolicy {
    /// Anchor to `ViewportId::Primary` (`editor_camera()`), used in Edit mode or Scene-only view.
    Primary,
    /// Anchor to `ViewportId::Runtime` (`play_camera()`), used in Play mode or RunTime-only view.
    Runtime,
}

/// Active multi-viewport world frame returned by `EngineHost::begin_render_frame` and
/// finalized by `EngineHost::end_render_frame`.
pub struct WorldRenderFrame {
    pub eff_settings: RenderSettings,
    pub world_snap: engine_render::WorldFrameSnapshot,
    pub anchor_camera: OrbitCamera,
    pub anchor_id: engine_render::ViewportId,
    pub start_instant: engine_core::time::Instant,
}

/// Per-viewport render request passed to `EngineHost::encode_viewport_render`.
pub struct ViewportRenderRequest<'a> {
    pub id: engine_render::ViewportId,
    pub output_view: &'a wgpu::TextureView,
    pub output_w: u32,
    pub output_h: u32,
    pub output_format: wgpu::TextureFormat,
    pub target_generation: u64,
    pub camera: OrbitCamera,
    pub is_gi_anchor: bool,
    pub allow_cluster_cull: bool,
    pub allow_custom_hooks: bool,
    pub extract_policy: engine_render::ExtractPolicy,
    pub render_ui_overlay: bool,
    pub use_export_pipeline: bool,
    pub profile_gpu: bool,
}

/// Core runtime host shared identically by `splax-studio` (Editor), `splax-player` (Standalone),
/// and headless integration tests. Zero dependency on `winit` or `egui`.
pub struct EngineHost {
    pub project: ProjectContext,
    pub plugins: PluginRegistry,
    pub resources: Resources,
    pub hooks: EngineHookRegistry,
    pub native_plugins: NativePluginHost,
    pub state: EngineState,
    /// Cloned simulation world active only during Play mode; dropped on Stop for instant rollback.
    pub play_world: Option<GameWorld>,
    pub mode: EngineMode,
    pub bus: CommandBus,
    pub clock: FixedTimestep,
    pub pool: GpuSplatPool,
    /// Dedicated GPU Linear Blend Skinning pass writing `rest_splats_buf` -> `live_splats_buf`
    /// BEFORE `project_splats.wgsl` (preserving its 8/8 WebGPU storage buffer limit).
    pub skinner: GpuSplatSkinner,
    /// End-of-deformation-stage Play-mode incremental bitwise `PersistentPaint` GPU overlay.
    pub play_paint_gpu: engine_gpu::play_paint::GpuPlayPaintOverlay,
    /// Pending base-range `[0..base_splat_count)` clear of `pool.motion_delta_buf`, independent of
    /// whether `skinner.has_skinned_splats()` is still true (preserves Stage 3b overlay particle deltas!).
    pub(crate) pending_base_motion_delta_clear: bool,
    /// Dedicated GPU interactive `TerrainTrails` Compute Pass (`Print`/`Press`/`Ripple`)
    /// writing `rest_splats_buf` -> `live_splats_buf` BEFORE `project_splats.wgsl` (4/8 storage buffers).
    pub terrain_trails: GpuTerrainTrails,
    /// Shared GPU World Terrain Field (`height_normal_tex` mipmapped + `biome_flow_tex`) consumed by
    /// `GpuTerrainClipmap`, `GpuWaterSplats`, and MPM.
    pub gpu_terrain_field: GpuTerrainField,
    /// Large-scale camera-following GPU Clipmap concentric-ring terrain splat emitter.
    pub gpu_terrain_clipmap: GpuTerrainClipmap,
    pub(crate) cached_terrain_field_sig: u64,
    /// Optional multi-tile World Partition streaming terrain runtime (M1.5).
    pub tiled_terrain: Option<engine_terrain::TiledHeightfield>,
    pub(crate) tiled_terrain_frame: u64,
    /// Multi-cascade WebGPU Compute Ocean FFT solver (JONSWAP/TMA + Stockham Radix-2 + 32x32 Buoyancy Readback).
    pub gpu_ocean_fft: GpuOceanFft,
    /// Unified GPU 3DGS Water Surface Splat emitter (Ocean Clipmap / Lake / Pond / Spline3D River).
    pub gpu_water_splats: GpuWaterSplats,
    /// Deterministic CPU mirror of all active water bodies + latest FFT async height readback.
    pub water_query: engine_water::WaterQueryWorld,
    pub(crate) pending_water_splat_impulses: Vec<([f32; 3], [f32; 3], f32)>,
    /// Dedicated GPU `ChemistrySurface` Compute Pass (`burn`/`char_ash`/`frost`/`charge`)
    /// sampling `Rgba32Float` chemistry field texture (3/8 storage buffers, 0 impact on project_splats/mpm!).
    pub chemistry_surface: GpuChemistrySurface,
    /// Unified CPU 3D Wind Field mirror & sampler (God of War Motors + Ghost of Tsushima Gusts/Guiding + BotW Updrafts).
    pub wind_state: engine_wind::WindFieldState,
    /// Stylized Ghost-of-Tsushima wind-streak streamline tracker rendered via VFX overlay.
    pub wind_streaks: engine_wind::WindStreakTracker,
    /// Real-time GPU 3D Eulerian Wind Field solver (`32x16x32` `Rgba16Float` ping-pong volume, 2/8 storage buffers).
    pub gpu_wind: GpuWindField,
    /// Dedicated GPU God-of-War Spring-Damper foliage sway pre-pass (`5/8` storage buffers, 0 impact on project_splats!).
    pub gpu_wind_foliage: GpuWindFoliage,
    /// Dedicated GPU Semantic Multi-Mode Micro-Motion pre-pass (`6/8` storage buffers, writes exact per-splat `motion_delta_buf`).
    pub gpu_semantic_motion: GpuSemanticMotion,
    /// Dedicated Niagara-style GPU Compute VFX simulator (`4/8` storage buffers, zero-copy dust mote splats).
    pub gpu_vfx: GpuVfxSim,
    pub(crate) cached_wind_motors_gpu: Vec<WindMotorGpu>,
    pub(crate) cached_wind_obstacles_gpu: Vec<WindObstacleGpu>,
    pub(crate) prev_wind_motor_pos: HashMap<EntityId, Vec3>,
    pub mpm: MpmSolver,
    pub mpm_meta: Option<MpmSceneMeta>,
    pub renderer: SplatRenderer,
    pub reloader: SceneHotReloader,
    /// Sandboxed Luau VM + Unreal GAS Coroutine AbilityTask runtime (Play mode only, clean rollback on Stop).
    pub scripts: LuauRuntime,
    /// Unified Godot 4.x AudioServer + native Audiokinetic Wwise middleware engine.
    pub audio: AudioEngine,
    /// Normalized keyboard input state fed by Studio/Player and exposed to Luau & GAS input bindings.
    pub input: InputState,
    /// Unreal/Unity-inspired Enhanced Input engine (IMCs, Modifiers, Triggers, XInput Gamepads, Rebinding, Replay).
    pub enhanced_input: engine_input::EnhancedInputEngine,
    /// Portable multi-touch & virtual twin-stick controller (Web Mobile / Android / iOS).
    pub touch_input: engine_input::TouchInputState,
    /// Active platform metrics (display scale, safe-area insets, GPU quality tier).
    pub platform_metrics: engine_core::platform::PlatformMetrics,
    /// Typed Console Variables (`r.*`, `log.*`, `debug.*`, `time.scale`, `sim.*`) with shipping cheat gate.
    pub debug_cvars: engine_debug::CVarRegistry,
    /// Immediate & TTL 3D Debug Draw queue (rendered inside Studio viewport per 2B).
    pub debug_draw: engine_debug::DebugDrawQueue,
    /// 240-frame rolling per-stage CPU/Schedule profiler with Perfetto / Chrome Trace export.
    pub profiler: engine_debug::FrameProfiler,
    /// Data-driven `.vfx.ron` particle simulator & Dual-Track Ribbon Trails.
    pub vfx: engine_vfx::VfxSimulator,
    pub vfx_stats: crate::vfx_bridge::VfxDispatchStats,
    /// Multi-layer L1 `engine-contact` Material Contact Response Matrix & Play-mode contact state.
    pub contacts: crate::contact_bridge::ContactRuntime,
    /// Last `ContactMatrixRegistry::version()` pushed to `self.scripts` (avoids cloning when unchanged).
    last_pushed_contact_matrix_version: u64,
    /// Live Destruction & Elemental Chemistry transient lights, Smolder smoke/steam volumes, and ground impacts.
    pub living_fx: crate::living_fx_bridge::LivingFxRuntime,
    /// Cinemachine-style Virtual Camera Stack Brain runtime.
    pub camera_brain: engine_cinematics::CameraBrainRuntime,
    /// Per-VCam externally supplied poses (e.g. Luau `ctx.camera.set_virtual_pose`) for `CameraBodyMode::External`.
    pub external_vcam_poses: HashMap<u64, engine_cinematics::ExternalCameraPose>,
    /// Scene epoch + hecs entity generation metadata for `external_vcam_poses` so scene loads or
    /// entity ID reuse can never inherit a stale pose from a prior scene/entity.
    pub(crate) external_vcam_pose_meta: HashMap<u64, (u64, Option<u64>)>,
    /// Shared per-display-frame atomic probe counter (`MAX_SPRING_ARM_PROBES_PER_FRAME`), reset once per display frame.
    pub(crate) frame_probe_calls: Arc<std::sync::atomic::AtomicU32>,
    /// Optional horizontal movement basis yaw override (degrees) pushed by logic-layer cameras (`ctx.camera.set_move_basis_yaw`)
    /// so KCC WASD movement responds on the same frame as camera rotation with zero 1-frame lag.
    pub move_basis_yaw_override: Option<f32>,
    /// Frame `dt` queued by `tick_frame` for `on_late_frame` execution in `run_cinematics_and_vfx_stage`.
    pub(crate) pending_late_frame_dt: Option<f32>,
    /// Frame mouse delta/wheel latched before fixed-tick `clear_edge_triggers()` so `on_late_frame`-only scripts still receive them.
    late_frame_mouse_delta: [f32; 2],
    late_frame_mouse_wheel: f32,
    /// Authoritative `f64` camera simulation clock synchronized with `clock.sim_time_f64 + clock.accumulator_f64`.
    pub camera_clock_time: f64,
    /// Play-session cached `WorldSpatialCache` (reuses `Arc<HeightfieldGrid>`, invalidated on topology/transform/terrain edits).
    pub(crate) play_spatial_cache: Option<Arc<engine_scene::spatial::WorldSpatialCache>>,
    pub(crate) play_spatial_cache_dirty: bool,
    /// Cached Web-only read-only surface snapshot `(contact_matrix_version, surface_data_revision, Arc<WorldSurfaceSnapshot>)`.
    pub(crate) play_surface_snapshot:
        Option<(u64, u64, Arc<crate::cinematics_bridge::WorldSurfaceSnapshot>)>,
    /// Monotonic revision incremented on chemistry, destructible voxel, terrain, or spatial rebuilds
    /// so `play_surface_snapshot` never serves stale surface material samples after independent field updates.
    pub(crate) surface_data_revision: u64,
    /// Cached read-only ContactMatrixRegistry Arc `(contact_matrix_version, Arc<ContactMatrixRegistry>)`.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub(crate) cached_contact_registry_arc: Option<(u64, Arc<engine_contact::ContactMatrixRegistry>)>,
    /// Recorded Level Sequencer impulse events (for manifest & inspection).
    pub cinematics_events: Vec<crate::cinematics_bridge::CinematicsEventRecord>,
    /// Transient Edit-mode Sequencer scrub preview camera & render settings (never mutates Edit world/Undo).
    pub edit_seq_preview_camera: Option<OrbitCamera>,
    pub edit_seq_preview_settings: Option<RenderSettings>,
    /// Live async & deterministic clip screen recorder state (`splax render record`).
    pub screen_recorder: crate::recorder::ScreenRecorder,
    pub frame_counter: u64,
    next_rpc_corr_id: u64,
    /// Real-time Agent Harness invocation monitor (feeds external `splax-harness` Live Monitor).
    pub harness_monitor: engine_pipeline::HarnessMonitor,
    /// Active session-level capability fence enforced across all Live RPC / CLI / MCP / PTC invocations.
    pub active_scope: engine_command::CapabilityScope,
    /// Pending entity selection requested by external `splax-harness` (`engine.harness_focus_entity`),
    /// consumed by Studio's `EditorShell` to sync Outliner/Details selection.
    pub pending_editor_select_entity: Option<EntityId>,
    /// Explicit 8-stage frame & reconciliation scheduler.
    pub schedule: EngineSchedule,
    /// Maps ECS `EntityId` -> slot index inside `pool.instances_buf` for O(1) zero-rebake updates.
    pub entity_to_instance: HashMap<EntityId, u32>,
    /// Extra GPU instances owned by an entity (e.g., `LodGroupComp` additional LOD asset tiers).
    pub entity_extra_instances: HashMap<EntityId, Vec<u32>>,
    /// Active loaded scene HLOD manifest (if `world.hlod_manifest_uri` resolved).
    pub active_hlod_manifest: Option<engine_scene::hlod::HlodManifest>,
    /// Runtime HLOD proxy-to-source cell bindings for Play-mode Break-out & Edit rollback.
    pub hlod_cell_bindings: Vec<engine_scene::hlod::HlodRuntimeCellBinding>,
    /// Indices into `hlod_cell_bindings` currently broken out (proxy hidden, source entities unrestricted).
    pub broken_hlod_cells: std::collections::HashSet<usize>,
    /// Maps ECS `EntityId` -> slot index inside `pool.materials_buf` for O(1) zero-rebake PBR/pixel updates.
    pub entity_to_material: HashMap<EntityId, u32>,
    /// Per-instance local-space AABBs matching `pool.instances_cpu` for O(instances) world-bounds refresh.
    instance_local_bounds: Vec<(Vec3, Vec3)>,
    /// Dedicated CPU mirror of `pool.rest_splats_buf` (decoupled from `state.baked_world` so
    /// failed `CommandBus::execute_batch` rollbacks can never corrupt the local-space GPU mirror).
    pub(crate) pool_splats_cpu: Vec<SplatGpu>,

    pub elapsed_anim: f32,
    pub fps_smooth: f32,
    pub frame_ms: f32,
    pub status_message: String,
    /// When true, renders using the active primary `CameraComp` entity instead of the free editor camera.
    pub preview_game_camera: bool,
    pub pending_rest_to_live_copy: bool,
    pub pending_mpm_live_sync: bool,
    pub pending_mpm_reset: bool,
    pub pending_step_ticks: u32,
    pub pending_step_dt: Option<f32>,
    pending_sim_ticks: u32,
    pending_script_ticks: u32,
    pending_anim_ticks: u32,
    pub(crate) pending_vfx_ticks: u32,
    pub(crate) pending_cinematics_ticks: u32,
    pub(crate) pending_manual_step_ticks: u32,
    pub(crate) pending_dropped_backlog: bool,
    pending_anim_init_pose: bool,
    pub(crate) pending_mpm_rest_instance_restore: bool,
    pub(crate) pending_sim_dt: f32,
    pub(crate) play_world_visuals_dirty: bool,
    play_world_structure_dirty: bool,
    /// Baseline `PixelMaterialComp` snapshot for Play-mode entities whose splats have been baked
    /// into `self.pool` (including runtime-spawned `DebrisIsland`s and transitioned Play scenes),
    /// so `play_material_override` only flags genuine runtime color/opacity edits instead of
    /// flat-overriding runtime-spawned entities with their material color.
    play_baked_materials: HashMap<EntityId, PixelMaterialComp>,
    pub(crate) edit_anim_preview_active: bool,
    /// Transient world-space bone matrices cached during Edit-mode Timeline scrub preview so
    /// Viewport 3D bone & socket gizmos track the scrubbed pose without mutating `state.world`.
    pub edit_anim_preview_bones: HashMap<EntityId, Vec<Mat4>>,
    prev_kinematic_collider_pos: HashMap<EntityId, Vec3>,
    /// Tracks environment-applied GAS status tags per entity (bit 0=Burning, 1=Wet, 2=Frozen, 3=Electrified)
    /// so stepping off a hazard removes only environment-granted tags without clobbering manual GAS tags.
    env_status_tags: HashMap<EntityId, u8>,
    /// Tracks entities whose GPU material table already has a dedicated live-preview paint palette
    /// appended during an active Edit-mode brush stroke (prevents aliasing & duplicate uploads).
    paint_preview_palette_ready: HashSet<EntityId>,
    /// True whenever `preview_paint_dab_gpu` has mutated `pool.rest_splats_buf` without a commit.
    paint_preview_dirty: bool,
    /// Active timed `CharMove` holds queued via CLI / RPC (`duration > 0`), cleared on Stop.
    char_move_holds: HashMap<EntityId, CharMoveHold>,
    /// Current logical scene URI (e.g. `"res://scenes/main.ron"`), exposed to Luau `ctx.scene.current()`.
    pub current_scene_uri: String,
    /// UI button node IDs clicked since the previous script tick (mouse or `splax ui click`).
    pub pending_clicked_ui_nodes: Vec<String>,
    /// Active camera shake `(amplitude, remaining_sec, total_duration_sec, frequency_hz)`.
    pub(crate) camera_shake: Option<(f32, f32, f32, f32)>,
    /// Maps Luau pre-allocated numeric `PlayingId` -> actual `AudioEngine` `PlayingId` so `ctx.audio.stop(id)` stops the exact voice.
    script_playing_id_map: HashMap<u32, engine_audio::PlayingId>,
    /// Saved Edit-mode render settings, camera & scene URI restored on `stop_play()` so Play-mode `ctx.scene.load()` never corrupts Edit state.
    saved_edit_settings: Option<RenderSettings>,
    saved_edit_camera: Option<OrbitCamera>,
    saved_edit_scene_uri: Option<String>,
    /// Mutable Play-only fallback camera written by script camera actions (`entity == None`) and
    /// Play scene transitions so `state.camera` (Scene Editor camera) is never mutated during Play.
    play_fallback_camera: Option<OrbitCamera>,
    /// Monotonic scene/entity epoch stamped into viewport RT5 picking extractions so despawns,
    /// entity ID reuse, Play/Stop transitions, and scene loads invalidate stale picks.
    pub scene_epoch: u64,
    /// Gameplay / HUD viewport dimensions (used for Play UI click hit-testing & script screen size).
    last_viewport_size: (u32, u32),
    /// Primary viewport physical render dimensions (decoupled from Runtime gameplay size so
    /// `DirtyFlags::VIRTUAL_SIZE` never resizes Primary to Runtime's dimensions).
    primary_render_size: (u32, u32),
    /// Last loaded FFT Convolution Bloom kernel URI/path synced into `self.renderer`.
    loaded_bloom_kernel_uri: String,
    loaded_dir_cookie_uri: String,
    pub(crate) video_cache: crate::video_bridge::VideoPlaybackCache,
    pending_video_dt: f32,
    dynamic_splat_ranges: HashMap<EntityId, (u32, u32)>,
    dynamic_splat_active_counts: HashMap<EntityId, u32>,
    loaded_custom_graph_uris: HashMap<String, Option<String>>,
    /// Active M5 `SPXG v2` coarse-first background streamers (1..N entities) pumped per frame in `tick_frame`.
    active_spxg_streams: Vec<ActiveSpxgV2Stream>,
    spxg_stream_stats: SpxgStreamRuntimeStats,
    spxg_stream_started_at: Option<engine_core::time::Instant>,
    spxg_last_gi_milestone_pct: u32,
    /// Deferred SPXG v2 milestone/completion static shadow + GI burst executed on the following tick
    /// with a reduced page budget so PCIe streaming and static shadow rebuild never collide.
    pending_spxg_milestone_refresh: bool,
    pending_spxg_gi_burst: u32,
    /// 10 Hz accumulator for continuous wildfire/melt voxel carving (reset to `0.10` on Play/Stop/Fire-inject
    /// so tick 0 always runs immediately for deterministic unit tests).
    wildfire_accum_dt: f32,
    /// Reusable `Rgba32Float` chemistry texture staging buffer (zero per-tick heap allocations).
    chem_rgba_scratch: Vec<[f32; 4]>,
    /// Cached CVar string snapshot for `push_script_runtime_snapshot`, rebuilt only when CVars mutate.
    cached_cvar_snapshot: HashMap<String, String>,
    cvar_snapshot_dirty: bool,
    /// Cached scene world bounds `(pool_generation, base_instance_write_count, bmin, bmax)` avoiding
    /// 16,000+ Mat4 corner transforms per frame on large ECS scenes.
    cached_world_bounds: Option<(u64, u64, Vec3, Vec3)>,
}

fn load_project_input_engine(project: &ProjectContext) -> engine_input::EnhancedInputEngine {
    let asset = project
        .manifest
        .input_asset
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .and_then(|uri| match project.vfs.read_res_string(uri) {
            Ok(text) => match engine_input::InputConfigAsset::from_ron_or_json(&text) {
                Ok(a) => {
                    let errs = a.validate();
                    if !errs.is_empty() {
                        log::warn!(
                            "EnhancedInput asset '{uri}' has validation warnings: {}",
                            errs.join("; ")
                        );
                    }
                    Some(a)
                }
                Err(e) => {
                    log::warn!("Failed to parse EnhancedInput asset '{uri}': {e}");
                    None
                }
            },
            Err(e) => {
                log::warn!("Could not read EnhancedInput asset '{uri}': {e}");
                None
            }
        })
        .unwrap_or_else(|| {
            engine_input::InputConfigAsset::from_legacy_action_map(
                &project.manifest.input_actions.actions,
            )
        });

    let mut eng = engine_input::EnhancedInputEngine::new(asset);
    for p_idx in 0..engine_input::MAX_LOCAL_PLAYERS as u8 {
        let key = if p_idx == 0 {
            "input_overrides.ron".to_string()
        } else {
            format!("input_overrides_p{p_idx}.ron")
        };
        if let Ok(bytes) = project.vfs.read_user_bytes(&key) {
            if let Ok(text) = String::from_utf8(bytes) {
                if let Ok(ov) = engine_input::InputRebindOverrides::from_ron_or_json(&text) {
                    eng.player_mut(p_idx).overrides = ov;
                }
            }
        }
    }
    eng
}

fn parse_debug_view_token(s: &str) -> Option<engine_render_config::render_settings::DebugView> {
    engine_render_config::render_settings::DebugView::from_name(s)
}

fn load_project_debug_cvars(project: &ProjectContext) -> engine_debug::CVarRegistry {
    let mut reg = engine_debug::CVarRegistry::with_builtin_engine_cvars();
    reg.shipping_mode = project.vfs.is_shipping();
    reg.allow_cheats_in_shipping = project.manifest.debug.allow_cheats_in_shipping;
    if let Some(lvl) = engine_debug::LogLevel::parse(&project.manifest.debug.log_level) {
        let _ = reg.set("log.level", engine_debug::CVarValue::String(lvl.as_str().into()));
        engine_debug::global_log_hub().set_min_level(lvl);
    }
    let _ = reg.set(
        "log.file_enabled",
        engine_debug::CVarValue::Bool(project.manifest.debug.log_to_file),
    );
    if let Ok(bytes) = project.vfs.read_user_bytes("debug_cvars.ron") {
        if let Ok(text) = String::from_utf8(bytes) {
            let _ = reg.load_archive_ron(&text);
        }
    }
    reg.drain_dirty();
    reg
}

/// Decode lossless raw project manifest `render_defaults` (`RawRenderDefaults`) into `RenderSettings`
/// at L3 so L1 `engine-vfs` stays strictly decoupled from `engine-render-config` while preserving
/// every RON enum variant (e.g. `CustomLutDomain`) and JSON object verbatim.
pub(crate) fn parse_manifest_render_defaults(
    manifest: &engine_vfs::manifest::ProjectManifest,
) -> Option<RenderSettings> {
    let raw = manifest.render_defaults.as_ref()?;
    let decoded = match raw {
        engine_vfs::manifest::RawRenderDefaults::Ron(s) => {
            ron::from_str::<RenderSettings>(s).map_err(|e| e.to_string())
        }
        engine_vfs::manifest::RawRenderDefaults::Json(v) => {
            serde_json::from_value::<RenderSettings>(v.clone()).map_err(|e| e.to_string())
        }
    };
    match decoded {
        Ok(rs) => Some(rs),
        Err(e) => {
            log::warn!("Ignoring malformed splax.project.ron render_defaults: {e}");
            None
        }
    }
}

impl EngineHost {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        initial_scene: Option<&Path>,
    ) -> Self {
        let project = ProjectContext::discover(initial_scene)
            .unwrap_or_else(|_| ProjectContext::open_dir(Path::new(".")).expect("cwd project"));
        Self::new_with_project(
            device,
            queue,
            output_format,
            width,
            height,
            project,
            initial_scene,
        )
    }

    /// Construct an `EngineHost` bound to an explicit `ProjectContext` (Dev `DirVfs` or Shipping `SplaxPakVfs`).
    pub fn new_with_project(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        project: ProjectContext,
        initial_scene: Option<&Path>,
    ) -> Self {
        Self::new_with_project_and_audio_mode(
            device,
            queue,
            output_format,
            width,
            height,
            project,
            initial_scene,
            None,
        )
    }

    /// Construct an `EngineHost` bound to an explicit `ProjectContext` and optional default `AudioDriverMode`
    /// (headless CLI uses `Some(AudioDriverMode::Null)` unless `SPLAX_AUDIO_DRIVER` overrides it).
    pub fn new_with_project_and_audio_mode(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        project: ProjectContext,
        initial_scene: Option<&Path>,
        audio_mode_override: Option<AudioDriverMode>,
    ) -> Self {
        engine_scene::plugins::ensure_builtin_components_registered();
        let plugins = engine_scene::plugins::standard_plugin_registry();
        let mut resources = Resources::new();
        let mut hooks = EngineHookRegistry::new();
        {
            let mut local_reg = engine_ecs::registry::ComponentRegistry::with_core_components();
            plugins.apply_all(&mut local_reg, &mut resources, &mut hooks);
        }

        let mut reloader = SceneHotReloader::new();
        let mut status_message = "Ready — Edit Mode".to_string();

        let mut state = if let Some(path) = initial_scene {
            let path_str = path.to_string_lossy();
            let use_vfs = path_str.starts_with("res://")
                || project.vfs.is_shipping()
                || (!path.exists() && project.vfs.exists_res(&path_str));
            let doc_res = if use_vfs {
                SceneDoc::load_from_vfs(project.vfs.as_ref(), &path_str)
            } else {
                SceneDoc::load_from_path(path)
            };
            match doc_res {
                Ok(doc) => {
                    let world = doc.to_world_expanded(project.vfs.as_ref()).unwrap_or_else(|e| {
                        log::warn!("Prefab expansion failed in '{}': {e}", path.display());
                        doc.to_world()
                    });
                    let mut st = EngineState::from_world(world);
                    if let Some(rs) = doc
                        .render_settings
                        .or_else(|| parse_manifest_render_defaults(&project.manifest))
                    {
                        st.settings = rs;
                    }
                    if let Some(cam) = doc.editor_camera {
                        st.camera = cam;
                    }
                    if !project.vfs.is_shipping() {
                        if use_vfs {
                            if let Some(native) = project.vfs.resolve_native_path(&path_str) {
                                reloader.watch(native);
                            }
                        } else if path.exists() {
                            reloader.watch(path.to_path_buf());
                        }
                    }
                    status_message = format!("Loaded {}", path.display());
                    st
                }
                Err(err) => {
                    log::error!("{err}");
                    status_message = err;
                    let mut st = EngineState::new_default();
                    if let Some(rs) = parse_manifest_render_defaults(&project.manifest) {
                        st.settings = rs;
                    }
                    st
                }
            }
        } else if !project.manifest.startup_scene.trim().is_empty()
            && project.vfs.exists_res(&project.manifest.startup_scene)
        {
            match SceneDoc::load_from_vfs(project.vfs.as_ref(), &project.manifest.startup_scene) {
                Ok(doc) => {
                    let world = doc.to_world_expanded(project.vfs.as_ref()).unwrap_or_else(|e| {
                        log::warn!("Prefab expansion failed in startup scene: {e}");
                        doc.to_world()
                    });
                    let mut st = EngineState::from_world(world);
                    if let Some(rs) = doc
                        .render_settings
                        .or_else(|| parse_manifest_render_defaults(&project.manifest))
                    {
                        st.settings = rs;
                    }
                    if let Some(cam) = doc.editor_camera {
                        st.camera = cam;
                    }
                    if !project.vfs.is_shipping() {
                        if let Some(native) = project.vfs.resolve_native_path(&project.manifest.startup_scene) {
                            reloader.watch(native);
                        }
                    }
                    status_message = format!("Loaded {}", project.manifest.startup_scene);
                    st
                }
                Err(err) => {
                    log::error!(
                        "Failed to load startup_scene '{}': {err}",
                        project.manifest.startup_scene
                    );
                    status_message = err;
                    let mut st = EngineState::new_default();
                    if let Some(rs) = parse_manifest_render_defaults(&project.manifest) {
                        st.settings = rs;
                    }
                    st
                }
            }
        } else {
            let mut st = EngineState::new_default();
            if let Some(rs) = parse_manifest_render_defaults(&project.manifest) {
                st.settings = rs;
            }
            st
        };

        let asset_vfs: Arc<dyn engine_assets::asset_server::AssetByteSource> =
            Arc::new(VfsAssetByteSource(Arc::clone(&project.vfs)));
        state
            .assets
            .set_base_dir(project.vfs.project_root().map(|p| p.to_path_buf()));
        state.assets.set_byte_source(Some(asset_vfs));
        hydrate_world_destructibles(&mut state.world, &mut state.assets, false);

        let pool = GpuSplatPool::new(device, 256);
        let skinner = GpuSplatSkinner::new(device);
        let terrain_trails = GpuTerrainTrails::new(device);
        let gpu_terrain_field = GpuTerrainField::new(device);
        let gpu_terrain_clipmap = GpuTerrainClipmap::new(device);
        let gpu_ocean_fft = GpuOceanFft::new(device, 128, 3);
        let gpu_water_splats = GpuWaterSplats::new(device);
        let chemistry_surface = GpuChemistrySurface::new(device);
        let gpu_wind = GpuWindField::new(device);
        let gpu_wind_foliage = GpuWindFoliage::new(device);
        let gpu_semantic_motion = GpuSemanticMotion::new(device);
        let gpu_vfx = GpuVfxSim::new(device);
        let play_paint_gpu = engine_gpu::play_paint::GpuPlayPaintOverlay::new(device);
        let mpm = MpmSolver::new(device);
        let vw = width.max(64);
        let vh = height.max(64);
        let renderer = SplatRenderer::new(
            device,
            queue,
            output_format,
            vw,
            vh,
            state.settings.pixel_scale,
            state.active_palette(),
            &state.settings,
        );

        let scripts_root = project
            .vfs
            .project_root()
            .map(|r| r.join(&project.manifest.paths.scripts))
            .unwrap_or_else(|| PathBuf::from(&project.manifest.paths.scripts));
        let mut scripts =
            LuauRuntime::new(scripts_root).expect("LuauRuntime initialization");
        scripts.set_vfs(
            Some(Arc::clone(&project.vfs)),
            project.manifest.paths.scripts.clone(),
        );
        scripts.set_memory_limit_bytes(
            (project.manifest.scripts.memory_limit_mb.max(4) as usize) * 1024 * 1024,
        );
        if let Some(seed) = project.manifest.scripts.deterministic_seed {
            scripts.set_rng_seed(seed);
        }
        scripts.set_hot_reload_enabled(!project.vfs.is_shipping() || project.manifest.shipping.hot_reload);
        scripts.set_autoload_modules(&project.manifest.scripts.autoloads);
        for cue_mod in &project.manifest.scripts.cue_handlers {
            scripts.register_cue_handler_module(cue_mod);
        }
        let current_scene_uri = initial_scene
            .map(|p| {
                if let Some(root) = project.vfs.project_root() {
                    if let Ok(stripped) = p.strip_prefix(root) {
                        let joined = stripped
                            .components()
                            .map(|c| c.as_os_str().to_string_lossy().into_owned())
                            .collect::<Vec<_>>()
                            .join("/");
                        return format!("res://{joined}");
                    }
                    if let (Ok(c_root), Ok(c_path)) =
                        (std::fs::canonicalize(root), std::fs::canonicalize(p))
                    {
                        if let Ok(stripped) = c_path.strip_prefix(&c_root) {
                            let joined = stripped
                                .components()
                                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                                .collect::<Vec<_>>()
                                .join("/");
                            return format!("res://{joined}");
                        }
                    }
                }
                p.to_string_lossy().replace('\\', "/")
            })
            .unwrap_or_else(|| project.manifest.startup_scene.clone());

        let driver_mode = match std::env::var("SPLAX_AUDIO_DRIVER")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "capture" => AudioDriverMode::CaptureOffline,
            "null" | "silent" => AudioDriverMode::Null,
            "hardware" => AudioDriverMode::HardwareOrNull,
            _ => audio_mode_override.unwrap_or(if cfg!(test) {
                AudioDriverMode::CaptureOffline
            } else {
                AudioDriverMode::HardwareOrNull
            }),
        };
        let mut audio = AudioEngine::new(AudioBackendKind::Auto, driver_mode);
        apply_manifest_audio_config(&mut audio, &project.manifest.audio);

        let mut native_plugins = NativePluginHost::new();
        if let Some(root) = project.vfs.project_root() {
            native_plugins.scan_and_load(root, &project.manifest.paths.plugins);
        }

        let enhanced_input = load_project_input_engine(&project);
        let debug_cvars = load_project_debug_cvars(&project);
        let mut host = Self {
            project,
            plugins,
            resources,
            hooks,
            native_plugins,
            state,
            play_world: None,
            mode: EngineMode::Edit,
            bus: CommandBus::new(),
            clock: FixedTimestep::new(60.0),
            pool,
            skinner,
            play_paint_gpu,
            pending_base_motion_delta_clear: false,
            terrain_trails,
            gpu_terrain_field,
            gpu_terrain_clipmap,
            cached_terrain_field_sig: 0,
            tiled_terrain: None,
            tiled_terrain_frame: 0,
            gpu_ocean_fft,
            gpu_water_splats,
            water_query: engine_water::WaterQueryWorld::new(),
            pending_water_splat_impulses: Vec::new(),
            chemistry_surface,
            wind_state: engine_wind::WindFieldState::new(),
            wind_streaks: engine_wind::WindStreakTracker::new(),
            gpu_wind,
            gpu_wind_foliage,
            gpu_semantic_motion,
            gpu_vfx,
            cached_wind_motors_gpu: Vec::new(),
            cached_wind_obstacles_gpu: Vec::new(),
            prev_wind_motor_pos: HashMap::new(),
            mpm,
            mpm_meta: None,
            renderer,
            reloader,
            scripts,
            audio,
            input: InputState::new(),
            enhanced_input,
            touch_input: engine_input::TouchInputState::default(),
            platform_metrics: engine_core::platform::PlatformMetrics::default(),
            debug_cvars,
            debug_draw: engine_debug::DebugDrawQueue::default(),
            profiler: engine_debug::FrameProfiler::default(),
            vfx: engine_vfx::VfxSimulator::default(),
            vfx_stats: crate::vfx_bridge::VfxDispatchStats::default(),
            contacts: crate::contact_bridge::ContactRuntime::default(),
            last_pushed_contact_matrix_version: u64::MAX,
            living_fx: crate::living_fx_bridge::LivingFxRuntime::default(),
            camera_brain: engine_cinematics::CameraBrainRuntime::default(),
            external_vcam_poses: HashMap::new(),
            external_vcam_pose_meta: HashMap::new(),
            frame_probe_calls: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            move_basis_yaw_override: None,
            pending_late_frame_dt: None,
            late_frame_mouse_delta: [0.0, 0.0],
            late_frame_mouse_wheel: 0.0,
            camera_clock_time: 0.0,
            play_spatial_cache: None,
            play_spatial_cache_dirty: true,
            play_surface_snapshot: None,
            surface_data_revision: 0,
            cached_contact_registry_arc: None,
            cinematics_events: Vec::new(),
            edit_seq_preview_camera: None,
            edit_seq_preview_settings: None,
            screen_recorder: crate::recorder::ScreenRecorder::default(),
            frame_counter: 0,
            next_rpc_corr_id: 1,
            harness_monitor: engine_pipeline::HarnessMonitor::default(),
            active_scope: engine_command::CapabilityScope::FullControl,
            pending_editor_select_entity: None,
            schedule: EngineSchedule::new(),
            entity_to_instance: HashMap::new(),
            entity_extra_instances: HashMap::new(),
            active_hlod_manifest: None,
            hlod_cell_bindings: Vec::new(),
            broken_hlod_cells: std::collections::HashSet::new(),
            entity_to_material: HashMap::new(),
            instance_local_bounds: Vec::new(),
            pool_splats_cpu: Vec::new(),
            elapsed_anim: 0.0,
            fps_smooth: 60.0,
            frame_ms: 16.6,
            status_message,
            preview_game_camera: false,
            pending_rest_to_live_copy: false,
            pending_mpm_live_sync: false,
            pending_mpm_reset: false,
            pending_step_ticks: 0,
            pending_step_dt: None,
            pending_sim_ticks: 0,
            pending_script_ticks: 0,
            pending_anim_ticks: 0,
            pending_vfx_ticks: 0,
            pending_cinematics_ticks: 0,
            pending_manual_step_ticks: 0,
            pending_dropped_backlog: false,
            pending_anim_init_pose: false,
            pending_mpm_rest_instance_restore: false,
            pending_sim_dt: 1.0 / 60.0,
            play_world_visuals_dirty: false,
            play_world_structure_dirty: false,
            play_baked_materials: HashMap::new(),
            edit_anim_preview_active: false,
            edit_anim_preview_bones: HashMap::new(),
            prev_kinematic_collider_pos: HashMap::new(),
            env_status_tags: HashMap::new(),
            paint_preview_palette_ready: HashSet::new(),
            paint_preview_dirty: false,
            char_move_holds: HashMap::new(),
            current_scene_uri,
            pending_clicked_ui_nodes: Vec::new(),
            camera_shake: None,
            script_playing_id_map: HashMap::new(),
            saved_edit_settings: None,
            saved_edit_camera: None,
            saved_edit_scene_uri: None,
            play_fallback_camera: None,
            scene_epoch: 1,
            last_viewport_size: (vw, vh),
            primary_render_size: (vw, vh),
            loaded_bloom_kernel_uri: String::new(),
            loaded_dir_cookie_uri: String::new(),
            video_cache: crate::video_bridge::VideoPlaybackCache::default(),
            pending_video_dt: 0.0,
            dynamic_splat_ranges: HashMap::new(),
            dynamic_splat_active_counts: HashMap::new(),
            loaded_custom_graph_uris: HashMap::new(),
            active_spxg_streams: Vec::new(),
            spxg_stream_stats: SpxgStreamRuntimeStats::default(),
            spxg_stream_started_at: None,
            spxg_last_gi_milestone_pct: 0,
            pending_spxg_milestone_refresh: false,
            pending_spxg_gi_burst: 0,
            wildfire_accum_dt: 0.10,
            chem_rgba_scratch: Vec::new(),
            cached_cvar_snapshot: HashMap::new(),
            cvar_snapshot_dirty: true,
            cached_world_bounds: None,
        };
        host.scripts
            .set_spatial_query_factory(Some(crate::cinematics_bridge::make_world_spatial_query_factory()));
        host.load_project_vfx_assets();
        // Execute initial sync stages ONCE — zero double-baking!
        let _ = host.run_sync_schedule(device, queue, None);
        host
    }

    /// Update live platform metrics (scale factor, mobile notch safe area, quality tier).
    /// On WebGPU (`Medium`) and `Mobile` tiers, automatically disables RT Glossy ray-tracing so
    /// those targets stay on the free Hi-Z SSR + Surfel VCT + HDRI PMREM path.
    pub fn set_platform_metrics(&mut self, metrics: engine_core::platform::PlatformMetrics) {
        if metrics.quality_tier != engine_core::platform::RenderQualityTier::High {
            self.state.settings.lighting.rt_glossy_reflections = false;
        }
        self.platform_metrics = metrics;
    }

    /// Unlock/resume hardware audio playback (required after browser autoplay user gesture or mobile resume).
    pub fn resume_audio(&mut self) {
        if let Err(err) = self.audio.resume_hardware() {
            log::debug!("Audio resume deferred: {err}");
        }
    }

    /// Feed a normalized touch event (`[0..1, 0..1]`) into the virtual stick / look controller.
    pub fn on_touch(
        &mut self,
        id: u64,
        phase: engine_input::TouchPhase,
        x_norm: f32,
        y_norm: f32,
    ) {
        self.touch_input.on_touch(id, phase, x_norm, y_norm);
        self.touch_input.apply_to_raw_state(&mut self.enhanced_input.raw);
    }

    /// Press or release a virtual HUD gamepad button (Web Mobile / Android / iOS overlays).
    pub fn set_virtual_button(&mut self, button: engine_input::GamepadButton, pressed: bool) {
        self.touch_input.set_virtual_button(button, pressed);
        self.touch_input.apply_to_raw_state(&mut self.enhanced_input.raw);
    }

    /// Install an optional sample preset pack (called ONLY by Studio / CLI / tests — NEVER by
    /// shipping `splax-player`!). Registers preset loader, inline demo scripts, cue handlers,
    /// sample audio events, and data-driven sample cue routing.
    pub fn install_sample_pack(
        &mut self,
        scripts: &[(&str, &str)],
        cue_handlers: &[&str],
        cue_routes: Vec<AudioCueRoute>,
        preset_loader: PresetLoaderFn,
    ) {
        self.bus.set_preset_loader(Some(preset_loader));
        for &(mod_name, src) in scripts {
            self.scripts.register_inline_module(mod_name, src);
        }
        for &handler in cue_handlers {
            self.scripts.register_cue_handler_module(handler);
        }
        if self.project.manifest.audio.cue_routing.is_empty() {
            self.project.manifest.audio.cue_routing = cue_routes;
        }
        if self.audio.event_map.is_empty() {
            self.audio.seed_sample_defaults();
        }
    }

    #[cfg(test)]
    pub(crate) fn install_test_samples(&mut self) {
        self.install_sample_pack(
            &engine_samples::sample_builtin_scripts(),
            &["cues/combat_cues"],
            engine_samples::sample_audio_cue_routes(),
            std::sync::Arc::new(engine_samples::builtin_world_by_name),
        );
    }

    /// Switch the host onto a different `ProjectContext` at runtime (used by Studio Project Switcher).
    pub fn apply_project_context(&mut self, project: ProjectContext) {
        self.video_cache.clear_for_scene();
        self.renderer.clear_transient_dynamic_textures();
        self.renderer.clear_custom_graphs();
        self.renderer.reset_painterly_history();
        self.renderer.reset_temporal_history();
        self.loaded_custom_graph_uris.clear();
        self.dynamic_splat_ranges.clear();
        self.dynamic_splat_active_counts.clear();
        self.pending_mpm_live_sync = false;
        self.pending_video_dt = 0.0;
        let asset_vfs: Arc<dyn engine_assets::asset_server::AssetByteSource> =
            Arc::new(VfsAssetByteSource(Arc::clone(&project.vfs)));
        self.state
            .assets
            .set_base_dir(project.vfs.project_root().map(|p| p.to_path_buf()));
        self.state.assets.set_byte_source(Some(asset_vfs));
        let scripts_root = project
            .vfs
            .project_root()
            .map(|r| r.join(&project.manifest.paths.scripts))
            .unwrap_or_else(|| PathBuf::from(&project.manifest.paths.scripts));
        self.scripts.set_scripts_root(scripts_root);
        self.scripts.set_vfs(
            Some(Arc::clone(&project.vfs)),
            project.manifest.paths.scripts.clone(),
        );
        self.scripts.set_memory_limit_bytes(
            (project.manifest.scripts.memory_limit_mb.max(4) as usize) * 1024 * 1024,
        );
        if let Some(seed) = project.manifest.scripts.deterministic_seed {
            self.scripts.set_rng_seed(seed);
        }
        self.scripts
            .set_hot_reload_enabled(!project.vfs.is_shipping() || project.manifest.shipping.hot_reload);
        self.scripts.clear_cue_handler_modules();
        self.scripts
            .set_autoload_modules(&project.manifest.scripts.autoloads);
        for cue_mod in &project.manifest.scripts.cue_handlers {
            self.scripts.register_cue_handler_module(cue_mod);
        }
        self.current_scene_uri = project.manifest.startup_scene.clone();
        apply_manifest_audio_config(&mut self.audio, &project.manifest.audio);
        self.native_plugins.unload_all();
        if let Some(root) = project.vfs.project_root() {
            self.native_plugins
                .scan_and_load(root, &project.manifest.paths.plugins);
        }
        self.enhanced_input = load_project_input_engine(&project);
        self.debug_cvars = load_project_debug_cvars(&project);
        self.cvar_snapshot_dirty = true;
        // H06: Reset all previous project contact layers, custom providers, and cached version before binding new project.
        self.contacts.registry.clear_all_layers();
        self.contacts.custom_providers.clear();
        self.contacts.reset_runtime();
        self.play_surface_snapshot = None;
        self.cached_contact_registry_arc = None;
        self.last_pushed_contact_matrix_version = u64::MAX;
        self.project = project;
        if let Err(e) = self.load_project_contact_matrix() {
            log::warn!("[contact] Project switch contact matrix load error: {e}");
        }
        self.scripts
            .set_contact_registry(Some(Arc::new(self.contacts.registry.clone())));
        self.last_pushed_contact_matrix_version = self.contacts.registry.version();
    }

    /// Gameplay / HUD viewport dimensions recorded by `tick_frame`.
    pub fn gameplay_viewport_size(&self) -> (u32, u32) {
        self.last_viewport_size
    }

    #[allow(dead_code)]
    pub(crate) fn last_viewport_size(&self) -> (u32, u32) {
        self.last_viewport_size
    }

    pub(crate) fn primary_render_size(&self) -> (u32, u32) {
        self.primary_render_size
    }

    /// Explicitly update `ViewportId::Primary`'s tracked physical render dimensions (used by Studio's Scene tab).
    pub fn set_primary_render_size(&mut self, w: u32, h: u32) {
        self.primary_render_size = (w.max(64), h.max(64));
    }

    /// Increment `scene_epoch` to invalidate any stale RT5 picking snapshots across viewports.
    pub fn bump_scene_epoch(&mut self) {
        self.scene_epoch = self.scene_epoch.wrapping_add(1).max(1);
    }

    /// CPU mirror of `pool.rest_splats_buf` (needed by offline CLI `render_frame_to_rgba8` for CpuCounting parity).
    pub fn pool_splats_cpu(&self) -> &[SplatGpu] {
        &self.pool_splats_cpu
    }

    /// Resolve the owning paintable entity for `entity` (if `entity` is a child inside a `CsgGroupComp`,
    /// routes painting to the parent `CsgGroupComp` that owns the baked splat buffer).
    pub fn resolve_paint_target_entity(&self, entity: EntityId) -> EntityId {
        if self.state.world.has_csg_group_parent(entity) {
            if let Some(pid) = self.state.world.parent_of(entity) {
                return pid;
            }
        }
        entity
    }

    /// Full Edit-mode spatial raycast across SDFs, Terrains, DestructibleVoxels, SpriteExtrudeComp,
    /// and external SplatAssetRefComp entities.
    pub fn raycast_edit_world(&mut self, origin: Vec3, dir: Vec3, max_dist: f32) -> RaycastHit {
        raycast_world_with_assets(
            &self.state.world,
            &mut self.state.assets,
            origin,
            dir,
            max_dist,
        )
    }

    /// Full Edit-mode spatial raycast skipping `excluded_root` and all of its recursive descendants.
    /// Uses O(1) DFS Euler-tour range filtering (zero `HashSet` allocation) when hierarchy cache is valid.
    pub fn raycast_edit_world_excluding(
        &mut self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        excluded_root: Option<EntityId>,
    ) -> RaycastHit {
        if let Some(root) = excluded_root {
            let mut fallback = Vec::new();
            let filter = EntityExcludeFilter::from_subtree(&self.state.world, root, &mut fallback);
            raycast_world_with_assets_filter(
                &self.state.world,
                &mut self.state.assets,
                origin,
                dir,
                max_dist,
                &filter,
            )
        } else {
            self.raycast_edit_world(origin, dir, max_dist)
        }
    }

    /// World-space union AABB `(min, max)` across `root` and all active descendants in the
    /// active world (`play_world` during Play, authoritative `state.world` during Edit).
    /// Returns `None` when `root` does not exist or has no active renderable geometry.
    pub fn entity_subtree_world_aabb(&mut self, root: EntityId) -> Option<(Vec3, Vec3)> {
        let world = self.play_world.as_ref().unwrap_or(&self.state.world);
        let default_res = world
            .meta
            .default_res
            .clamp(DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES);
        compute_entity_subtree_world_aabb(world, &mut self.state.assets, root, default_res)
    }

    /// Sample the nearest splat's `(rgb, ramp_id, footprint, material_slot)` on `entity` at `world_pos`
    /// for the Studio Splat Paint Eyedropper tool.
    pub fn sample_splat_at_world(
        &self,
        entity: EntityId,
        world_pos: Vec3,
    ) -> Option<([u8; 3], u8, FootprintShape, u16)> {
        if !world_pos.is_finite() {
            return None;
        }
        let target = self.resolve_paint_target_entity(entity);
        let inst_idx = *self.entity_to_instance.get(&target)?;
        let inst = self.pool.instances_cpu.get(inst_idx as usize)?;
        let query_pos = if inst.is_world_space_live() {
            world_pos
        } else {
            let model = Mat4::from_cols_array_2d(&inst.model);
            if !model.is_finite() || model.determinant().abs() <= 1e-8 {
                return None;
            }
            model.inverse().transform_point3(world_pos)
        };
        let mut best_d2 = f32::INFINITY;
        let mut best_splat: Option<&SplatGpu> = None;
        for (s, &sid) in self
            .pool_splats_cpu
            .iter()
            .zip(self.pool.splat_instance_ids_cpu.iter())
        {
            if sid != inst_idx {
                continue;
            }
            let d2 = s.position().distance_squared(query_pos);
            if d2 < best_d2 {
                best_d2 = d2;
                best_splat = Some(s);
            }
        }
        let s = best_splat?;
        let (rgb, ramp) = unpack_rgb_ramp(s.cov0_color[3]);
        let (_, fp, _, raw_mat_slot) = unpack_kind_footprint_mat(s.cov1_kind[3]);
        let csg_slot_offset = self
            .state
            .world
            .hecs_entity(target)
            .filter(|&e| self.state.world.ecs.get::<&CsgGroupComp>(e).is_ok())
            .map(|_| {
                let csg_child_count = self
                    .state
                    .world
                    .entity_ids()
                    .iter()
                    .filter(|&&cid| {
                        self.state.world.is_effective_active(cid)
                            && self
                                .state
                                .world
                                .hecs_entity(cid)
                                .map(|ce| {
                                    self.state
                                        .world
                                        .ecs
                                        .get::<&Parent>(ce)
                                        .map(|p| p.0 == target)
                                        .unwrap_or(false)
                                        && self
                                            .state
                                            .world
                                            .ecs
                                            .get::<&ProceduralSdfComp>(ce)
                                            .is_ok()
                                })
                                .unwrap_or(false)
                    })
                    .count();
                csg_child_count.saturating_sub(1) as u16
            })
            .unwrap_or(0);
        let mat_slot = if csg_slot_offset > 0 {
            if raw_mat_slot > csg_slot_offset {
                raw_mat_slot - csg_slot_offset
            } else {
                0
            }
        } else {
            raw_mat_slot
        };
        Some((rgb, ramp, fp, mat_slot))
    }

    /// Live 60 FPS incremental GPU splat-paint preview during Edit-mode viewport brush dragging.
    /// Writes ONLY `entity`'s contiguous splat slice into `pool.rest_splats_buf` with ZERO CPU re-bake!
    /// Never mutates `state.world` (caller commits one coalesced `EngineCommand::SplatPaintStroke` on mouse release).
    pub fn preview_paint_dab_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        local_dab: &PaintDab,
        style: &PaintStrokeStyle,
    ) -> usize {
        if self.mode.is_playing() {
            return 0;
        }
        let target = self.resolve_paint_target_entity(entity);
        let Some(&inst_idx) = self.entity_to_instance.get(&target) else {
            return 0;
        };
        if self.pool_splats_cpu.len() != self.pool.splat_instance_ids_cpu.len() {
            return 0;
        }
        let Some(start) = self
            .pool
            .splat_instance_ids_cpu
            .iter()
            .position(|&sid| sid == inst_idx)
        else {
            return 0;
        };
        let mut end = start;
        while end < self.pool.splat_instance_ids_cpu.len()
            && self.pool.splat_instance_ids_cpu[end] == inst_idx
        {
            end += 1;
        }
        if start >= end {
            return 0;
        }

        let Some(e) = self.state.world.hecs_entity(target) else {
            return 0;
        };
        let is_csg = self.state.world.ecs.get::<&CsgGroupComp>(e).is_ok();
        let csg_child_count = if is_csg {
            self.state
                .world
                .entity_ids()
                .iter()
                .filter(|&&cid| {
                    self.state.world.parent_of(cid) == Some(target)
                        && self.state.world.is_self_active(cid)
                        && self
                            .state
                            .world
                            .hecs_entity(cid)
                            .map(|ce| self.state.world.ecs.get::<&ProceduralSdfComp>(ce).is_ok())
                            .unwrap_or(false)
                })
                .count()
        } else {
            1
        };
        let slot_offset = csg_child_count.saturating_sub(1) as u16;
        let palette = self
            .state
            .world
            .ecs
            .get::<&SplatPaintLayerComp>(e)
            .ok()
            .map(|l| l.palette.clone())
            .unwrap_or_else(|| SplatPaintLayerComp::default().palette);
        let palette_len = palette.len().min(MAX_PAINT_PALETTE);
        let max_slot = slot_offset.saturating_add(palette_len as u16).min(2047);

        // Convert local_dab to world space if this Edit pool holds world-space MPM rest splats
        let is_world_live = self
            .pool
            .instances_cpu
            .get(inst_idx as usize)
            .map(|i| i.is_world_space_live())
            .unwrap_or(false);
        let eff_dab = if is_world_live {
            let model = self
                .state
                .world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            let wp = model.transform_point3(Vec3::from(local_dab.pos));
            let wn = if model.is_finite() && model.determinant().abs() > 1e-8 {
                model
                    .inverse()
                    .transpose()
                    .transform_vector3(Vec3::from(local_dab.normal))
                    .normalize_or_zero()
            } else {
                model
                    .transform_vector3(Vec3::from(local_dab.normal))
                    .normalize_or_zero()
            };
            let avg_s = ((model.x_axis.truncate().length()
                + model.y_axis.truncate().length()
                + model.z_axis.truncate().length())
                / 3.0)
                .max(1e-3);
            PaintDab {
                pos: wp.to_array(),
                normal: wn.to_array(),
                radius: local_dab.radius * avg_s,
            }
        } else {
            *local_dab
        };

        let base_copy: Option<Vec<SplatGpu>> = if style.blend == PaintBlendMode::Erase {
            let mut local_base: Option<Vec<SplatGpu>> = if let Some(rt) =
                resolve_entity_terrain_chunks(&self.state.world, target, &mut self.state.assets, true)
            {
                let mut v = Vec::new();
                for aid in &rt.chunk_asset_ids {
                    if let Some(a) = self.state.assets.get(*aid) {
                        v.extend_from_slice(&a.splats);
                    }
                }
                Some(v)
            } else if let Some(rv) = resolve_entity_destruct_bricks(
                &self.state.world,
                target,
                &mut self.state.assets,
                true,
            ) {
                let mut v = Vec::new();
                for aid in &rv.brick_asset_ids {
                    if let Some(a) = self.state.assets.get(*aid) {
                        v.extend_from_slice(&a.splats);
                    }
                }
                Some(v)
            } else {
                resolve_entity_unpainted_local_asset(
                    &self.state.world,
                    target,
                    &mut self.state.assets,
                    self.state.bake_resolution,
                )
                .and_then(|aid| self.state.assets.get(aid))
                .map(|a| {
                    let mut v = a.splats.clone();
                    let is_ext = self
                        .state
                        .world
                        .ecs
                        .get::<&SplatAssetRefComp>(e)
                        .is_ok();
                    if is_ext {
                        if let Ok(m) = self.state.world.ecs.get::<&PixelMaterialComp>(e) {
                            for s in &mut v {
                                apply_pixel_material_to_external_splat(s, &m);
                            }
                        }
                    }
                    v
                })
            };
            if let Some(ref mut v) = local_base {
                if v.len() > (end - start) {
                    local_base = None;
                } else if is_world_live {
                    let model = self
                        .state
                        .world
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    if !model.abs_diff_eq(Mat4::IDENTITY, 1e-5) {
                        for s in v.iter_mut() {
                            *s = s.transformed(model);
                        }
                    }
                }
            }
            local_base
        } else {
            None
        };

        let touched = apply_single_dab_incremental_with_offset(
            &mut self.pool_splats_cpu[start..end],
            base_copy.as_deref(),
            &eff_dab,
            style,
            slot_offset,
            max_slot,
        );
        if touched == 0 {
            return 0;
        }

        // Only now that splats actually changed, ensure GPU materials table & GpuInstance expose
        // a dedicated contiguous `[base_mat(s), ...palette]` with `INSTANCE_FLAG_PER_SPLAT_MAT`
        // (tracking ownership explicitly via `paint_preview_palette_ready` to prevent CSG aliasing!).
        let entity_has_committed_paint = self
            .state
            .world
            .ecs
            .get::<&SplatPaintLayerComp>(e)
            .ok()
            .map(|l| l.has_active_paint())
            .unwrap_or(false);
        let already_owned =
            entity_has_committed_paint || self.paint_preview_palette_ready.contains(&target);
        if !already_owned {
            if let Some(mut cur_inst) = self.pool.instances_cpu.get(inst_idx as usize).copied() {
                let cur_mat_base = cur_inst.material_id() as usize;
                let mut mats = self.pool.materials_cpu.clone();
                let new_base = mats.len() as u32;
                if is_csg {
                    for k in 0..csg_child_count.max(1) {
                        let mut m = mats.get(cur_mat_base + k).copied().unwrap_or_default();
                        m.packed_ext[2] &= 0xFFFF;
                        m.packed_ext[0] &= !(1u32 << 31);
                        mats.push(m);
                    }
                } else {
                    let mut base_m =
                        build_entity_material_gpu(&self.state.world, target).unwrap_or_default();
                    base_m.packed_ext[2] &= 0xFFFF;
                    base_m.packed_ext[0] &= !(1u32 << 31);
                    mats.push(base_m);
                }
                let (base_outline, palette_mode, pixel_override) = self
                    .state
                    .world
                    .ecs
                    .get::<&PixelMaterialComp>(e)
                    .map(|m| (m.outline_group_id, m.palette_mode as u8, m.pixel_override))
                    .unwrap_or((1, 0, false));
                for preset in palette.iter().take(MAX_PAINT_PALETTE) {
                    mats.push(preset.to_material_gpu(base_outline, palette_mode, pixel_override));
                }
                self.pool.upload_materials(device, queue, &mats);
                cur_inst.entity_id_flags[2] &= !INSTANCE_FLAG_TINT_OVERRIDE;
                cur_inst = cur_inst.with_material_id(new_base, true);
                self.pool.update_single_instance(queue, inst_idx, cur_inst);
                self.paint_preview_palette_ready.insert(target);
            }
        }

        self.pool
            .write_rest_splats_slice(queue, start, &self.pool_splats_cpu[start..end]);
        self.paint_preview_dirty = true;
        touched
    }

    /// Discard any uncommitted live paint preview mutations on GPU buffers by re-syncing from `state.world`.
    pub fn cancel_paint_preview(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.mode.is_playing() && self.paint_preview_dirty {
            self.sync_world_to_gpu(device, queue);
        }
    }

    /// Run Command/Sync stages of `EngineSchedule` (`Command -> Hierarchy -> AssetSync -> InstanceSync`).
    pub fn run_sync_schedule(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        extra_dirty: Option<DirtySet>,
    ) -> Result<Option<String>, String> {
        let mut sched = std::mem::take(&mut self.schedule);
        let res = sched.run_sync_stages(self, device, queue, extra_dirty);
        self.schedule = sched;
        res
    }

    /// Force-reload an external `VoxelRecipe::AssetRef` destructible voxel entity from disk/VFS,
    /// preserving its entity-level `palette` overrides and `sparse_overrides`.
    pub fn reload_destructible_voxel_asset(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
    ) -> Result<String, String> {
        if self.mode.is_playing() {
            return Err("Stop Play mode before reloading external voxel assets".to_string());
        }
        let e = self
            .state
            .world
            .hecs_entity(entity)
            .ok_or_else(|| format!("Entity {} not found", entity.0))?;
        let uri = {
            let dv = self
                .state
                .world
                .ecs
                .get::<&DestructibleVoxelComp>(e)
                .map_err(|_| format!("Entity {} has no DestructibleVoxelComp", entity.0))?;
            dv.external_asset_spec()
                .map(|(u, _, _)| u.to_string())
                .ok_or_else(|| "Entity destructible recipe is not an external AssetRef".to_string())?
        };
        self.state.assets.invalidate_voxel_asset_cache(Some(&uri));
        {
            let mut dv = self
                .state
                .world
                .ecs
                .get::<&mut DestructibleVoxelComp>(e)
                .map_err(|_| format!("Entity {} has no DestructibleVoxelComp", entity.0))?;
            dv.clear_resolved_asset();
            self.state.assets.hydrate_destructible_comp(&mut dv)?;
            dv.ensure_volume();
        }
        self.sync_world_to_gpu(device, queue);
        let msg = format!("Reloaded external voxel asset '{uri}' on entity #{}", entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Bake any destructible voxel entity (including external `AssetRef` or built-in presets)
    /// into a self-contained inline `VoxelRecipe::SparseCompressed` via Undoable `PatchEntity`.
    pub fn bake_destructible_voxel_inline(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
    ) -> Result<String, String> {
        if self.mode.is_playing() {
            return Err("Stop Play mode before baking destructible voxels inline".to_string());
        }
        let mut baked_dv = {
            let e = self
                .state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let mut dv: DestructibleVoxelComp = {
                let dv_ref = self
                    .state
                    .world
                    .ecs
                    .get::<&DestructibleVoxelComp>(e)
                    .map_err(|_| format!("Entity {} has no DestructibleVoxelComp", entity.0))?;
                (*dv_ref).clone()
            };
            if dv.needs_asset_hydration().is_some() {
                self.state.assets.hydrate_destructible_comp(&mut dv)?;
            }
            dv.bake_to_inline_compressed();
            dv
        };
        let solids = baked_dv.ensure_volume().solid_count();
        let patch = engine_ecs::world::EntityPatch::default()
            .with_set("destructible_voxel", &baked_dv);
        self.execute_command(
            device,
            queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity { id: entity, patch },
            None,
        )?;
        let msg = format!(
            "Baked entity #{} into inline SparseCompressed ({solids} solid voxels)",
            entity.0
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn sync_world_to_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.bump_scene_epoch();
        if let Err(e) = engine_scene::scene_doc::expand_prefab_refs_in_world(
            &mut self.state.world,
            self.project.vfs.as_ref(),
        ) {
            log::warn!("PrefabRefComp expansion warning: {e}");
        }
        self.edit_anim_preview_active = false;
        self.edit_anim_preview_bones.clear();
        self.pending_mpm_rest_instance_restore = false;
        self.prev_kinematic_collider_pos.clear();
        self.paint_preview_palette_ready.clear();
        self.paint_preview_dirty = false;
        self.active_spxg_streams.clear();
        self.spxg_stream_stats = SpxgStreamRuntimeStats::default();
        self.spxg_stream_started_at = None;
        self.spxg_last_gi_milestone_pct = 0;
        self.pending_spxg_milestone_refresh = false;
        self.pending_spxg_gi_burst = 0;
        self.cached_world_bounds = None;
        self.chem_rgba_scratch.clear();
        // Warm TerrainComp & DestructibleVoxelComp caches once per scene/edit rebuild so Studio
        // brush raycasts, Inspector stats, and GPU baking hit zero-copy `*_cow()` at 60 FPS.
        for (_, tc) in self
            .state
            .world
            .ecs
            .query_mut::<&mut engine_terrain::TerrainComp>()
        {
            tc.ensure_grid();
        }
        hydrate_world_destructibles(&mut self.state.world, &mut self.state.assets, false);
        for (_, dv) in self
            .state
            .world
            .ecs
            .query_mut::<&mut DestructibleVoxelComp>()
        {
            dv.ensure_volume();
        }
        if world_has_mpm(&self.state.world) {
            self.entity_to_material.clear();
            self.instance_local_bounds.clear();
            let (wb, meta) = rebuild_mpm_from_world_with_assets(
                &mut self.mpm,
                device,
                queue,
                &self.state.world,
                Some(&mut self.state.assets),
                Some(self.state.bake_resolution),
                &mut self.pool,
            );
            self.entity_to_instance = meta.entity_to_instance.clone();
            self.entity_to_material.clear();
            for (&eid, &inst_idx) in &self.entity_to_instance {
                if let Some(inst) = self.pool.instances_cpu.get(inst_idx as usize) {
                    let mat_slot = inst.material_id();
                    let is_per_splat = (inst.entity_id_flags[2]
                        & engine_gpu::splat_pool::INSTANCE_FLAG_PER_SPLAT_MAT)
                        != 0;
                    if mat_slot > 0 && !is_per_splat {
                        self.entity_to_material.insert(eid, mat_slot);
                    }
                }
            }
            self.cached_world_bounds = None;
            if self.mpm.particle_count() > 0 {
                // Mark MPM-owned world-live instances as dynamic shadow casters so static
                // architecture shadows remain cached while MPM particles cast live overlay shadows.
                let live_inst_indices: Vec<u32> = self
                    .pool
                    .instances_cpu
                    .iter()
                    .enumerate()
                    .filter_map(|(i, inst)| {
                        if inst.is_world_space_live() {
                            Some(i as u32)
                        } else {
                            None
                        }
                    })
                    .collect();
                for inst_idx in live_inst_indices {
                    self.pool.mark_instance_dynamic_shadow(inst_idx);
                }
            }
            let bindings = meta.skinned_bindings.clone();
            self.upload_skin_bindings(device, queue, &bindings);
            let trail_bindings = meta.terrain_trail_bindings.clone();
            self.upload_terrain_trail_bindings(device, &trail_bindings);
            let chem_bindings = meta.chemistry_surface_bindings.clone();
            self.upload_chemistry_surface_bindings(device, &chem_bindings);
            let wind_bindings = meta.wind_foliage_bindings.clone();
            self.upload_wind_foliage_bindings_filtered(device, &wind_bindings, &wb.splats);
            self.sync_semantic_motion_bindings_with_splats(device, &wb.splats);
            self.mpm_meta = Some(meta);
            self.state
                .set_scene_metrics(wb.bounds_min, wb.bounds_max, wb.splats.len());
            self.pool_splats_cpu = wb.splats;
        } else {
            self.mpm.clear();
            self.mpm_meta = None;
            if !self.try_start_spxg_v2_streaming(device, queue) {
                let mut assembled = assemble_scene_instances(
                    &self.state.world,
                    &mut self.state.assets,
                    Some(self.state.bake_resolution),
                );
                self.active_hlod_manifest = self.load_hlod_manifest_for_world(&self.state.world);
                self.broken_hlod_cells.clear();
                if let Some(ref manifest) = self.active_hlod_manifest {
                    engine_scene::hlod::mount_hlod_manifest_into_assembled(
                        &mut assembled,
                        &mut self.state.assets,
                        manifest,
                    );
                }
                self.hlod_cell_bindings = std::mem::take(&mut assembled.hlod_cell_bindings);
                self.pool.upload_rest_instanced(
                    device,
                    queue,
                    &assembled.local_splats,
                    &assembled.splat_instance_ids,
                    &assembled.instances,
                );
                self.apply_assembled_lod_specs(queue, &assembled.instance_lod_specs);
                self.pool
                    .upload_materials(device, queue, &assembled.materials);
                self.pool.upload_sh_sideband(
                    device,
                    queue,
                    &assembled.sh_coeffs_u32,
                    &assembled.sh_instance_meta,
                    assembled.sh_splat_count,
                );
                self.pool.upload_pbr_sideband(
                    device,
                    queue,
                    &assembled.pbr_sideband_u32,
                    &assembled.pbr_instance_meta,
                    assembled.pbr_splat_count,
                );
                self.pool.upload_gstex_sideband(
                    device,
                    queue,
                    &assembled.gstex_uvs,
                    &assembled.gstex_instance_meta,
                    assembled.gstex_atlas_dim,
                    &assembled.gstex_layers,
                    assembled.gstex_splat_count,
                );
                self.upload_skin_bindings(device, queue, &assembled.skinned_bindings);
                self.upload_terrain_trail_bindings(device, &assembled.terrain_trail_bindings);
                self.upload_chemistry_surface_bindings(device, &assembled.chemistry_surface_bindings);
                self.upload_wind_foliage_bindings_filtered(
                    device,
                    &assembled.wind_foliage_bindings,
                    &assembled.local_splats,
                );
                self.state.set_scene_metrics(
                    assembled.bounds_min,
                    assembled.bounds_max,
                    assembled.local_splats.len(),
                );
                self.pool_splats_cpu = assembled.local_splats;
                self.instance_local_bounds = assembled.instance_local_bounds;
                self.entity_to_instance = assembled.entity_to_instance;
                self.entity_extra_instances = assembled.entity_extra_instances;
                self.sync_semantic_motion_bindings(device);
                self.entity_to_material = assembled.entity_to_material;
                self.dynamic_splat_ranges = assembled
                    .dynamic_splat_bindings
                    .into_iter()
                    .map(|b| (b.entity_id, (b.splat_offset, b.capacity)))
                    .collect();
                self.dynamic_splat_active_counts.clear();
            }
        }
        if find_active_chemistry_entity(&self.state.world).is_none() {
            self.chemistry_surface.deactivate_and_restore();
        }
        if self.mode.is_playing() {
            let mut pw = clone_play_world_initialized(&self.state.world);
            self.audio.reset_play_session();
            sync_audio_bank_for_play(&mut pw, &mut self.audio);
            self.play_world = Some(pw);
            self.scripts.reset_for_play();
            self.env_status_tags.clear();
            self.char_move_holds.clear();
            self.pending_rest_to_live_copy = true;
            self.pending_mpm_reset = true;
            self.pending_anim_init_pose = true;
            self.wildfire_accum_dt = 0.10;
            self.chem_rgba_scratch.clear();
        } else {
            self.pool.set_use_live(false);
        }
    }

    /// Snapshot of M5 `SPXG v2` coarse-first startup streaming telemetry.
    pub fn spxg_stream_stats(&self) -> &SpxgStreamRuntimeStats {
        &self.spxg_stream_stats
    }

    /// Attempt to start M5 coarse-first progressive `SPXG v2` streaming for pure `.spxg2`
    /// `SplatAssetRefComp` scenes (1..N entities, e.g. Bistro 4.23M or Sponza 5×assets = 3.92M).
    /// Returns `true` when streaming initialized (coarse root already live on GPU in ~15 ms!),
    /// or `false` to fall back cleanly to synchronous `assemble_scene_instances`.
    fn try_start_spxg_v2_streaming(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        let t_start = engine_core::time::Instant::now();
        let cam_world = self.state.camera.eye_position();
        let mut candidates: Vec<(EntityId, String, Mat4)> = Vec::new();

        for &eid in self.state.world.entity_ids() {
            let Some(e) = self.state.world.hecs_entity(eid) else {
                continue;
            };
            let has_asset_ref = self
                .state
                .world
                .ecs
                .get::<&SplatAssetRefComp>(e)
                .map(|r| r.source_uri.as_deref().is_some_and(|u| !u.trim().is_empty()))
                .unwrap_or(false);
            // Any procedural/dynamic/destructible/terrain/skinned/painted geometry uses standard assembly.
            // Note: entities with an explicit `SplatAssetRefComp` override fallback `ProceduralSdfComp`
            // (matching `resolve_entity_local_asset` precedence used by Bistro & Sponza showcase scenes).
            if (!has_asset_ref && self.state.world.ecs.get::<&ProceduralSdfComp>(e).is_ok())
                || self.state.world.ecs.get::<&TerrainComp>(e).is_ok()
                || self.state.world.ecs.get::<&DestructibleVoxelComp>(e).is_ok()
                || self.state.world.ecs.get::<&SpriteExtrudeComp>(e).is_ok()
                || self.state.world.ecs.get::<&CsgGroupComp>(e).is_ok()
                || self
                    .state
                    .world
                    .ecs
                    .get::<&engine_ecs::components::DynamicSplatComp>(e)
                    .is_ok()
            {
                return false;
            }
            if let Ok(paint) = self.state.world.ecs.get::<&SplatPaintLayerComp>(e) {
                if paint.has_active_paint() {
                    return false;
                }
            }
            if let Ok(sk) = self.state.world.ecs.get::<&SkeletonComp>(e) {
                if sk.skinned {
                    return false;
                }
            }
            if let Ok(asset_ref) = self.state.world.ecs.get::<&SplatAssetRefComp>(e) {
                let uri = asset_ref.source_uri.as_deref().map(str::trim).unwrap_or("");
                if uri.is_empty() {
                    continue;
                }
                let model = self
                    .state
                    .world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                candidates.push((eid, uri.to_string(), model));
            }
        }

        if candidates.is_empty() {
            return false;
        }

        // Deduplicate unique SPXG v2 sources BEFORE opening files, then open unique sources in
        // parallel on native (slashes multi-asset modular city TTFF by 4-6x!).
        struct PendingUriGroup {
            disk_path: std::path::PathBuf,
            is_disk_file: bool,
            raw_bytes: Option<Arc<[u8]>>,
            entity_refs: Vec<(EntityId, Mat4, Vec3, [i32; 3])>,
        }
        struct OpenedUniqueSource {
            streamer: SpxgV2Streamer,
            entity_refs: Vec<(EntityId, Mat4)>,
        }
        let open_t0 = engine_core::time::Instant::now();
        let mut pending_groups: Vec<PendingUriGroup> = Vec::new();
        let mut group_by_uri: HashMap<String, usize> = HashMap::new();
        let mut group_by_canon: HashMap<String, usize> = HashMap::new();

        for (eid, uri, model) in &candidates {
            let axis_scale = Vec3::new(
                model.x_axis.truncate().length().max(1e-4),
                model.y_axis.truncate().length().max(1e-4),
                model.z_axis.truncate().length().max(1e-4),
            );
            let axis_key = [
                (axis_scale.x * 100.0).round() as i32,
                (axis_scale.y * 100.0).round() as i32,
                (axis_scale.z * 100.0).round() as i32,
            ];
            // O(1) URI fast path avoids repeating `resolve_uri_path` + Win32 `stat()` syscalls
            // 10,000 times for repeated instances of the same asset!
            if let Some(&g_idx) = group_by_uri.get(uri) {
                pending_groups[g_idx]
                    .entity_refs
                    .push((*eid, *model, axis_scale, axis_key));
                continue;
            }
            let disk_path = self.state.assets.resolve_uri_path(uri);
            let is_disk_file = disk_path.is_file();
            let canon_key = if is_disk_file {
                disk_path.to_string_lossy().to_string()
            } else {
                uri.clone()
            };
            if let Some(&g_idx) = group_by_canon.get(&canon_key) {
                group_by_uri.insert(uri.clone(), g_idx);
                pending_groups[g_idx]
                    .entity_refs
                    .push((*eid, *model, axis_scale, axis_key));
                continue;
            }
            // Note: disk SPXG v2 magic validation happens inside the parallel `open_path_with_mode`
            // (eliminating a redundant synchronous `File::open` per unique asset!).
            let raw_bytes = if is_disk_file {
                None
            } else if let Ok(bytes) = self.state.assets.read_raw_uri_bytes(uri) {
                if !is_spxg_v2_bytes(&bytes) {
                    return false;
                }
                Some(Arc::from(bytes.into_boxed_slice()))
            } else {
                return false;
            };
            let g_idx = pending_groups.len();
            pending_groups.push(PendingUriGroup {
                disk_path,
                is_disk_file,
                raw_bytes,
                entity_refs: vec![(*eid, *model, axis_scale, axis_key)],
            });
            group_by_uri.insert(uri.clone(), g_idx);
            group_by_canon.insert(canon_key, g_idx);
        }

        // GPU-03 small-asset policy: in multi-asset modular scenes (>= 8 unique SPXG v2 sources),
        // defer small assets (<= 2,048 leaf splats) to background LOD 0 direct-leaf streaming so
        // Frame 0 coarse/leaf stays ~6.5% and TTFF stays minimal with zero parent splat bloat!
        // In smaller scenes, small multi-LOD assets load LOD 0 leaves immediately (still zero parent bloat).
        let open_mode = if pending_groups.len() >= 8 {
            SpxgV2OpenMode::DeferredSmallLeaf
        } else {
            SpxgV2OpenMode::DirectLeafSmall
        };

        let open_one_group = |grp: &PendingUriGroup| -> Option<Vec<OpenedUniqueSource>> {
            let (_, first_model, first_scale, first_axis_key) = grp.entity_refs[0];
            let inv_m = first_model.inverse();
            let local_cam = if inv_m.is_finite() {
                inv_m.transform_point3(cam_world)
            } else {
                cam_world
            };
            let open_variant = |cam: Vec3, scale: Vec3| -> Option<SpxgV2Streamer> {
                if grp.is_disk_file {
                    SpxgV2Streamer::open_path_with_mode(&grp.disk_path, cam, scale, open_mode).ok()
                } else {
                    let bytes = grp.raw_bytes.as_ref()?;
                    SpxgV2Streamer::open_bytes_with_mode(Arc::clone(bytes), cam, scale, open_mode)
                        .ok()
                }
            };
            let primary = open_variant(local_cam, first_scale)?;
            let is_kd_split = (primary.meta.header.flags & SPXG_V2_FLAG_KD_SPLIT) != 0;
            if is_kd_split || grp.entity_refs.len() == 1 {
                let refs = grp.entity_refs.iter().map(|&(e, m, _, _)| (e, m)).collect();
                return Some(vec![OpenedUniqueSource {
                    streamer: primary,
                    entity_refs: refs,
                }]);
            }
            // Legacy non-KD-split `.spxg2`: partition entity refs by quantized `axis_scale`.
            let mut primary_refs = Vec::new();
            let mut extra_buckets: Vec<([i32; 3], Vec3, Vec<(EntityId, Mat4)>)> = Vec::new();
            for &(eid, model, scale, akey) in &grp.entity_refs {
                if akey == first_axis_key {
                    primary_refs.push((eid, model));
                } else if let Some(b) = extra_buckets.iter_mut().find(|b| b.0 == akey) {
                    b.2.push((eid, model));
                } else {
                    extra_buckets.push((akey, scale, vec![(eid, model)]));
                }
            }
            let mut out = Vec::with_capacity(1 + extra_buckets.len());
            out.push(OpenedUniqueSource {
                streamer: primary,
                entity_refs: primary_refs,
            });
            for (_akey, scale, refs) in extra_buckets {
                let inv = refs[0].1.inverse();
                let lcam = if inv.is_finite() {
                    inv.transform_point3(cam_world)
                } else {
                    cam_world
                };
                let st = open_variant(lcam, scale)?;
                out.push(OpenedUniqueSource {
                    streamer: st,
                    entity_refs: refs,
                });
            }
            Some(out)
        };

        let mut opened_groups: Vec<Option<Vec<OpenedUniqueSource>>> =
            (0..pending_groups.len()).map(|_| None).collect();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let threads = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .min(8);
            if threads > 1 && pending_groups.len() >= 4 {
                let per_thread = pending_groups.len().div_ceil(threads);
                let groups_ref = &pending_groups;
                std::thread::scope(|s| {
                    let mut offset = 0usize;
                    for slice in opened_groups.chunks_mut(per_thread) {
                        let start = offset;
                        offset += slice.len();
                        s.spawn(move || {
                            for (i, dst) in slice.iter_mut().enumerate() {
                                *dst = open_one_group(&groups_ref[start + i]);
                            }
                        });
                    }
                });
            } else {
                for (grp, dst) in pending_groups.iter().zip(opened_groups.iter_mut()) {
                    *dst = open_one_group(grp);
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            for (grp, dst) in pending_groups.iter().zip(opened_groups.iter_mut()) {
                *dst = open_one_group(grp);
            }
        }
        let mut opened_sources: Vec<OpenedUniqueSource> = Vec::with_capacity(pending_groups.len());
        for opt in opened_groups {
            let Some(mut list) = opt else {
                return false;
            };
            opened_sources.append(&mut list);
        }
        let _ = pending_groups;
        let ttff_open_ms = open_t0.elapsed().as_secs_f32() * 1000.0;
        let upload_t0 = engine_core::time::Instant::now();

        let any_instanced = opened_sources.iter().any(|s| s.entity_refs.len() > 1);
        let phys_all_splats: u64 = opened_sources
            .iter()
            .map(|s| s.streamer.meta.header.total_splats as u64)
            .sum();
        let phys_all_chunks: u64 = opened_sources
            .iter()
            .map(|s| s.streamer.meta.header.total_chunks as u64)
            .sum();
        let logical_all_splats: u64 = opened_sources
            .iter()
            .map(|s| (s.streamer.meta.header.total_splats as u64) * (s.entity_refs.len() as u64))
            .sum();
        let logical_all_chunks: u64 = opened_sources
            .iter()
            .map(|s| (s.streamer.meta.header.total_chunks as u64) * (s.entity_refs.len() as u64))
            .sum();
        let logical_leaf_chunks: u64 = opened_sources
            .iter()
            .map(|s| {
                (s.streamer.meta.header.leaf_chunk_count as u64) * (s.entity_refs.len() as u64)
            })
            .sum();

        let max_cap = GpuSplatPool::max_splat_capacity(device) as u64;
        if max_cap > 0 {
            if any_instanced {
                if phys_all_splats > max_cap {
                    log::warn!(
                        "SPXG v2 unique physical splats ({phys_all_splats}) exceed GPU pool capacity {max_cap}; falling back to synchronous full-leaf load"
                    );
                    return false;
                }
            } else if phys_all_splats > max_cap || phys_all_chunks.saturating_mul(256) > max_cap {
                log::warn!(
                    "SPXG v2 multi-LOD total ({phys_all_splats} splats, {phys_all_chunks} chunks) exceeds GPU pool capacity {max_cap}; falling back to synchronous full-leaf load"
                );
                return false;
            }
        }

        let total_entities_ref: usize = opened_sources.iter().map(|s| s.entity_refs.len()).sum();
        let mut materials = vec![engine_splat::types::MaterialGpu::default()];
        let mut instances = Vec::with_capacity(total_entities_ref);
        let mut instance_local_bounds = Vec::with_capacity(total_entities_ref);
        let mut entity_to_instance = HashMap::with_capacity(total_entities_ref);
        let mut entity_to_material = HashMap::with_capacity(total_entities_ref);

        let phys_coarse_total: usize = opened_sources
            .iter()
            .map(|s| s.streamer.coarse_splats.len())
            .sum();
        let any_stream_has_pbr = opened_sources
            .iter()
            .any(|s| !s.streamer.pbr_sideband.is_empty());
        let any_stream_has_gstex = opened_sources.iter().any(|s| !s.streamer.gstex.is_empty());
        let mut coarse_splats = Vec::with_capacity(phys_coarse_total);
        let mut coarse_inst_ids = Vec::with_capacity(phys_coarse_total);
        let mut coarse_pbr_words: Vec<u32> = if any_stream_has_pbr {
            Vec::with_capacity(phys_coarse_total)
        } else {
            Vec::new()
        };
        let mut coarse_gstex_uvs: Vec<SplatGstexUvGpu> = if any_stream_has_gstex {
            Vec::with_capacity(phys_coarse_total)
        } else {
            Vec::new()
        };
        let mut gstex_atlas_dim: u32 = 0;
        let mut gstex_layers: Vec<GstexMaterialLayer> = Vec::new();
        let mut pbr_instance_meta: Vec<PbrInstanceMetaGpu> = Vec::with_capacity(total_entities_ref);
        let mut gstex_instance_meta: Vec<GstexInstanceMetaGpu> =
            Vec::with_capacity(total_entities_ref);

        // Per-source metadata needed for either flat or instanced pool init
        struct PreparedSourceInit {
            streamer: SpxgV2Streamer,
            splat_offset: u32,
            coarse_chunk_sizes: Vec<u16>,
            coarse_chunk_bounds: Vec<([f32; 3], [f32; 3])>,
            instance_refs: Vec<engine_gpu::splat_pool::InstancedSourceRef>,
            inv_models: Vec<Mat4>,
            boundary_ordered: bool,
            completed: bool,
        }
        let mut prepared_sources: Vec<PreparedSourceInit> = Vec::with_capacity(opened_sources.len());
        let mut coarse_chunk_specs_flat: Vec<(u32, u16)> = Vec::new();

        let mut phys_leaf_splats = 0u32;
        let mut logical_leaf_splats = 0u32;
        let mut phys_coarse_chunks = 0u32;
        let mut logical_coarse_chunks = 0u32;
        let mut logical_coarse_splats = 0u32;
        let mut all_boundary_ordered = true;

        for src in opened_sources {
            let streamer = src.streamer;
            let hdr = streamer.meta.header;
            let has_embedded_mats = !streamer.meta.materials.is_empty();
            let shared_embedded_mat_base = if has_embedded_mats {
                let base = materials.len() as u32;
                materials.extend_from_slice(&streamer.meta.materials);
                Some(base)
            } else {
                None
            };
            let has_pbr = !streamer.pbr_sideband.is_empty()
                && (hdr.flags & SPXG_V2_FLAG_HAS_PBR_SIDEBAND) != 0;
            let has_gstex = !streamer.gstex.is_empty()
                && (hdr.flags & SPXG_V2_FLAG_HAS_GSTEX) != 0
                && (gstex_atlas_dim == 0 || gstex_atlas_dim == streamer.gstex.atlas_dim)
                && gstex_layers.len() + streamer.gstex.layers.len() <= 128;
            let shared_gstex_layer_offset = if has_gstex {
                let layer_offset = gstex_layers.len() as u32;
                if gstex_atlas_dim == 0 {
                    gstex_atlas_dim = streamer.gstex.atlas_dim;
                }
                gstex_layers.extend(streamer.gstex.layers.iter().cloned());
                Some(layer_offset)
            } else {
                None
            };

            let mut instance_refs: Vec<engine_gpu::splat_pool::InstancedSourceRef> =
                Vec::with_capacity(src.entity_refs.len());
            let mut inv_models: Vec<Mat4> = Vec::with_capacity(src.entity_refs.len());
            let mut canonical_blas_sig: Option<(bool, u32, [u8; 64], u32, [u32; 4])> = None;

            for (eid, model) in src.entity_refs {
                let (mat_base, per_splat_mat, mat_bytes) = if let Some(base) = shared_embedded_mat_base {
                    entity_to_material.insert(eid, base);
                    (base, true, [0u8; 64])
                } else {
                    let m = build_entity_material_gpu(&self.state.world, eid).unwrap_or_default();
                    let mut mb = [0u8; 64];
                    mb.copy_from_slice(bytemuck::bytes_of(&m));
                    let base = materials.len() as u32;
                    materials.push(m);
                    entity_to_material.insert(eid, base);
                    (base, false, mb)
                };

                let Some(mut inst) = build_entity_gpu_instance_with_mat(
                    &self.state.world,
                    eid,
                    mat_base,
                    per_splat_mat,
                ) else {
                    continue;
                };
                if (hdr.flags & SPXG_V2_FLAG_OCT12_NORMALS) != 0 {
                    inst.entity_id_flags[2] |= INSTANCE_FLAG_OCT12_NORMALS;
                }
                if has_pbr {
                    inst.entity_id_flags[2] |= INSTANCE_FLAG_HAS_PBR_SIDEBAND;
                }
                if has_gstex {
                    inst.entity_id_flags[2] |= INSTANCE_FLAG_HAS_GSTEX;
                }

                // Compare BLAS-affecting instance signature (by value for per-entity MaterialGpu) so
                // identical instances share 1 GPU micro-BVH while preserving per-entity editable material slots!
                let blas_flag_mask = INSTANCE_FLAG_TINT_OVERRIDE
                    | INSTANCE_FLAG_MAT_OVERRIDE
                    | INSTANCE_FLAG_PER_SPLAT_MAT
                    | INSTANCE_FLAG_OCT12_NORMALS
                    | INSTANCE_FLAG_NO_SHADOW
                    | INSTANCE_FLAG_NO_GI
                    | INSTANCE_FLAG_VOLUMETRIC_MEDIA;
                let sig = (
                    per_splat_mat,
                    if per_splat_mat { inst.entity_id_flags[3] } else { 0 },
                    mat_bytes,
                    inst.entity_id_flags[2] & blas_flag_mask,
                    [
                        inst.tint_material[0].to_bits(),
                        inst.tint_material[1].to_bits(),
                        inst.tint_material[2].to_bits(),
                        inst.tint_material[3].to_bits(),
                    ],
                );
                let share_blas = match canonical_blas_sig {
                    None => {
                        canonical_blas_sig = Some(sig);
                        true
                    }
                    Some(csig) => csig == sig,
                };

                let inst_idx = instances.len() as u32;
                instances.push(inst);
                pbr_instance_meta.push(if has_pbr {
                    PbrInstanceMetaGpu {
                        word_offset: 0,
                        splat_count: phys_all_splats as u32,
                        base_splat: 0,
                        flags: 1,
                    }
                } else {
                    PbrInstanceMetaGpu::default()
                });
                gstex_instance_meta.push(if let Some(layer_offset) = shared_gstex_layer_offset {
                    GstexInstanceMetaGpu {
                        uv_offset: 0,
                        splat_count: phys_all_splats as u32,
                        base_splat: 0,
                        layer_flags: (layer_offset & 0xFFFF) | (1u32 << 16),
                    }
                } else {
                    GstexInstanceMetaGpu::default()
                });
                instance_local_bounds
                    .push((Vec3::from(hdr.bounds_min), Vec3::from(hdr.bounds_max)));
                entity_to_instance.insert(eid, inst_idx);
                instance_refs.push(engine_gpu::splat_pool::InstancedSourceRef {
                    instance_idx: inst_idx,
                    share_blas,
                });
                let inv_model = if model.determinant().abs() > 1e-6 {
                    model.inverse()
                } else {
                    Mat4::IDENTITY
                };
                inv_models.push(inv_model);
            }

            if instance_refs.is_empty() {
                continue;
            }

            let boundary_ordered = (hdr.flags & SPXG_V2_FLAG_BOUNDARY_ORDERED) != 0;
            if !boundary_ordered {
                all_boundary_ordered = false;
            }

            let splat_offset = coarse_splats.len() as u32;
            let canonical_inst = instance_refs[0].instance_idx;
            let coarse_c_count = hdr.coarse_chunk_count as usize;
            let mut coarse_chunk_sizes = Vec::with_capacity(coarse_c_count);
            let mut coarse_chunk_bounds = Vec::with_capacity(coarse_c_count);
            for c_idx in 0..coarse_c_count {
                let ce = &streamer.meta.chunks[c_idx];
                coarse_chunk_sizes.push(ce.splat_count());
                coarse_chunk_bounds.push((ce.aabb_min, ce.aabb_max));
                if !any_instanced {
                    coarse_chunk_specs_flat.push((canonical_inst, ce.splat_count()));
                }
            }
            coarse_splats.extend_from_slice(&streamer.coarse_splats);
            coarse_inst_ids.resize(coarse_splats.len(), canonical_inst);
            if any_stream_has_pbr {
                if has_pbr && streamer.pbr_sideband.len() >= streamer.coarse_splats.len() {
                    coarse_pbr_words
                        .extend_from_slice(&streamer.pbr_sideband[..streamer.coarse_splats.len()]);
                } else {
                    coarse_pbr_words.resize(coarse_splats.len(), 0);
                }
            }
            if any_stream_has_gstex {
                if has_gstex && streamer.gstex.uvs.len() >= streamer.coarse_splats.len() {
                    coarse_gstex_uvs
                        .extend_from_slice(&streamer.gstex.uvs[..streamer.coarse_splats.len()]);
                } else {
                    coarse_gstex_uvs.resize(coarse_splats.len(), SplatGstexUvGpu::default());
                }
            }

            let ref_n = instance_refs.len() as u32;
            phys_leaf_splats = phys_leaf_splats.saturating_add(hdr.leaf_splat_count);
            logical_leaf_splats =
                logical_leaf_splats.saturating_add(hdr.leaf_splat_count.saturating_mul(ref_n));
            phys_coarse_chunks = phys_coarse_chunks.saturating_add(hdr.coarse_chunk_count);
            logical_coarse_chunks =
                logical_coarse_chunks.saturating_add(hdr.coarse_chunk_count.saturating_mul(ref_n));
            logical_coarse_splats = logical_coarse_splats
                .saturating_add((streamer.coarse_splats.len() as u32).saturating_mul(ref_n));
            let completed = streamer.is_complete();
            prepared_sources.push(PreparedSourceInit {
                streamer,
                splat_offset,
                coarse_chunk_sizes,
                coarse_chunk_bounds,
                instance_refs,
                inv_models,
                boundary_ordered,
                completed,
            });
        }

        if instances.is_empty() || prepared_sources.is_empty() {
            return false;
        }

        let (bmin, bmax) = compute_instances_world_bounds(&instances, &instance_local_bounds);
        let mut active_streams: Vec<ActiveSpxgV2Stream> = Vec::with_capacity(prepared_sources.len());

        if any_instanced {
            let specs: Vec<engine_gpu::splat_pool::InstancedCoarseSourceSpec<'_>> = prepared_sources
                .iter()
                .map(|p| {
                    let h = p.streamer.meta.header;
                    engine_gpu::splat_pool::InstancedCoarseSourceSpec {
                        splat_offset: p.splat_offset,
                        total_chunks: h.total_chunks,
                        source_bounds: (h.bounds_min, h.bounds_max),
                        chunk_sizes: &p.coarse_chunk_sizes,
                        chunk_bounds: &p.coarse_chunk_bounds,
                        instance_refs: &p.instance_refs,
                        boundary_ordered: p.boundary_ordered,
                    }
                })
                .collect();
            let visible_slot_cap = (logical_leaf_chunks.saturating_mul(256))
                .max(phys_all_splats)
                .min(u32::MAX as u64) as u32;
            let coarse_bases_per_src = self.pool.init_streaming_coarse_pool_instanced(
                device,
                queue,
                phys_all_splats as u32,
                logical_all_chunks.min(u32::MAX as u64) as u32,
                visible_slot_cap,
                &coarse_splats,
                &coarse_inst_ids,
                &specs,
                &instances,
                &materials,
                Some((bmin.to_array(), bmax.to_array())),
            );
            let mut coarse_lod_stamps: Vec<(u32, u8, u8, bool, f32, f32, [f32; 4])> = Vec::new();
            for (p, coarse_bases) in prepared_sources.into_iter().zip(coarse_bases_per_src) {
                let mut chunk_to_gpu_cluster =
                    vec![u32::MAX; p.streamer.meta.header.total_chunks as usize];
                let is_tree_lod = p.streamer.meta.header.max_lod > 0;
                let ref_n = p.instance_refs.len() as u32;
                for (ci, base_cid) in coarse_bases.into_iter().enumerate() {
                    if ci < chunk_to_gpu_cluster.len() {
                        chunk_to_gpu_cluster[ci] = base_cid;
                        if base_cid != u32::MAX {
                            let lod_lvl = p.streamer.meta.chunks[ci].lod_level();
                            let err = p.streamer.chunk_lod_errors.get(ci).copied().unwrap_or_default();
                            for r in 0..ref_n {
                                coarse_lod_stamps.push((
                                    base_cid + r,
                                    lod_lvl,
                                    0,
                                    is_tree_lod,
                                    err.self_error,
                                    err.parent_error,
                                    err.parent_sphere,
                                ));
                            }
                        }
                    }
                }
                active_streams.push(ActiveSpxgV2Stream {
                    instance_refs: p.instance_refs,
                    inv_models: p.inv_models,
                    streamer: p.streamer,
                    chunk_to_gpu_cluster,
                    boundary_ordered: p.boundary_ordered,
                    completed: p.completed,
                });
            }
            self.pool.stamp_cluster_lod_metadata(queue, &coarse_lod_stamps);
        } else {
            self.pool.init_streaming_coarse_pool_multi(
                device,
                queue,
                phys_all_splats as u32,
                phys_all_chunks as u32,
                &coarse_splats,
                &coarse_inst_ids,
                &coarse_chunk_specs_flat,
                &instances,
                &materials,
                Some((bmin.to_array(), bmax.to_array())),
                all_boundary_ordered,
            );
            let mut coarse_lod_stamps: Vec<(u32, u8, u8, bool, f32, f32, [f32; 4])> = Vec::new();
            let mut gpu_cid_cursor = 0u32;
            for p in prepared_sources {
                let total_c = p.streamer.meta.header.total_chunks as usize;
                let coarse_c = p.streamer.meta.header.coarse_chunk_count as usize;
                let is_tree_lod = p.streamer.meta.header.max_lod > 0;
                let mut chunk_to_gpu_cluster = vec![u32::MAX; total_c];
                for ci in 0..coarse_c {
                    chunk_to_gpu_cluster[ci] = gpu_cid_cursor;
                    let lod_lvl = p.streamer.meta.chunks[ci].lod_level();
                    let err = p.streamer.chunk_lod_errors.get(ci).copied().unwrap_or_default();
                    coarse_lod_stamps.push((
                        gpu_cid_cursor,
                        lod_lvl,
                        0,
                        is_tree_lod,
                        err.self_error,
                        err.parent_error,
                        err.parent_sphere,
                    ));
                    gpu_cid_cursor += 1;
                }
                active_streams.push(ActiveSpxgV2Stream {
                    instance_refs: p.instance_refs,
                    inv_models: p.inv_models,
                    streamer: p.streamer,
                    chunk_to_gpu_cluster,
                    boundary_ordered: p.boundary_ordered,
                    completed: p.completed,
                });
            }
            self.pool.stamp_cluster_lod_metadata(queue, &coarse_lod_stamps);
        }

        self.pool.upload_sh_sideband(device, queue, &[], &[], 0);
        if any_stream_has_pbr {
            self.pool.init_streaming_pbr_sideband(
                device,
                queue,
                phys_all_splats as u32,
                &coarse_pbr_words,
                &pbr_instance_meta,
            );
        } else {
            self.pool.upload_pbr_sideband(device, queue, &[], &[], 0);
        }
        if any_stream_has_gstex && !gstex_layers.is_empty() {
            self.pool.init_streaming_gstex_sideband(
                device,
                queue,
                phys_all_splats as u32,
                &coarse_gstex_uvs,
                &gstex_instance_meta,
                gstex_atlas_dim,
                &gstex_layers,
            );
        } else {
            self.pool
                .upload_gstex_sideband(device, queue, &[], &[], 0, &[], 0);
        }
        self.skinner.clear();
        self.terrain_trails.clear();
        self.upload_chemistry_surface_bindings(device, &[]);
        self.gpu_wind_foliage.clear();
        self.dynamic_splat_ranges.clear();
        self.dynamic_splat_active_counts.clear();
        // Zero CPU splat duplication on large streamed SPXG v2 scenes (saves ~271-356 MB RAM!).
        self.pool_splats_cpu.clear();
        self.instance_local_bounds = instance_local_bounds;
        self.cached_world_bounds = None;
        self.entity_to_instance = entity_to_instance;
        self.entity_extra_instances.clear();
        self.sync_semantic_motion_bindings(device);
        self.entity_to_material = entity_to_material;
        self.pending_spxg_milestone_refresh = false;
        self.pending_spxg_gi_burst = 0;

        let ttff_upload_ms = upload_t0.elapsed().as_secs_f32() * 1000.0;
        let ttff_ms = t_start.elapsed().as_secs_f32() * 1000.0;
        let all_complete = active_streams.iter().all(|s| s.completed);
        let phys_coarse_n = coarse_splats.len() as u32;
        let logical_refs_total: usize = active_streams.iter().map(|s| s.instance_refs.len()).sum();
        let splat_stride = std::mem::size_of::<SplatGpu>() as u64;
        let deferred_small_sources = active_streams
            .iter()
            .filter(|s| s.streamer.deferred_small_leaf)
            .count();
        let direct_leaf_sources = active_streams
            .iter()
            .filter(|s| s.streamer.direct_leaf_immediate)
            .count();
        self.state.set_scene_metrics(bmin, bmax, logical_coarse_splats as usize);
        self.spxg_stream_stats = SpxgStreamRuntimeStats {
            active: true,
            instanced_geometry: any_instanced,
            stream_count: active_streams.len(),
            logical_stream_references: logical_refs_total,
            ttff_ms,
            ttff_open_ms,
            ttff_upload_ms,
            total_stream_ms: if all_complete { ttff_ms } else { 0.0 },
            coarse_splats: phys_coarse_n,
            logical_coarse_splats,
            resident_splats: phys_coarse_n,
            logical_resident_splats: logical_coarse_splats,
            total_splats: phys_all_splats as u32,
            logical_total_splats: logical_all_splats.min(u32::MAX as u64) as u32,
            leaf_splats: logical_leaf_splats,
            physical_leaf_splats: phys_leaf_splats,
            resident_chunks: phys_coarse_chunks,
            logical_resident_chunks: logical_coarse_chunks,
            total_chunks: phys_all_chunks as u32,
            logical_total_chunks: logical_all_chunks.min(u32::MAX as u64) as u32,
            subdivided_parents: 0,
            unique_geometry_bytes: (phys_coarse_n as u64) * splat_stride,
            coarse_resident_bytes: (phys_coarse_n as u64) * splat_stride,
            deferred_small_sources,
            direct_leaf_sources,
            complete: all_complete,
        };
        self.active_spxg_streams = active_streams;
        self.spxg_stream_started_at = Some(t_start);
        self.spxg_last_gi_milestone_pct = 0;
        self.renderer.trigger_gi_burst(2);

        log::info!(
            "SPXG v2 coarse-first startup ready in {:.2} ms (open={:.2}ms upload={:.2}ms | {} physical coarse / {} logical leaf splats across {} unique source(s) -> {} instance(s), instanced={}, lazy_live={}, pool_vram={:.1} MB)",
            ttff_ms,
            ttff_open_ms,
            ttff_upload_ms,
            phys_coarse_n,
            logical_leaf_splats,
            self.spxg_stream_stats.stream_count,
            self.spxg_stream_stats.logical_stream_references,
            any_instanced,
            !self.pool.is_live_allocated(),
            self.pool.vram_bytes_estimate() as f64 / (1024.0 * 1024.0),
        );
        true
    }

    /// Resolve and load a world's optional `hlod_manifest_uri` via VFS or direct filesystem path.
    fn load_hlod_manifest_for_world(
        &self,
        world: &engine_ecs::world::GameWorld,
    ) -> Option<engine_scene::hlod::HlodManifest> {
        let uri = world.hlod_manifest_uri.as_deref()?.trim();
        if uri.is_empty() {
            return None;
        }
        if let Ok(m) =
            engine_scene::hlod::HlodManifest::load_from_vfs(self.project.vfs.as_ref(), uri)
        {
            return Some(m);
        }
        let path = std::path::Path::new(uri);
        if path.exists() {
            return engine_scene::hlod::HlodManifest::load_from_path(path).ok();
        }
        if let Some(base) = self.state.assets.base_dir() {
            let rel = uri.strip_prefix("res://").unwrap_or(uri);
            let joined = base.join(rel);
            if joined.exists() {
                return engine_scene::hlod::HlodManifest::load_from_path(&joined).ok();
            }
        }
        None
    }

    /// Break out every HLOD cell covering `eid`: hides its HLOD proxy and clears the source
    /// entities' upper distance cap so moving/destructing entities render cleanly at full fidelity.
    pub fn break_out_hlod_for_entity(&mut self, queue: &wgpu::Queue, eid: EntityId) -> usize {
        if self.hlod_cell_bindings.is_empty() {
            return 0;
        }
        let mut newly_broken = Vec::new();
        for (idx, binding) in self.hlod_cell_bindings.iter().enumerate() {
            if !self.broken_hlod_cells.contains(&idx) && binding.source_entity_ids.contains(&eid) {
                newly_broken.push(idx);
            }
        }
        for idx in &newly_broken {
            self.broken_hlod_cells.insert(*idx);
            let binding = self.hlod_cell_bindings[*idx].clone();
            if let Some(mut proxy_inst) = self
                .pool
                .instances_cpu
                .get(binding.proxy_instance_idx as usize)
                .copied()
            {
                proxy_inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                self.pool
                    .update_single_instance(queue, binding.proxy_instance_idx, proxy_inst);
            }
            for &src_inst_idx in &binding.source_instance_indices {
                self.pool.clear_instance_lod_range(queue, src_inst_idx);
            }
        }
        newly_broken.len()
    }

    /// Apply `AssembledInstanceLodSpec` records onto `GpuSplatPool` so `instance_cull.wgsl`
    /// executes zero-CPU per-viewport entity LOD and HLOD switching.
    fn apply_assembled_lod_specs(
        &mut self,
        queue: &wgpu::Queue,
        specs: &[engine_scene::scene_doc::AssembledInstanceLodSpec],
    ) {
        if specs.is_empty() {
            return;
        }
        let updates: Vec<engine_gpu::splat_pool::InstanceLodRangeUpdate> = specs
            .iter()
            .map(|s| engine_gpu::splat_pool::InstanceLodRangeUpdate {
                instance_idx: s.instance_idx,
                min_thresh: s.min_thresh,
                max_thresh: s.max_thresh,
                fade_width: s.fade_width,
                lod_level: s.lod_level,
                fade_mode: s.fade_mode,
                hlod_tier: s.hlod_tier,
                lod_bias: s.lod_bias,
                is_distance_mode: s.is_distance_mode,
                hlod_role_flag: s.hlod_role_flag,
            })
            .collect();
        self.pool.apply_instance_lod_ranges(queue, &updates);
    }

    /// Incrementally pump up to `max_pages` decoded `SPXG v2` fine-LOD pages into `GpuSplatPool`
    /// under a strict 2.5 ms wall-clock frame budget using O(chunks) precomputed AABBs, atomically
    /// setting `CLUSTER_FLAG_SUBDIVIDED` on completed parent chunks. Returns number of pages uploaded.
    pub fn pump_spxg_v2_streams(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_pages: usize,
    ) -> usize {
        if !self.spxg_stream_stats.active || self.spxg_stream_stats.complete || max_pages == 0 {
            return 0;
        }
        const PUMP_TIME_BUDGET_SEC: f32 = 0.0025;
        let pump_start = engine_core::time::Instant::now();
        let cam_world = self.state.camera.eye_position();
        let mut uploaded_pages = 0usize;
        let mut remaining_budget = max_pages;
        let mut any_incomplete = false;
        for stream in &mut self.active_spxg_streams {
            if !stream.completed {
                any_incomplete = true;
                // Prioritize pages nearest to the closest referencing instance of this unique source.
                let mut best_local_cam = Vec3::ZERO;
                let mut best_dist_sq = f32::INFINITY;
                for inv_m in &stream.inv_models {
                    let lc = inv_m.transform_point3(cam_world);
                    let d2 = lc.length_squared();
                    if d2 < best_dist_sq {
                        best_dist_sq = d2;
                        best_local_cam = lc;
                    }
                }
                stream.streamer.update_camera_focus(best_local_cam);
            }
        }
        if !any_incomplete {
            self.spxg_stream_stats.complete = true;
            return 0;
        }

        let is_instanced = self.pool.is_instanced_geometry();
        let splat_stride = std::mem::size_of::<SplatGpu>() as u64;
        let mut chunk_sizes: Vec<u16> = Vec::with_capacity(64);
        let mut chunk_bounds: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(64);
        let mut sub_gpu_cids: Vec<u32> = Vec::with_capacity(64);
        while remaining_budget > 0 {
            if uploaded_pages > 0 && pump_start.elapsed().as_secs_f32() >= PUMP_TIME_BUDGET_SEC {
                break;
            }
            let mut made_progress = false;
            for (stream_idx, stream) in self.active_spxg_streams.iter_mut().enumerate() {
                if stream.completed || remaining_budget == 0 {
                    continue;
                }
                if uploaded_pages > 0
                    && pump_start.elapsed().as_secs_f32() >= PUMP_TIME_BUDGET_SEC
                {
                    break;
                }
                let batches = stream.streamer.poll_ready_pages(1);
                for batch in batches {
                    let first_c = batch.first_chunk as usize;
                    let c_count = batch.chunk_count as usize;
                    chunk_sizes.clear();
                    chunk_bounds.clear();
                    chunk_sizes.reserve(c_count);
                    chunk_bounds.reserve(c_count);
                    for ci in first_c..(first_c + c_count) {
                        let ce = &stream.streamer.meta.chunks[ci];
                        chunk_sizes.push(ce.splat_count());
                        chunk_bounds.push((ce.aabb_min, ce.aabb_max));
                    }
                    sub_gpu_cids.clear();
                    sub_gpu_cids.reserve(batch.newly_subdivided_parents.len());
                    for &parent_local in &batch.newly_subdivided_parents {
                        if let Some(&gpu_cid) =
                            stream.chunk_to_gpu_cluster.get(parent_local as usize)
                        {
                            if gpu_cid != u32::MAX {
                                sub_gpu_cids.push(gpu_cid);
                            }
                        }
                    }
                    let dst_splat_offset = self.pool.splat_count;
                    let ref_count = stream.instance_refs.len() as u32;
                    let is_tree_lod = stream.streamer.meta.header.max_lod > 0;
                    let added_splats = if is_instanced {
                        let (added, new_bases) = self.pool.append_streamed_chunks_instanced(
                            device,
                            queue,
                            stream_idx,
                            &batch.splats,
                            &chunk_sizes,
                            &chunk_bounds,
                            &stream.instance_refs,
                            &sub_gpu_cids,
                            stream.boundary_ordered,
                        );
                        if added > 0 {
                            let mut lod_stamps = Vec::with_capacity(new_bases.len() * ref_count as usize);
                            for (k, base_cid) in new_bases.into_iter().enumerate() {
                                let local_c = first_c + k;
                                if local_c < stream.chunk_to_gpu_cluster.len() {
                                    stream.chunk_to_gpu_cluster[local_c] = base_cid;
                                    if base_cid != u32::MAX {
                                        let lod_lvl = stream.streamer.meta.chunks[local_c].lod_level();
                                        let err = stream
                                            .streamer
                                            .chunk_lod_errors
                                            .get(local_c)
                                            .copied()
                                            .unwrap_or_default();
                                        for r in 0..ref_count {
                                            lod_stamps.push((
                                                base_cid + r,
                                                lod_lvl,
                                                0,
                                                is_tree_lod,
                                                err.self_error,
                                                err.parent_error,
                                                err.parent_sphere,
                                            ));
                                        }
                                    }
                                }
                            }
                            self.pool.stamp_cluster_lod_metadata(queue, &lod_stamps);
                        }
                        added
                    } else {
                        let inst_idx = stream.instance_refs[0].instance_idx;
                        let (added, first_new_gpu_cid) =
                            self.pool.append_streamed_chunks_with_bounds(
                                device,
                                queue,
                                &batch.splats,
                                &chunk_sizes,
                                &chunk_bounds,
                                inst_idx,
                                &sub_gpu_cids,
                                stream.boundary_ordered,
                            );
                        if added > 0 {
                            let mut lod_stamps = Vec::with_capacity(c_count);
                            for k in 0..c_count {
                                let local_c = first_c + k;
                                if local_c < stream.chunk_to_gpu_cluster.len() {
                                    let gpu_cid = first_new_gpu_cid + k as u32;
                                    stream.chunk_to_gpu_cluster[local_c] = gpu_cid;
                                    let lod_lvl = stream.streamer.meta.chunks[local_c].lod_level();
                                    let err = stream
                                        .streamer
                                        .chunk_lod_errors
                                        .get(local_c)
                                        .copied()
                                        .unwrap_or_default();
                                    lod_stamps.push((
                                        gpu_cid,
                                        lod_lvl,
                                        0,
                                        is_tree_lod,
                                        err.self_error,
                                        err.parent_error,
                                        err.parent_sphere,
                                    ));
                                }
                            }
                            self.pool.stamp_cluster_lod_metadata(queue, &lod_stamps);
                        }
                        added
                    };
                    if added_splats > 0 {
                        if !stream.streamer.pbr_sideband.is_empty() {
                            let mut page_pbr = Vec::with_capacity(added_splats);
                            for ci in first_c..(first_c + c_count) {
                                let ce = &stream.streamer.meta.chunks[ci];
                                let s0 = stream.streamer.chunk_splat_offsets[ci] as usize;
                                let s1 = s0 + ce.splat_count() as usize;
                                if s1 <= stream.streamer.pbr_sideband.len() {
                                    page_pbr.extend_from_slice(&stream.streamer.pbr_sideband[s0..s1]);
                                }
                            }
                            if page_pbr.len() == added_splats {
                                self.pool.write_streamed_pbr_slice(queue, dst_splat_offset, &page_pbr);
                            }
                        }
                        if !stream.streamer.gstex.uvs.is_empty() {
                            let mut page_uvs = Vec::with_capacity(added_splats);
                            for ci in first_c..(first_c + c_count) {
                                let ce = &stream.streamer.meta.chunks[ci];
                                let s0 = stream.streamer.chunk_splat_offsets[ci] as usize;
                                let s1 = s0 + ce.splat_count() as usize;
                                if s1 <= stream.streamer.gstex.uvs.len() {
                                    page_uvs.extend_from_slice(&stream.streamer.gstex.uvs[s0..s1]);
                                }
                            }
                            if page_uvs.len() == added_splats {
                                self.pool.write_streamed_gstex_slice(queue, dst_splat_offset, &page_uvs);
                            }
                        }
                        self.spxg_stream_stats.resident_splats = self
                            .spxg_stream_stats
                            .resident_splats
                            .saturating_add(added_splats as u32);
                        self.spxg_stream_stats.logical_resident_splats = self
                            .spxg_stream_stats
                            .logical_resident_splats
                            .saturating_add((added_splats as u32).saturating_mul(ref_count));
                        self.spxg_stream_stats.resident_chunks = self
                            .spxg_stream_stats
                            .resident_chunks
                            .saturating_add(c_count as u32);
                        self.spxg_stream_stats.logical_resident_chunks = self
                            .spxg_stream_stats
                            .logical_resident_chunks
                            .saturating_add((c_count as u32).saturating_mul(ref_count));
                        self.spxg_stream_stats.subdivided_parents = self
                            .spxg_stream_stats
                            .subdivided_parents
                            .saturating_add(sub_gpu_cids.len() as u32);
                        self.spxg_stream_stats.unique_geometry_bytes =
                            (self.spxg_stream_stats.resident_splats as u64) * splat_stride;
                        uploaded_pages += 1;
                        remaining_budget = remaining_budget.saturating_sub(1);
                        made_progress = true;
                    }
                }
                if stream.streamer.is_complete() {
                    stream.completed = true;
                }
            }
            if !made_progress {
                break;
            }
        }

        if uploaded_pages > 0 {
            let all_done = self.active_spxg_streams.iter().all(|s| s.completed);
            let pct = ((self.spxg_stream_stats.resident_chunks as u64 * 100)
                / self.spxg_stream_stats.total_chunks.max(1) as u64) as u32;
            let (bmin, bmax) = (
                self.state.baked_world.bounds_min,
                self.state.baked_world.bounds_max,
            );
            self.state.set_scene_metrics(
                bmin,
                bmax,
                self.spxg_stream_stats.logical_resident_splats as usize,
            );
            if all_done {
                self.spxg_stream_stats.complete = true;
                if let Some(t0) = self.spxg_stream_started_at {
                    self.spxg_stream_stats.total_stream_ms = t0.elapsed().as_secs_f32() * 1000.0;
                }
                self.pending_spxg_milestone_refresh = true;
                self.pending_spxg_gi_burst = self.pending_spxg_gi_burst.max(2);
                log::info!(
                    "SPXG v2 streaming complete: {} logical leaf splats ({} physical / {} logical total, {} unique parents subdivided) in {:.1} ms (TTFF {:.2} ms)",
                    self.spxg_stream_stats.leaf_splats,
                    self.spxg_stream_stats.resident_splats,
                    self.spxg_stream_stats.logical_resident_splats,
                    self.spxg_stream_stats.subdivided_parents,
                    self.spxg_stream_stats.total_stream_ms,
                    self.spxg_stream_stats.ttff_ms,
                );
            } else if pct >= self.spxg_last_gi_milestone_pct + 25 {
                self.spxg_last_gi_milestone_pct = pct;
                self.pending_spxg_milestone_refresh = true;
                self.pending_spxg_gi_burst = self.pending_spxg_gi_burst.max(1);
            }
        }
        uploaded_pages
    }

    fn upload_skin_bindings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &[SkinnedSplatBinding],
    ) {
        // Clear stale base motion deltas independently of whether new bindings are empty or reuse slots!
        self.pending_base_motion_delta_clear = true;
        if bindings.is_empty() {
            self.skinner.clear();
            return;
        }
        let mut slices = Vec::with_capacity(bindings.len());
        let mut weights_gpu: Vec<SplatSkinWeightGpu> = Vec::new();
        let mut splat_indices: Vec<u32> = Vec::new();
        let mut bone_cursor: u32 = 0;

        for b in bindings {
            if b.splat_count == 0 || b.bone_count == 0 {
                continue;
            }
            if bone_cursor.saturating_add(b.bone_count) > u16::MAX as u32 {
                log::warn!(
                    "Skinned entity #{} exceeds 65535 scene bone limit; skipping GPU skinning",
                    b.entity_id.0
                );
                continue;
            }
            let bone_base = bone_cursor as u16;
            slices.push(SkinnedEntitySlice {
                entity_id: b.entity_id.0,
                splat_offset: b.splat_offset,
                splat_count: b.splat_count,
                bone_offset: bone_cursor,
                bone_count: b.bone_count,
            });
            for (local_i, &(idx4, w4)) in b.weights.iter().enumerate() {
                let global_idx4 = [
                    bone_base.saturating_add(idx4[0]),
                    bone_base.saturating_add(idx4[1]),
                    bone_base.saturating_add(idx4[2]),
                    bone_base.saturating_add(idx4[3]),
                ];
                weights_gpu.push(SplatSkinWeightGpu::from_influences(global_idx4, w4));
                splat_indices.push(b.splat_offset + local_i as u32);
            }
            if let Some(&inst_idx) = self
                .pool
                .splat_instance_ids_cpu
                .get(b.splat_offset as usize)
            {
                self.pool.mark_instance_dynamic_shadow(inst_idx);
            }
            bone_cursor = bone_cursor.saturating_add(b.bone_count);
        }

        self.skinner.upload_bindings(
            device,
            queue,
            &self.pool,
            slices,
            &weights_gpu,
            &splat_indices,
            bone_cursor,
        );
    }

    fn upload_terrain_trail_bindings(
        &mut self,
        device: &wgpu::Device,
        bindings: &[TerrainTrailBinding],
    ) {
        if bindings.is_empty() {
            self.terrain_trails.clear();
            return;
        }
        let mut terrains: Vec<TrailTerrainTransformGpu> = Vec::new();
        let mut entity_ids: Vec<u64> = Vec::new();
        let mut meta: Vec<TrailSplatMetaGpu> = Vec::new();
        for b in bindings.iter().take(MAX_GPU_TRAIL_TERRAINS) {
            let slot = terrains.len() as u32;
            terrains.push(TrailTerrainTransformGpu::from_model_params(
                b.model,
                b.ripple_speed,
                b.print_depth,
                b.press_displacement,
            ));
            entity_ids.push(b.entity_id.0);
            let is_ws = if b.is_world_space { 1u32 } else { 0u32 };
            for (i, &reaction) in b.reactions.iter().enumerate() {
                if reaction != 0 {
                    meta.push(TrailSplatMetaGpu {
                        splat_idx: b.splat_offset + i as u32,
                        reaction: reaction as u32,
                        is_world_space: is_ws,
                        terrain_slot: slot,
                    });
                }
            }
        }
        self.terrain_trails
            .upload_bindings_multi(device, &meta, &terrains, &entity_ids);
    }

    fn upload_chemistry_surface_bindings(
        &mut self,
        device: &wgpu::Device,
        bindings: &[ChemistrySurfaceBinding],
    ) {
        if bindings.is_empty() {
            self.chemistry_surface.clear();
            return;
        }
        let mut models: Vec<(u64, Mat4)> = Vec::new();
        let mut meta: Vec<ChemSplatMetaGpu> = Vec::new();
        for b in bindings {
            let slot = if b.is_world_space {
                0u32
            } else {
                if models.len() >= MAX_GPU_CHEM_MODELS {
                    continue;
                }
                let s = models.len() as u32;
                models.push((b.entity_id.0, b.model));
                s
            };
            let flags = u32::from(b.is_world_space);
            for i in 0..b.splat_count {
                meta.push(ChemSplatMetaGpu {
                    splat_idx: b.splat_offset + i,
                    flags,
                    slot_idx: slot,
                    reactivity: b.reactivity,
                });
            }
        }
        self.chemistry_surface
            .upload_bindings(device, &meta, &models);
    }

    fn upload_world_chemistry_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &mut GameWorld,
        sim_time: f32,
    ) -> bool {
        // F07: Any chemistry field upload (inject, step, script, wildfire) bumps `surface_data_revision`
        // so Web `WorldSurfaceSnapshot` rebuilds on next hook instead of serving stale frost/water/oil cells.
        self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
        let Some(cid) = find_active_chemistry_entity(world) else {
            self.chemistry_surface.deactivate_and_restore();
            return false;
        };
        let Some(e) = world.hecs_entity(cid) else {
            return false;
        };
        let Ok(mut ef) = world.ecs.get::<&mut EnvironmentFieldComp>(e) else {
            return false;
        };
        if !ef.enabled {
            self.chemistry_surface.deactivate_and_restore();
            return false;
        }
        let was_active = self.chemistry_surface.is_active();
        let grid = ef.ensure_grid();
        let tex_changed = pack_chemistry_rgba32f_into(grid, &mut self.chem_rgba_scratch);
        let gx = grid.config.grid_x;
        let gz = grid.config.grid_z;
        let ox = grid.origin_x();
        let oz = grid.origin_z();
        let sx = grid.world_size_x();
        let sz = grid.world_size_z();
        let has_vis = grid.has_active_visual_channels();
        ef.dirty_texture = false;
        if !was_active || tex_changed {
            self.chemistry_surface.upload_field_texture(
                device,
                queue,
                gx,
                gz,
                ox,
                oz,
                sx,
                sz,
                &self.chem_rgba_scratch,
                sim_time,
            );
        } else if has_vis {
            self.chemistry_surface.set_sim_time(sim_time);
        }
        true
    }

    /// Reconcile Edit-mode Skeleton bind-pose / BoneSocket attachments onto child transforms,
    /// returning every updated entity ID so `EngineSchedule` can propagate them into `dirty_instances`.
    /// Always evaluates from bind/rest pose so moving a Skeleton root never uses stale world_bones.
    pub(crate) fn sync_edit_mode_skeleton_attachments_ids(&mut self) -> Vec<EntityId> {
        apply_skeleton_attachments(&mut self.state.world, true)
    }

    /// Reconcile Edit-mode Skeleton bind-pose / BoneSocket attachments onto child transforms.
    /// Always evaluates from bind/rest pose so moving a Skeleton root never uses stale world_bones.
    #[allow(dead_code)]
    pub(crate) fn sync_edit_mode_skeleton_attachments(&mut self) -> bool {
        !self.sync_edit_mode_skeleton_attachments_ids().is_empty()
    }

    /// O(1) zero-rebake Stop rollback for MPM scenes when Play only mutated GPU instances
    /// (e.g., articulated puppets or tint flashes) without structural spawns/despawns.
    pub(crate) fn restore_mpm_rest_instances_o1(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if let Some(rest_insts) = self.mpm_meta.as_ref().map(|m| m.instances.clone()) {
            self.pool.upload_instances(device, queue, &rest_insts);
        } else {
            self.sync_world_to_gpu(device, queue);
        }
    }

    /// Whether a transient Edit-mode Timeline scrub preview is currently displayed.
    pub fn is_edit_anim_preview_active(&self) -> bool {
        self.edit_anim_preview_active
    }

    /// Exit any transient Edit-mode Timeline scrub preview and restore exact Edit bind pose in O(1).
    pub fn clear_edit_animation_preview(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.mode.is_playing() || !self.edit_anim_preview_active {
            return;
        }
        self.edit_anim_preview_active = false;
        self.edit_anim_preview_bones.clear();
        self.skinner.reset_bones_to_identity();
        self.pending_base_motion_delta_clear = true;
        self.pool.set_use_live(false);
        if world_has_mpm(&self.state.world) {
            self.restore_mpm_rest_instances_o1(device, queue);
        } else {
            self.sync_instances_fast(device, queue);
        }
    }

    /// Cached world-space scene bounds keyed by `(pool.generation, pool.base_instance_write_count())`,
    /// avoiding 8-corner × 2,000-instance = 16,000 Mat4 transforms every frame!
    fn cached_scene_world_bounds(&mut self) -> (Vec3, Vec3) {
        if self.instance_local_bounds.is_empty() {
            return (
                self.state.baked_world.bounds_min,
                self.state.baked_world.bounds_max,
            );
        }
        let key_gen = self.pool.generation;
        let key_wr = self.pool.base_instance_write_count();
        if let Some((g, w, bmin, bmax)) = self.cached_world_bounds {
            if g == key_gen && w == key_wr {
                return (bmin, bmax);
            }
        }
        let (bmin, bmax) =
            compute_instances_world_bounds(&self.pool.instances_cpu, &self.instance_local_bounds);
        self.cached_world_bounds = Some((key_gen, key_wr, bmin, bmax));
        (bmin, bmax)
    }

    /// Encode `pool.copy_rest_to_live(encoder)` and immediately invalidate downstream MPM splat-sync
    /// & GPU semantic-motion previous-live caches so live overwrites never leave stale state!
    #[inline]
    fn encode_rest_to_live_copy(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.pool.copy_rest_to_live(encoder);
        self.mpm.invalidate_splat_sync();
        self.gpu_semantic_motion.invalidate_prev_live();
    }

    /// Fine-grained `DirtySet` GPU instance & material fast path: expands ONLY `dirty_instances` +
    /// descendants and updates ONLY those 96B `GpuInstance` slots and `dirty_materials` 64B `MaterialGpu`
    /// slots instead of scanning all 2,000+ entries! Works for both non-MPM scenes AND non-MPM visual/
    /// material edits inside MPM worlds (with ZERO MPM rebuild!).
    pub(crate) fn sync_instances_dirty(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dirty_instances: &HashSet<u64>,
        dirty_materials: &HashSet<u64>,
    ) {
        if !self.mode.is_playing() && self.edit_anim_preview_active {
            self.edit_anim_preview_active = false;
            self.edit_anim_preview_bones.clear();
            self.skinner.reset_bones_to_identity();
            self.pool.set_use_live(false);
        }
        if self.entity_to_instance.is_empty() {
            self.sync_world_to_gpu(device, queue);
            return;
        }
        if dirty_instances.is_empty() && dirty_materials.is_empty() {
            self.sync_instances_fast(device, queue);
            return;
        }

        let is_mpm = world_has_mpm(&self.state.world);

        // 1. O(dirty_materials) 64B MaterialGpu updates
        for &raw_id in dirty_materials {
            let eid = EntityId(raw_id);
            let mat_slot = self.entity_to_material.get(&eid).copied().or_else(|| {
                let &inst_idx = self.entity_to_instance.get(&eid)?;
                let inst = self.pool.instances_cpu.get(inst_idx as usize)?;
                let is_per_splat = (inst.entity_id_flags[2]
                    & engine_gpu::splat_pool::INSTANCE_FLAG_PER_SPLAT_MAT)
                    != 0;
                let slot = inst.material_id();
                (slot > 0 && !is_per_splat).then_some(slot)
            });
            let Some(mat_slot) = mat_slot else {
                continue;
            };
            if let Some(mut new_mat) = build_entity_material_gpu(&self.state.world, eid) {
                if is_mpm
                    && self.state.world.hecs_entity(eid).is_some_and(|e| {
                        self.state.world.ecs.get::<&SplatAssetRefComp>(e).is_ok()
                            || self.state.world.ecs.get::<&TerrainComp>(e).is_ok()
                            || self
                                .state
                                .world
                                .ecs
                                .get::<&DestructibleVoxelComp>(e)
                                .is_ok()
                            || self
                                .state
                                .world
                                .ecs
                                .get::<&engine_splat::sprite_extrude::SpriteExtrudeComp>(e)
                                .is_ok()
                    })
                {
                    new_mat.packed_ext[2] &= 0xFFFF;
                }
                let changed = self
                    .pool
                    .materials_cpu
                    .get(mat_slot as usize)
                    .map(|cur| *cur != new_mat)
                    .unwrap_or(true);
                if changed {
                    self.pool.update_material_slot(queue, mat_slot, new_mat);
                }
            }
        }

        // 2. O(dirty_subtree) 96B GpuInstance updates (expanding dirty_instances + descendants,
        //    plus dirty_materials because PixelMaterialComp can toggle volumetric_media / tint_override!)
        if !dirty_instances.is_empty() || !dirty_materials.is_empty() {
            let mut expanded = expand_dirty_with_descendants(
                &self.state.world,
                dirty_instances.iter().map(|&id| EntityId(id)),
            );
            if !dirty_materials.is_empty() {
                let mut seen_exp: HashSet<EntityId> = expanded.iter().copied().collect();
                for &raw_id in dirty_materials {
                    let eid = EntityId(raw_id);
                    if seen_exp.insert(eid) {
                        expanded.push(eid);
                    }
                }
            }
            for eid in expanded {
                let Some(&inst_idx) = self.entity_to_instance.get(&eid) else {
                    continue;
                };
                if is_mpm {
                    let active = self.state.world.is_effective_active(eid);
                    let is_mpm_ent = self
                        .mpm_meta
                        .as_ref()
                        .map(|m| m.is_mpm_entity(eid))
                        .unwrap_or(false);
                    let mut new_inst = if !is_mpm_ent {
                        let cur_model = self
                            .state
                            .world
                            .hecs_entity(eid)
                            .and_then(|e| {
                                self.state
                                    .world
                                    .ecs
                                    .get::<&GlobalTransform>(e)
                                    .ok()
                                    .map(|g| g.0)
                            })
                            .unwrap_or(Mat4::IDENTITY);
                        let is_skinned = self
                            .mpm_meta
                            .as_ref()
                            .map(|m| m.is_skinned_entity(eid))
                            .unwrap_or(false);
                        if is_skinned {
                            GpuInstance::from_transform(eid.0, cur_model, active)
                        } else {
                            let rest_model = self
                                .mpm_meta
                                .as_ref()
                                .and_then(|m| m.static_rest_model(eid))
                                .unwrap_or(cur_model);
                            if !cur_model.abs_diff_eq(rest_model, 1e-4)
                                && rest_model.determinant().abs() > 1e-8
                            {
                                let delta = cur_model * rest_model.inverse();
                                GpuInstance::from_transform(eid.0, delta, active)
                            } else {
                                let mut inst = GpuInstance::identity_live(eid.0);
                                if !active {
                                    inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                                }
                                inst
                            }
                        }
                    } else {
                        let mut inst = GpuInstance::identity_live(eid.0);
                        if !active {
                            inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                        }
                        inst
                    };
                    if let Some(cur) = self.pool.instances_cpu.get(inst_idx as usize) {
                        new_inst.entity_id_flags[3] = cur.entity_id_flags[3];
                        new_inst.entity_id_flags[2] |=
                            cur.entity_id_flags[2] & PLAY_SYNC_PRESERVED_INSTANCE_FLAGS;
                    }
                    let (is_vol, alpha_override) = self
                        .state
                        .world
                        .hecs_entity(eid)
                        .and_then(|e| {
                            self.state
                                .world
                                .ecs
                                .get::<&PixelMaterialComp>(e)
                                .ok()
                                .map(|m| {
                                    (
                                        m.shading_model == engine_splat::ShadingModel::VolumetricMedia,
                                        m.alpha_mode.to_instance_alpha_override(),
                                    )
                                })
                        })
                        .unwrap_or((false, engine_splat::types::INSTANCE_ALPHA_OVERRIDE_DEFAULT));
                    new_inst = new_inst
                        .with_volumetric_media(is_vol)
                        .with_alpha_override(alpha_override);
                    let changed = self
                        .pool
                        .instances_cpu
                        .get(inst_idx as usize)
                        .map(|cur| *cur != new_inst)
                        .unwrap_or(true);
                    if changed {
                        self.pool.update_single_instance(queue, inst_idx, new_inst);
                        if let Some(ref mut meta) = self.mpm_meta {
                            if let Some(slot) = meta.instances.get_mut(inst_idx as usize) {
                                *slot = new_inst;
                            }
                        }
                    }
                } else {
                    let (mat_id, per_splat_mat) = self
                        .pool
                        .instances_cpu
                        .get(inst_idx as usize)
                        .map(|cur| {
                            (
                                cur.material_id(),
                                (cur.entity_id_flags[2]
                                    & engine_gpu::splat_pool::INSTANCE_FLAG_PER_SPLAT_MAT)
                                    != 0,
                            )
                        })
                        .unwrap_or((0, false));
                    if let Some(mut new_inst) = build_entity_gpu_instance_with_mat(
                        &self.state.world,
                        eid,
                        mat_id,
                        per_splat_mat,
                    ) {
                        if let Some(cur) = self.pool.instances_cpu.get(inst_idx as usize) {
                            new_inst.entity_id_flags[2] |=
                                cur.entity_id_flags[2] & ASSET_PRESERVED_INSTANCE_FLAGS;
                        }
                        let changed = self
                            .pool
                            .instances_cpu
                            .get(inst_idx as usize)
                            .map(|cur| *cur != new_inst)
                            .unwrap_or(true);
                        if changed {
                            self.break_out_hlod_for_entity(queue, eid);
                            self.pool.update_single_instance(queue, inst_idx, new_inst);
                            if let Some(extra_list) = self.entity_extra_instances.get(&eid).cloned() {
                                for extra_idx in extra_list {
                                    if let Some(cur_ex) = self.pool.instances_cpu.get(extra_idx as usize).copied() {
                                        let mut updated_ex = cur_ex;
                                        updated_ex.model = new_inst.model;
                                        // Preserve per-LOD NO_SHADOW / OCT12 / PBR / GSTEX / PER_SPLAT_MAT bits; sync ACTIVE.
                                        if (new_inst.entity_id_flags[2] & INSTANCE_FLAG_ACTIVE) != 0 {
                                            updated_ex.entity_id_flags[2] |= INSTANCE_FLAG_ACTIVE;
                                        } else {
                                            updated_ex.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                                        }
                                        if updated_ex != cur_ex {
                                            self.pool.update_single_instance(queue, extra_idx, updated_ex);
                                        }
                                    }
                                }
                            }
                            if self
                                .state
                                .world
                                .hecs_entity(eid)
                                .map(|e| {
                                    self.state.world.ecs.get::<&TerrainComp>(e).is_ok()
                                        || self
                                            .state
                                            .world
                                            .ecs
                                            .get::<&DestructibleVoxelComp>(e)
                                            .is_ok()
                                })
                                .unwrap_or(false)
                            {
                                let model = self
                                    .state
                                    .world
                                    .hecs_entity(eid)
                                    .and_then(|e| {
                                        self.state
                                            .world
                                            .ecs
                                            .get::<&GlobalTransform>(e)
                                            .ok()
                                            .map(|g| g.0)
                                    })
                                    .unwrap_or(Mat4::IDENTITY);
                                self.terrain_trails.update_terrain_transform(eid.0, model);
                                self.chemistry_surface.update_entity_model(eid.0, model);
                                self.gpu_wind_foliage.update_entity_model(eid.0, model);
                            }
                        }
                    }
                }
            }
        }

        if !is_mpm && !self.instance_local_bounds.is_empty() {
            let (bmin, bmax) = self.cached_scene_world_bounds();
            self.state
                .set_scene_metrics(bmin, bmax, self.pool.splat_count as usize);
        }
        if self.mode.is_playing() {
            let mut pw = clone_play_world_initialized(&self.state.world);
            self.audio.reset_play_session();
            sync_audio_bank_for_play(&mut pw, &mut self.audio);
            self.play_world = Some(pw);
            self.scripts.reset_for_play();
            self.env_status_tags.clear();
            self.char_move_holds.clear();
        }
    }

    /// O(1) GPU instance & material fast path: updates only changed 96B `GpuInstance` slots
    /// (Transform, Active) and 64B `MaterialGpu` slots (PBR, Emissive, ShadingModel, Footprint,
    /// Ramp, Outline Group) with ZERO CPU re-baking and ZERO splat buffer re-uploads!
    pub(crate) fn sync_instances_fast(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.mode.is_playing() && self.edit_anim_preview_active {
            self.edit_anim_preview_active = false;
            self.edit_anim_preview_bones.clear();
            self.skinner.reset_bones_to_identity();
            self.pool.set_use_live(false);
        }
        if world_has_mpm(&self.state.world) || self.entity_to_instance.is_empty() {
            self.sync_world_to_gpu(device, queue);
            return;
        }
        for (&eid, &mat_slot) in &self.entity_to_material {
            if let Some(new_mat) = build_entity_material_gpu(&self.state.world, eid) {
                let changed = self
                    .pool
                    .materials_cpu
                    .get(mat_slot as usize)
                    .map(|cur| *cur != new_mat)
                    .unwrap_or(true);
                if changed {
                    self.pool.update_material_slot(queue, mat_slot, new_mat);
                }
            }
        }
        for (&eid, &inst_idx) in &self.entity_to_instance {
            let (mat_id, per_splat_mat) = self
                .pool
                .instances_cpu
                .get(inst_idx as usize)
                .map(|cur| {
                    (
                        cur.material_id(),
                        (cur.entity_id_flags[2] & engine_gpu::splat_pool::INSTANCE_FLAG_PER_SPLAT_MAT)
                            != 0,
                    )
                })
                .unwrap_or((0, false));
            if let Some(mut new_inst) =
                build_entity_gpu_instance_with_mat(&self.state.world, eid, mat_id, per_splat_mat)
            {
                if let Some(cur) = self.pool.instances_cpu.get(inst_idx as usize) {
                    new_inst.entity_id_flags[2] |=
                        cur.entity_id_flags[2] & ASSET_PRESERVED_INSTANCE_FLAGS;
                }
                let changed = self
                    .pool
                    .instances_cpu
                    .get(inst_idx as usize)
                    .map(|cur| *cur != new_inst)
                    .unwrap_or(true);
                if changed {
                    self.pool.update_single_instance(queue, inst_idx, new_inst);
                    // Keep GpuTerrainTrails per-terrain model/inv_model in sync on O(1) Transform edits!
                    if self
                        .state
                        .world
                        .hecs_entity(eid)
                        .map(|e| {
                            self.state.world.ecs.get::<&TerrainComp>(e).is_ok()
                                || self
                                    .state
                                    .world
                                    .ecs
                                    .get::<&DestructibleVoxelComp>(e)
                                    .is_ok()
                        })
                        .unwrap_or(false)
                    {
                        let model = self
                            .state
                            .world
                            .hecs_entity(eid)
                            .and_then(|e| {
                                self.state
                                    .world
                                    .ecs
                                    .get::<&GlobalTransform>(e)
                                    .ok()
                                    .map(|g| g.0)
                            })
                            .unwrap_or(Mat4::IDENTITY);
                        self.terrain_trails.update_terrain_transform(eid.0, model);
                        self.chemistry_surface.update_entity_model(eid.0, model);
                        self.gpu_wind_foliage.update_entity_model(eid.0, model);
                    }
                }
            }
        }
        let (bmin, bmax) = self.cached_scene_world_bounds();
        self.state
            .set_scene_metrics(bmin, bmax, self.pool.splat_count as usize);
        if self.mode.is_playing() {
            let mut pw = clone_play_world_initialized(&self.state.world);
            self.audio.reset_play_session();
            sync_audio_bank_for_play(&mut pw, &mut self.audio);
            self.play_world = Some(pw);
            self.scripts.reset_for_play();
            self.env_status_tags.clear();
            self.char_move_holds.clear();
        }
    }

    /// Sync only non-visual DirectionalLight / Camera entities (and their parent rig transforms)
    /// from `state.world` into `play_world` while preserving live GAS state, MPM particles,
    /// gameplay entity transforms, and Luau coroutines.
    pub(crate) fn sync_light_and_camera_to_play_world(&mut self) {
        use engine_ecs::components::{Active, CameraComp, Parent, Transform};
        use std::collections::HashSet;

        let Some(ref mut pw) = self.play_world else {
            self.play_world = Some(clone_play_world_initialized(&self.state.world));
            return;
        };

        let mut target_ids: HashSet<EntityId> = HashSet::new();
        for &eid in self.state.world.entity_ids() {
            let Some(src_e) = self.state.world.hecs_entity(eid) else {
                continue;
            };
            let is_light_or_cam = self
                .state
                .world
                .ecs
                .get::<&DirectionalLightComp>(src_e)
                .is_ok()
                || self.state.world.ecs.get::<&CameraComp>(src_e).is_ok()
                || pw
                    .hecs_entity(eid)
                    .map(|dst_e| {
                        pw.ecs.get::<&DirectionalLightComp>(dst_e).is_ok()
                            || pw.ecs.get::<&CameraComp>(dst_e).is_ok()
                    })
                    .unwrap_or(false);
            if is_light_or_cam {
                let mut cur = Some(eid);
                let mut depth = 0;
                while let Some(cid) = cur {
                    if depth > 32 || !target_ids.insert(cid) {
                        break;
                    }
                    depth += 1;
                    cur = self
                        .state
                        .world
                        .hecs_entity(cid)
                        .and_then(|ce| self.state.world.ecs.get::<&Parent>(ce).ok().map(|p| p.0));
                }
            }
        }

        for eid in target_ids {
            let (Some(src_e), Some(dst_e)) = (
                self.state.world.hecs_entity(eid),
                pw.hecs_entity(eid),
            ) else {
                continue;
            };
            if let Ok(tr) = self.state.world.ecs.get::<&Transform>(src_e) {
                let tr_val = *tr;
                let _ = pw.ecs.insert_one(dst_e, tr_val);
            }
            if let Ok(act) = self.state.world.ecs.get::<&Active>(src_e) {
                let act_val = *act;
                let _ = pw.ecs.insert_one(dst_e, act_val);
            }
            let src_light = self
                .state
                .world
                .ecs
                .get::<&DirectionalLightComp>(src_e)
                .ok()
                .map(|c| (*c).clone());
            match src_light {
                Some(l) => {
                    let _ = pw.ecs.insert_one(dst_e, l);
                }
                None => {
                    let _ = pw.ecs.remove_one::<DirectionalLightComp>(dst_e);
                }
            }
            let src_cam = self
                .state
                .world
                .ecs
                .get::<&CameraComp>(src_e)
                .ok()
                .map(|c| (*c).clone());
            match src_cam {
                Some(c) => {
                    let _ = pw.ecs.insert_one(dst_e, c);
                }
                None => {
                    let _ = pw.ecs.remove_one::<CameraComp>(dst_e);
                }
            }
        }
        pw.rebuild_children_and_transforms();
    }

    /// Returns active ECS world (`play_world` during Play, authoritative `state.world` during Edit).
    pub fn active_world(&self) -> &GameWorld {
        self.play_world.as_ref().unwrap_or(&self.state.world)
    }

    /// Find the first active enabled `DirectionalLightComp` entity and compute its world-space sun direction
    /// (pointing toward the sun = transformed local `+Z` axis).
    pub fn active_directional_light(&self) -> Option<(Vec3, DirectionalLightComp)> {
        resolve_active_directional_light(self.active_world())
    }

    /// Find the first active enabled `DirectionalLightComp` entity along with its ID and name
    /// (used by Studio UI to show active scene lighting status & jump-to-select).
    pub fn active_directional_light_entity(&self) -> Option<(EntityId, String, DirectionalLightComp)> {
        let world = self.active_world();
        let (id, _, light) =
            engine_scene::scene_doc::resolve_active_directional_light_with_id(world)?;
        let name = world
            .entity_summary(id)
            .map(|s| s.name)
            .unwrap_or_else(|| format!("Light_{}", id.0));
        Some((id, name, light))
    }

    /// Find the active primary `CameraComp` entity (falling back to any active `CameraComp`) and
    /// convert its `GlobalTransform` + projection parameters into an `OrbitCamera`.
    pub fn active_primary_camera(&self) -> Option<(OrbitCamera, EntityId)> {
        resolve_primary_camera(self.active_world(), &self.state.camera)
    }

    /// Copy the active primary `CameraComp` entity's viewpoint into `state.camera` (used by `splax-player` on startup).
    pub fn adopt_primary_camera(&mut self) -> bool {
        if let Some((cam, _)) = self.active_primary_camera() {
            self.state.camera = cam;
            true
        } else {
            false
        }
    }

    /// Compute effective frame `RenderSettings` with any active `DirectionalLightComp` entity applied live.
    pub fn effective_render_settings(&self) -> RenderSettings {
        let base = self
            .edit_seq_preview_settings
            .as_ref()
            .unwrap_or(&self.state.settings);
        let mut eff = resolve_effective_render_settings(self.active_world(), base);
        // Keep Studio Edit picking accurate by default unless the author enables HLOD preview in Edit.
        eff.lod.hlod_enabled =
            eff.lod.hlod_enabled && (self.mode.is_playing() || eff.lod.hlod_preview_in_edit);
        eff
    }

    /// Apply active camera shake offset (if any) to a camera pose.
    fn apply_camera_shake(&self, mut cam: OrbitCamera) -> OrbitCamera {
        if let Some((amp, rem, dur, freq)) = self.camera_shake {
            let decay = (rem / dur.max(1e-4)).clamp(0.0, 1.0);
            let phase = (dur - rem) * freq * std::f32::consts::TAU;
            let mag = amp * decay;
            cam.target.x += phase.sin() * mag;
            cam.target.y += (phase * 1.37).cos() * mag * 0.7;
        }
        cam
    }

    /// Editor / Scene viewport camera (`ViewportId::Primary` in Studio).
    ///
    /// Strictly separated from the Play camera: never hijacked by `CameraBrainRuntime`,
    /// `CameraComp`, `ScriptCameraAction`, or `camera_shake` while in Play mode.
    pub fn editor_camera(&self) -> OrbitCamera {
        if let Some(ref seq_cam) = self.edit_seq_preview_camera {
            return seq_cam.clone();
        }
        if !self.mode.is_playing() && self.preview_game_camera {
            return self.play_camera();
        }
        self.state.camera.clone()
    }

    /// Play / RunTime viewport camera (`ViewportId::Runtime` in Studio, Play gameplay input basis,
    /// and fallback spatial audio listener).
    ///
    /// Priority:
    /// 1. Edit Sequencer scrub preview camera
    /// 2. In Play: live `camera_brain.current_pose`; in Edit: read-only `evaluate_camera_brain_preview`
    /// 3. Active primary `CameraComp` entity
    /// 4. Mutable `play_fallback_camera` (script / Play scene transition writes) or `state.camera`
    pub fn play_camera(&self) -> OrbitCamera {
        let cam = if let Some(ref seq_cam) = self.edit_seq_preview_camera {
            seq_cam.clone()
        } else if self.mode.is_playing() {
            if let Some(ref pose) = self.camera_brain.current_pose {
                pose.to_orbit_camera()
            } else if let Some((c, _)) = self.active_primary_camera() {
                c
            } else {
                self.play_fallback_camera
                    .clone()
                    .unwrap_or_else(|| self.state.camera.clone())
            }
        } else if let Some(pose) = self.evaluate_camera_brain_preview(&self.state.world) {
            pose.to_orbit_camera()
        } else if let Some((c, _)) = self.active_primary_camera() {
            c
        } else {
            self.state.camera.clone()
        };
        self.apply_camera_shake(cam)
    }

    /// Returns `true` if the active world defines at least one active `VirtualCameraComp` or `CameraComp`.
    pub fn has_play_camera(&self) -> bool {
        let w = self.active_world();
        let has_vcam = w
            .ecs
            .query::<(&EffectiveActive, &engine_cinematics::VirtualCameraComp)>()
            .iter()
            .any(|(_, (&eff, _))| eff.0);
        has_vcam || self.active_primary_camera().is_some()
    }

    /// Human-readable name of the camera currently driving `play_camera()` (for Studio `RunTime` badge).
    pub fn active_play_camera_name(&self) -> String {
        let w = self.active_world();
        if self.mode.is_playing() {
            if let Some(vcam_id) = self.camera_brain.active_vcam {
                if let Some(e) = w.hecs_entity(EntityId(vcam_id)) {
                    if let Ok(nm) = w.ecs.get::<&Name>(e) {
                        return nm.0.clone();
                    }
                }
                return format!("VCam_{vcam_id}");
            }
        } else {
            let mut best_vcam: Option<(i32, u64, String)> = None;
            for (_, (&id, &eff, nm, vc)) in w
                .ecs
                .query::<(
                    &EntityId,
                    &EffectiveActive,
                    Option<&Name>,
                    &engine_cinematics::VirtualCameraComp,
                )>()
                .iter()
            {
                if !eff.0 {
                    continue;
                }
                let name = nm
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|| format!("VCam_{}", id.0));
                if best_vcam
                    .as_ref()
                    .map(|(bp, bid, _)| vc.priority > *bp || (vc.priority == *bp && id.0 < *bid))
                    .unwrap_or(true)
                {
                    best_vcam = Some((vc.priority, id.0, name));
                }
            }
            if let Some((_, _, name)) = best_vcam {
                return name;
            }
        }
        if let Some((_, eid)) = self.active_primary_camera() {
            if let Some(e) = w.hecs_entity(eid) {
                if let Ok(nm) = w.ecs.get::<&Name>(e) {
                    return nm.0.clone();
                }
            }
            return format!("Camera_{}", eid.0);
        }
        "Fallback (Editor Cam)".to_string()
    }

    /// Effective single-view frame camera (used by standalone `splax-player`, `splax-player-web`,
    /// CLI, and single-view tests). Preserves free-orbit `state.camera` control in standalone
    /// players even when a static primary `CameraComp` exists in the scene.
    pub fn effective_camera(&self) -> OrbitCamera {
        let brain_active = (self.mode.is_playing() || self.preview_game_camera)
            && self.camera_brain.current_pose.is_some();
        let cam = if let Some(ref seq_cam) = self.edit_seq_preview_camera {
            seq_cam.clone()
        } else if brain_active {
            self.camera_brain
                .current_pose
                .as_ref()
                .unwrap()
                .to_orbit_camera()
        } else if self.preview_game_camera {
            if let Some(pose) = self.evaluate_camera_brain_preview(&self.state.world) {
                pose.to_orbit_camera()
            } else if let Some((c, _)) = self.active_primary_camera() {
                c
            } else {
                self.play_fallback_camera
                    .clone()
                    .unwrap_or_else(|| self.state.camera.clone())
            }
        } else if self.mode.is_playing() {
            self.play_fallback_camera
                .clone()
                .unwrap_or_else(|| self.state.camera.clone())
        } else {
            self.state.camera.clone()
        };
        self.apply_camera_shake(cam)
    }

    pub fn enter_play(&mut self) {
        if self.mode.is_playing() {
            self.mode = EngineMode::Play { paused: false };
            return;
        }
        let had_edit_preview = self.edit_anim_preview_active;
        hydrate_world_destructibles(&mut self.state.world, &mut self.state.assets, false);
        let mut pw = clone_play_world_initialized(&self.state.world);
        self.saved_edit_settings = Some(self.state.settings.clone());
        self.saved_edit_camera = Some(self.state.camera.clone());
        self.saved_edit_scene_uri = Some(self.current_scene_uri.clone());
        self.play_fallback_camera = None;
        self.frame_probe_calls
            .store(0, std::sync::atomic::Ordering::Relaxed);
        self.bump_scene_epoch();
        self.script_playing_id_map.clear();
        self.audio.reset_play_session();
        sync_audio_bank_for_play(&mut pw, &mut self.audio);
        self.enhanced_input.reset_play_state();
        self.sync_player_input_components_for_play(&pw);
        sync_play_baked_materials_baseline_fields(
            &mut self.play_baked_materials,
            &self.entity_to_instance,
            &pw,
            true,
        );
        self.play_world = Some(pw);
        self.start_auto_play_sequencers();
        self.scripts.reset_for_play();
        self.external_vcam_poses.clear();
        self.external_vcam_pose_meta.clear();
        self.move_basis_yaw_override = None;
        self.pending_late_frame_dt = None;
        self.late_frame_mouse_delta = [0.0, 0.0];
        self.late_frame_mouse_wheel = 0.0;
        self.living_fx.reset();
        self.input.clear_all();
        self.enhanced_input.raw.clear_all();
        self.play_world_visuals_dirty = had_edit_preview;
        self.play_world_structure_dirty = false;
        self.edit_anim_preview_active = false;
        self.edit_anim_preview_bones.clear();
        self.prev_kinematic_collider_pos.clear();
        self.env_status_tags.clear();
        self.char_move_holds.clear();
        self.skinner.reset_bones_to_identity();
        self.terrain_trails.clear_contacts();
        self.vfx.reset_runtime();
        for (_, em) in self
            .state
            .world
            .ecs
            .query_mut::<&mut engine_vfx::VfxEmitterComp>()
        {
            em.reset_runtime();
        }
        self.vfx_stats = crate::vfx_bridge::VfxDispatchStats::default();
        self.chemistry_surface.mark_dirty();
        self.chem_rgba_scratch.clear();
        self.wildfire_accum_dt = 0.10;
        self.wind_state.reset();
        self.wind_streaks.reset();
        self.gpu_wind.reset();
        self.pending_water_splat_impulses.clear();
        self.prev_wind_motor_pos.clear();
        self.cached_wind_motors_gpu.clear();
        self.cached_wind_obstacles_gpu.clear();
        self.mpm.clear_kinematic_colliders();
        self.clock.reset();
        self.camera_clock_time = 0.0;
        self.play_spatial_cache = None;
        self.play_spatial_cache_dirty = true;
        self.play_surface_snapshot = None;
        self.scripts.clear_spring_arm_probe_provider();
        self.input.cursor_lock_requested = false;
        self.input.cursor_relock_on_next_click = false;
        self.pool.set_use_live(true);
        self.pending_rest_to_live_copy = true;
        self.pending_mpm_live_sync = false;
        self.dynamic_splat_active_counts.clear();
        self.pending_mpm_reset = true;
        self.pending_sim_ticks = 0;
        self.pending_script_ticks = 0;
        self.pending_anim_ticks = 0;
        self.pending_vfx_ticks = 0;
        self.pending_cinematics_ticks = 0;
        self.pending_manual_step_ticks = 0;
        self.pending_dropped_backlog = false;
        self.pending_anim_init_pose = true;
        self.mode = EngineMode::Play { paused: false };
        self.status_message =
            "Entered Play Mode (Rest -> Live GPU snapshot + Luau/GAS + Animation + MPM active)"
                .to_string();
    }

    pub fn pause_play(&mut self) {
        match self.mode {
            EngineMode::Play { paused } => {
                self.mode = EngineMode::Play { paused: !paused };
                self.status_message = if !paused {
                    "Simulation Paused (use Step to advance deterministically)".to_string()
                } else {
                    "Simulation Resumed".to_string()
                };
            }
            EngineMode::Edit => {
                self.enter_play();
                self.mode = EngineMode::Play { paused: true };
            }
        }
    }

    pub fn stop_play(&mut self) {
        if let Some(mut pw) = self.play_world.take() {
            let _ = self.scripts.notify_play_stop(&mut pw, self.clock.sim_time);
        }
        self.audio.reset_play_session();
        self.contacts.reset_runtime();
        self.play_paint_gpu.clear();
        self.pending_base_motion_delta_clear = true;
        self.script_playing_id_map.clear();
        self.scripts.reset_for_play();
        self.external_vcam_poses.clear();
        self.external_vcam_pose_meta.clear();
        self.move_basis_yaw_override = None;
        self.pending_late_frame_dt = None;
        self.late_frame_mouse_delta = [0.0, 0.0];
        self.late_frame_mouse_wheel = 0.0;
        self.living_fx.reset();
        self.input.clear_all();
        self.enhanced_input.raw.clear_all();
        self.enhanced_input.reset_play_state();
        self.debug_draw.clear();
        let _ = self
            .debug_cvars
            .set("time.scale", engine_debug::CVarValue::Float(1.0));
        self.pending_clicked_ui_nodes.clear();
        self.camera_shake = None;
        self.living_fx.reset();
        self.camera_brain.reset();
        self.external_vcam_poses.clear();
        self.external_vcam_pose_meta.clear();
        self.frame_probe_calls
            .store(0, std::sync::atomic::Ordering::Relaxed);
        self.move_basis_yaw_override = None;
        self.pending_late_frame_dt = None;
        self.late_frame_mouse_delta = [0.0, 0.0];
        self.late_frame_mouse_wheel = 0.0;
        self.camera_clock_time = 0.0;
        self.play_spatial_cache = None;
        self.play_spatial_cache_dirty = true;
        self.play_surface_snapshot = None;
        self.scripts.clear_spring_arm_probe_provider();
        self.cinematics_events.clear();
        self.edit_seq_preview_camera = None;
        self.edit_seq_preview_settings = None;
        self.broken_hlod_cells.clear();
        self.video_cache.clear_transient();
        self.renderer.clear_transient_dynamic_textures();
        self.renderer.mark_custom_graphs_persistent_dirty();
        self.pending_video_dt = 0.0;
        if let Some(rs) = self.saved_edit_settings.take() {
            self.state.settings = rs;
        }
        if let Some(cam) = self.saved_edit_camera.take() {
            self.state.camera = cam;
        }
        if let Some(uri) = self.saved_edit_scene_uri.take() {
            self.current_scene_uri = uri;
        }
        self.play_fallback_camera = None;
        self.bump_scene_epoch();
        if self.play_world_structure_dirty {
            self.state.dirty.full_asset_rebuild = true;
        } else if self.play_world_visuals_dirty {
            if world_has_mpm(&self.state.world) {
                // O(1) GPU instance restore from MpmSolver::rest_instances() (ZERO MPM rebuild, ZERO splat re-upload!)
                self.pending_mpm_rest_instance_restore = true;
            } else {
                // Non-MPM articulated/script instance moves: O(1) GPU instance restore, ZERO rebake!
                self.state.dirty.flags |= DirtyFlags::SYNC_INSTANCES;
                for &eid in self.entity_to_instance.keys() {
                    self.state.dirty.dirty_instances.insert(eid.0);
                }
            }
        }
        self.play_world_visuals_dirty = false;
        self.play_world_structure_dirty = false;
        self.play_baked_materials.clear();
        self.edit_anim_preview_active = false;
        self.edit_anim_preview_bones.clear();
        self.prev_kinematic_collider_pos.clear();
        self.env_status_tags.clear();
        self.char_move_holds.clear();
        self.skinner.reset_bones_to_identity();
        self.terrain_trails.clear_contacts();
        self.vfx.reset_runtime();
        for (_, em) in self
            .state
            .world
            .ecs
            .query_mut::<&mut engine_vfx::VfxEmitterComp>()
        {
            em.reset_runtime();
        }
        self.vfx_stats = crate::vfx_bridge::VfxDispatchStats::default();
        self.chemistry_surface.deactivate_and_restore();
        self.chem_rgba_scratch.clear();
        self.wildfire_accum_dt = 0.10;
        self.wind_state.reset();
        self.wind_streaks.reset();
        self.gpu_wind.reset();
        self.pending_water_splat_impulses.clear();
        self.gpu_wind_foliage.deactivate_and_restore();
        self.gpu_semantic_motion.deactivate();
        self.gpu_vfx.clear();
        self.prev_wind_motor_pos.clear();
        self.cached_wind_motors_gpu.clear();
        self.cached_wind_obstacles_gpu.clear();
        self.mpm.clear_kinematic_colliders();
        self.pool.clear_live_overlay();
        self.pool_splats_cpu
            .truncate(self.pool.base_splat_count as usize);
        self.pool.set_use_live(false);
        self.mpm.clear_pending_impulse();
        self.renderer.reset_volume_sim();
        self.renderer.reset_all_viewport_histories();
        self.pending_rest_to_live_copy = false;
        self.pending_mpm_live_sync = false;
        self.dynamic_splat_active_counts.clear();
        self.pending_mpm_reset = false;
        self.pending_step_ticks = 0;
        self.pending_sim_ticks = 0;
        self.pending_script_ticks = 0;
        self.pending_anim_ticks = 0;
        self.pending_vfx_ticks = 0;
        self.pending_cinematics_ticks = 0;
        self.pending_manual_step_ticks = 0;
        self.pending_dropped_backlog = false;
        self.pending_anim_init_pose = false;
        self.clock.reset();
        self.mode = EngineMode::Edit;
        self.status_message = "Stopped Play Mode — Restored Edit Snapshot".to_string();
    }

    pub fn step_sim(&mut self, frames: u32, dt: Option<f32>) {
        if !self.mode.is_playing() {
            self.enter_play();
            self.mode = EngineMode::Play { paused: true };
        }
        self.pending_step_ticks = self.pending_step_ticks.saturating_add(frames.max(1));
        self.pending_step_dt = dt;
    }

    fn resolve_scene_uri_for_path(&self, path: &Path) -> String {
        if let Some(root) = self.project.vfs.project_root() {
            if let Ok(stripped) = path.strip_prefix(root) {
                let joined = stripped
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                return format!("res://{joined}");
            }
            if let (Ok(c_root), Ok(c_path)) =
                (std::fs::canonicalize(root), std::fs::canonicalize(path))
            {
                if let Ok(stripped) = c_path.strip_prefix(&c_root) {
                    let joined = stripped
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join("/");
                    return format!("res://{joined}");
                }
            }
        }
        path.to_string_lossy().replace('\\', "/")
    }

    fn resolve_scene_uri_for_preset(&self, name: &str) -> String {
        let stem = name.trim().to_ascii_lowercase().replace('-', "_");
        for ext in ["ron", "json"] {
            let candidate = format!("res://scenes/{stem}.{ext}");
            if self.project.vfs.exists_res(&candidate) {
                return candidate;
            }
        }
        format!("preset://{stem}")
    }

    pub fn load_file(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, path: &Path) -> Result<(), String> {
        if self.mode.is_playing() {
            self.stop_play();
        }
        let mut st = load_scene_into_state(path, &mut self.reloader)?;
        let asset_vfs: Arc<dyn engine_assets::asset_server::AssetByteSource> =
            Arc::new(VfsAssetByteSource(Arc::clone(&self.project.vfs)));
        st.assets
            .set_base_dir(self.project.vfs.project_root().map(|p| p.to_path_buf()));
        st.assets.set_byte_source(Some(asset_vfs));
        self.state = st;
        self.video_cache.clear_for_scene();
        self.renderer.clear_transient_dynamic_textures();
        self.renderer.clear_custom_graphs();
        self.renderer.reset_painterly_history();
        self.renderer.reset_temporal_history();
        self.loaded_custom_graph_uris.clear();
        self.dynamic_splat_ranges.clear();
        self.dynamic_splat_active_counts.clear();
        self.pending_mpm_live_sync = false;
        self.pending_video_dt = 0.0;
        self.current_scene_uri = self.resolve_scene_uri_for_path(path);
        let _ = self.run_sync_schedule(device, queue, None);
        self.status_message = format!(
            "Loaded '{}' ({} splats, {} MPM particles)",
            self.state.world.meta.name,
            self.pool.splat_count,
            self.mpm.particle_count(),
        );
        Ok(())
    }

    /// Export the current active scene (or a single entity/subtree) to any supported standard 3D
    /// or compressed 3DGS format (`.glb`, `.gltf`, `.obj`, `.vox`, `.spz`, `.compressed.ply`,
    /// `.ply`, `.splat`, `.bin`). Single-entity `DestructibleVoxelComp` `.vox` exports preserve
    /// the exact voxel grid & material palette losslessly.
    pub fn export_asset_from_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out_path: &Path,
        entity: Option<EntityId>,
        opts: &AssetExportOptions,
        res_override: Option<f32>,
    ) -> Result<AssetFileStats, String> {
        self.flush_pending_gpu_state(device, queue);

        if let Some(eid) = entity {
            if self.active_world().hecs_entity(eid).is_none() {
                return Err(format!("Entity {} not found", eid.0));
            }
        }

        // Lossless fast-path: exporting a single active DestructibleVoxelComp leaf entity directly to `.vox`
        if opts.format == AssetFormat::Vox {
            if let Some(eid) = entity {
                let maybe_vol = {
                    let world = self.active_world();
                    let has_active_descendants = world.entity_ids().iter().any(|&id| {
                        id != eid
                            && world.is_same_or_descendant(id, eid)
                            && world.is_effective_active(id)
                    });
                    if world.is_effective_active(eid) && !has_active_descendants {
                        world.hecs_entity(eid).and_then(|e| {
                            world.ecs.get::<&DestructibleVoxelComp>(e).ok().map(|dv| {
                                let mut cloned = (*dv).clone();
                                cloned.ensure_volume().clone()
                            })
                        })
                    } else {
                        None
                    }
                };
                if let Some(vol) = maybe_vol {
                    let bytes = vox_codec::encode_voxel_volume_to_vox(&vol)?;
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent).map_err(|e| {
                                format!("Failed to create export dir '{}': {e}", parent.display())
                            })?;
                        }
                    }
                    std::fs::write(out_path, &bytes).map_err(|e| {
                        format!("Failed to write .vox export '{}': {e}", out_path.display())
                    })?;
                    let solid = vol.solid_count();
                    let raw_64b = solid.saturating_mul(64);
                    let file_bytes = bytes.len();
                    let ratio = if file_bytes > 0 {
                        raw_64b as f32 / file_bytes as f32
                    } else {
                        0.0
                    };
                    let half_x = vol.dims[0] as f32 * vol.voxel_size * 0.5;
                    let half_z = vol.dims[2] as f32 * vol.voxel_size * 0.5;
                    let height = vol.dims[1] as f32 * vol.voxel_size;
                    let stats = AssetFileStats {
                        path: out_path.display().to_string(),
                        format: AssetFormat::Vox,
                        format_label: AssetFormat::Vox.label().to_string(),
                        splat_count: solid,
                        file_bytes,
                        raw_64b_bytes: raw_64b,
                        compression_ratio: ratio,
                        bytes_per_splat: file_bytes as f32 / solid.max(1) as f32,
                        bounds_min: [-half_x, 0.0, -half_z],
                        bounds_max: [half_x, height, half_z],
                    };
                    self.status_message = format!(
                        "Exported lossless .vox ({} voxels, {} bytes)",
                        stats.splat_count, stats.file_bytes
                    );
                    return Ok(stats);
                }
            }
        }

        // Borrow world cleanly without conflicting with &mut self.state.assets
        let wb = if let Some(ref pw) = self.play_world {
            collect_world_export_splats(pw, &mut self.state.assets, entity, res_override)
        } else {
            collect_world_export_splats(
                &self.state.world,
                &mut self.state.assets,
                entity,
                res_override,
            )
        };
        if wb.splats.is_empty() {
            return Err("No active splats found to export".to_string());
        }
        let stats = export_splats_to_path(out_path, &wb.splats, opts)?;
        self.status_message = format!(
            "Exported {} ({} splats, {:.1} KB, {:.2}x vs raw)",
            stats.format_label,
            stats.splat_count,
            stats.file_bytes as f32 / 1024.0,
            stats.compression_ratio,
        );
        Ok(stats)
    }

    /// Import an external 3D / compressed 3DGS asset into the current Edit scene as a new
    /// Undo/Redo-safe ECS entity via `CommandBus::execute(EngineCommand::SpawnEntity)`.
    #[allow(clippy::too_many_arguments)]
    pub fn import_asset_into_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: CommandSource,
        path: &Path,
        name_override: Option<String>,
        as_destructible: bool,
        import_opts: &AssetImportOptions,
        transform: Transform,
    ) -> Result<(EntityId, String, usize, AssetFormat), String> {
        if self.mode.is_playing() {
            return Err("Stop Play mode before importing assets into Edit scene".to_string());
        }
        let is_fbx = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("fbx"))
            .unwrap_or(false);
        let fmt = if is_fbx {
            AssetFormat::Glb
        } else {
            AssetFormat::from_path(path).ok_or_else(|| {
                format!(
                    "Unsupported 3D asset extension for '{}'. Supported: .glb, .gltf, .obj, .stl, .skp, .vox, .spz, .compressed.ply, .ply, .splat, .bin, .spxg2, .fbx",
                    path.display()
                )
            })?
        };
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("ImportedAsset")
            .to_string();
        let entity_name = name_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(stem);

        if as_destructible {
            if fmt != AssetFormat::Vox {
                return Err(format!(
                    "--as-destructible / as_destructible currently requires a MagicaVoxel .vox file (got {})",
                    fmt.label()
                ));
            }
            let bytes = std::fs::read(path)
                .map_err(|e| format!("Failed to read .vox '{}': {e}", path.display()))?;
            let voxel_size = import_opts.res.unwrap_or(0.18);
            let asset_uri = if import_opts.vox_link_asset {
                Some(self.state.assets.path_to_project_uri(path))
            } else {
                None
            };
            let vox_opts = vox_codec::VoxDestructImportOptions {
                voxel_size,
                max_dim: engine_destruct::MAX_VOLUME_DIM,
                preserve_palette: import_opts.vox_preserve_palette,
                asset_uri,
            };
            let mut dv = vox_codec::decode_vox_to_destructible_with_options(&bytes, &vox_opts)?;
            let solid_count = dv.ensure_volume().solid_count();
            let blueprint = EntityBlueprint {
                name: entity_name.clone(),
                active: true,
                tags: vec![
                    "imported".to_string(),
                    "destructible".to_string(),
                    "vox".to_string(),
                ],
                transform,
                ..Default::default()
            }
            .with_comp("destructible_voxel", &dv);
            let receipt = self.execute_command(
                device,
                queue,
                source,
                EngineCommand::SpawnEntity { blueprint },
                None,
            )?;
            let eid = receipt
                .affected_entity
                .ok_or("SpawnEntity did not return an EntityId")?;
            return Ok((eid, entity_name, solid_count, fmt));
        }

        let aid = self.state.assets.load_file_with_options(path, import_opts)?;
        let (splat_count, uri, skel_opt, anims_clone, has_skin) = self
            .state
            .assets
            .get(aid)
            .map(|a| {
                (
                    a.splats.len(),
                    a.source_uri.clone(),
                    a.skeleton.clone(),
                    a.animations.clone(),
                    !a.skin_weights.is_empty(),
                )
            })
            .unwrap_or((
                0,
                Some(path.to_string_lossy().replace('\\', "/")),
                None,
                Vec::new(),
                false,
            ));
        if let Some(ref u) = uri {
            let resolved = self.state.assets.resolve_uri_path(u);
            if resolved.exists() {
                self.reloader.watch_asset(u.clone(), resolved);
            }
        }
        let is_stylized_mesh = matches!(
            fmt,
            AssetFormat::Glb
                | AssetFormat::Gltf
                | AssetFormat::Obj
                | AssetFormat::Stl
                | AssetFormat::Skp
                | AssetFormat::Vox
        ) && import_opts.stylize_pixel;

        let mut blueprint = EntityBlueprint {
            name: entity_name.clone(),
            active: true,
            tags: vec!["imported".to_string(), "splat_asset".to_string()],
            transform,
            ..Default::default()
        }
        .with_comp(
            "splat_asset",
            &engine_scene::scene_doc::splat_asset_ref_from_import_options(
                aid,
                uri,
                import_opts,
            ),
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [255, 255, 255],
                ramp_id: 0,
                footprint: if is_stylized_mesh {
                    engine_render_config::render_settings::FootprintShape::HardDisc
                } else {
                    engine_render_config::render_settings::FootprintShape::SoftGaussian
                },
                opacity: 1.0,
                outline_group_id: 1,
                tint_override: false,
                ..Default::default()
            },
        );
        if let Some(skel) = skel_opt {
            let (skel_comp, player_opt) = engine_scene::scene_doc::imported_skeleton_to_components(
                &skel,
                &anims_clone,
                has_skin,
            );
            blueprint = blueprint.with_comp("skeleton", &skel_comp);
            if let Some(player) = player_opt {
                blueprint = blueprint.with_comp("anim_player", &player);
            }
        }
        let receipt = self.execute_command(
            device,
            queue,
            source,
            EngineCommand::SpawnEntity { blueprint },
            None,
        )?;
        let eid = receipt
            .affected_entity
            .ok_or("SpawnEntity did not return an EntityId")?;
        Ok((eid, entity_name, splat_count, fmt))
    }

    /// Force-invalidate and live re-import all entities referencing `uri` (from Inspector Re-import or file hot-reload).
    pub fn reimport_asset_uri(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uri: &str,
    ) -> Result<usize, String> {
        if self.mode.is_playing() {
            return Err("Stop Play mode before re-importing external assets".to_string());
        }
        let trimmed = uri.trim();
        if trimmed.is_empty() {
            return Err("Empty asset URI".to_string());
        }
        let removed_ids = self.state.assets.invalidate_uri(trimmed);
        let mut updated_entities = 0usize;
        let entity_ids: Vec<EntityId> = self.state.world.entity_ids().to_vec();
        for eid in entity_ids {
            let Some(he) = self.state.world.hecs_entity(eid) else {
                continue;
            };
            let matches_uri = self
                .state
                .world
                .ecs
                .get::<&SplatAssetRefComp>(he)
                .ok()
                .map(|r| {
                    r.source_uri
                        .as_deref()
                        .map(|u| u.trim() == trimmed)
                        .unwrap_or(false)
                        || removed_ids.contains(&r.asset)
                })
                .unwrap_or(false);
            if matches_uri {
                if let Ok(mut aref) = self.state.world.ecs.get::<&mut SplatAssetRefComp>(he) {
                    let opts = engine_scene::scene_doc::import_options_from_asset_ref(&aref);
                    let src_u = aref
                        .source_uri
                        .clone()
                        .unwrap_or_else(|| trimmed.to_string());
                    let new_id = self.state.assets.ensure_uri_loaded_with_options(&src_u, &opts)?;
                    aref.asset = new_id;
                    updated_entities += 1;
                }
            }
        }
        if updated_entities > 0 || !removed_ids.is_empty() {
            let _ = self.reconcile_dirty(
                device,
                queue,
                DirtyFlags::UPLOAD_WORLD | DirtyFlags::SYNC_INSTANCES,
            );
            self.status_message = format!(
                "Re-imported '{}' ({updated_entities} entity/entities updated)",
                trimmed
            );
        }
        Ok(updated_entities)
    }

    /// Workspace root used for `.splax/runs/` Harness session & trajectory persistence.
    pub fn harness_workspace_root(&self) -> std::path::PathBuf {
        self.project
            .vfs
            .project_root()
            .map(std::path::Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")))
    }

    /// Active human-locked entity IDs loaded from `.splax/runs/active.json` (if present).
    pub fn active_locked_entities(&self) -> HashSet<u64> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ws = self.harness_workspace_root();
            if let Ok(Some(sess)) = engine_pipeline::HarnessSession::load_active(&ws) {
                return sess.spec.locked_entities.into_iter().collect();
            }
        }
        HashSet::new()
    }

    /// Compute the effective `CapabilityScope` combining `self.active_scope` with any active
    /// strict Workflow stage gate (`WorkflowRun::effective_scope`).
    /// Returns `(effective_scope, optional_workflow_stage_gate_hint)`.
    pub fn effective_agent_scope(&self) -> (engine_command::CapabilityScope, Option<String>) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ws = self.harness_workspace_root();
            if let Ok(Some(sess)) = engine_pipeline::HarnessSession::load_active(&ws) {
                if let Some(ref wf) = sess.workflow {
                    if wf.template.strict_mode && !wf.completed {
                        let wf_scope = wf.effective_scope();
                        let combined = self.active_scope.intersect(wf_scope);
                        let hint = if !wf_scope.allows(engine_command::ToolAccessMode::SceneWrite)
                            || !wf_scope.allows(engine_command::ToolAccessMode::ScriptExec)
                        {
                            Some(wf.stage_gate_hint())
                        } else {
                            None
                        };
                        return (combined, hint);
                    }
                }
            }
        }
        (self.active_scope, None)
    }

    /// Build the authoritative `ExecutionPolicy` combining `effective_agent_scope()` and active human entity locks.
    pub fn active_execution_policy(
        &self,
        dry_run: bool,
        allow_locked_override: bool,
    ) -> engine_command::ExecutionPolicy {
        let (eff_scope, _) = self.effective_agent_scope();
        engine_command::ExecutionPolicy {
            validation: engine_ecs::validation::ValidationMode::Strict,
            scope: eff_scope,
            locked_entities: self.active_locked_entities(),
            allow_locked_override,
            dry_run,
        }
    }

    /// Execute one command through `CommandBus` under an explicit `ExecutionPolicy` and reconcile dirty flags.
    pub fn execute_command_with_policy(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: CommandSource,
        cmd: EngineCommand,
        coalesce_key: Option<&str>,
        policy: &engine_command::ExecutionPolicy,
    ) -> Result<CommandReceipt, String> {
        // Durable cross-process Checkpoint/Rollback integration with active HarnessSession
        #[cfg(not(target_arch = "wasm32"))]
        if !policy.dry_run {
            if let EngineCommand::Rollback { ref name } = cmd {
                if !self.bus.has_checkpoint(name) {
                    let ws = self.harness_workspace_root();
                    if let Ok(Some(sess)) = engine_pipeline::HarnessSession::load_active(&ws) {
                        if let Ok(doc) = engine_pipeline::load_checkpoint_scene(&ws, &sess.spec.run_id, name) {
                            let load_cmd = EngineCommand::LoadSceneDoc { doc, reframe: false };
                            return self.execute_command_with_policy(
                                device,
                                queue,
                                source,
                                load_cmd,
                                None,
                                policy,
                            );
                        }
                    }
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        let ckpt_to_persist = if !policy.dry_run {
            match &cmd {
                EngineCommand::Checkpoint { name } => Some(name.clone()),
                _ => None,
            }
        } else {
            None
        };

        if self.paint_preview_dirty
            && !self.mode.is_playing()
            && matches!(
                cmd,
                EngineCommand::SetSimControl {
                    control: engine_command::command::SimControl::Play
                        | engine_command::command::SimControl::Pause
                } | EngineCommand::StepSim { .. }
                    | EngineCommand::Undo { .. }
                    | EngineCommand::Redo { .. }
                    | EngineCommand::Rollback { .. }
            )
        {
            self.sync_world_to_gpu(device, queue);
        }
        let is_world_replacement = matches!(
            cmd,
            EngineCommand::LoadSceneDoc { .. }
                | EngineCommand::LoadPreset { .. }
                | EngineCommand::Rollback { .. }
        );
        let preset_name_for_uri = match &cmd {
            EngineCommand::LoadPreset { name } => Some(name.clone()),
            _ => None,
        };
        let (mut receipt, dirty) = self
            .bus
            .execute_with_policy(&mut self.state, source, cmd, coalesce_key, policy)?;
        if !policy.dry_run {
            if is_world_replacement {
                self.camera_brain.reset();
                self.renderer.reset_all_viewport_histories();
                self.bump_scene_epoch();
            }
            if let Some(preset_name) = preset_name_for_uri {
                self.current_scene_uri = self.resolve_scene_uri_for_preset(&preset_name);
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ckpt_name) = ckpt_to_persist {
                let ws = self.harness_workspace_root();
                if let Ok(Some(sess)) = engine_pipeline::HarnessSession::load_active(&ws) {
                    let doc = SceneDoc::from_world_with_settings(
                        &self.state.world,
                        Some(self.state.settings.clone()),
                        Some(self.state.camera.clone()),
                    );
                    let _ = engine_pipeline::save_checkpoint_scene(&ws, &sess.spec.run_id, &ckpt_name, &doc);
                }
            }
            let hook_msg = self.reconcile_dirty(device, queue, dirty)?;
            if let Some(msg) = hook_msg {
                receipt.message = msg.clone();
                self.status_message = msg;
            } else {
                self.status_message = receipt.message.clone();
            }
        }
        Ok(receipt)
    }

    /// Execute a batch of commands atomically under an explicit `ExecutionPolicy`.
    pub fn execute_batch_with_policy(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: CommandSource,
        label: impl Into<String>,
        cmds: Vec<EngineCommand>,
        policy: &engine_command::ExecutionPolicy,
    ) -> Result<CommandReceipt, String> {
        if self.paint_preview_dirty
            && !self.mode.is_playing()
            && cmds.iter().any(|cmd| {
                matches!(
                    cmd,
                    EngineCommand::SetSimControl {
                        control: engine_command::command::SimControl::Play
                            | engine_command::command::SimControl::Pause
                    } | EngineCommand::StepSim { .. }
                        | EngineCommand::Undo { .. }
                        | EngineCommand::Redo { .. }
                        | EngineCommand::Rollback { .. }
                )
            })
        {
            self.sync_world_to_gpu(device, queue);
        }
        let last_preset_name = cmds.iter().rev().find_map(|c| match c {
            EngineCommand::LoadPreset { name } => Some(name.clone()),
            _ => None,
        });
        let (mut receipt, dirty) = self
            .bus
            .execute_batch_with_policy(&mut self.state, source, label, cmds, policy)?;
        if !policy.dry_run {
            if let Some(preset_name) = last_preset_name {
                self.current_scene_uri = self.resolve_scene_uri_for_preset(&preset_name);
            }
            let hook_msg = self.reconcile_dirty(device, queue, dirty)?;
            if let Some(msg) = hook_msg {
                receipt.message = msg.clone();
                self.status_message = msg;
            } else {
                self.status_message = receipt.message.clone();
            }
        }
        Ok(receipt)
    }

    /// Execute one command through `CommandBus` and immediately reconcile dirty GPU/runtime flags.
    pub fn execute_command(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: CommandSource,
        cmd: EngineCommand,
        coalesce_key: Option<&str>,
    ) -> Result<CommandReceipt, String> {
        let policy = if source == CommandSource::Ui {
            engine_command::ExecutionPolicy::lenient_ui()
        } else {
            self.active_execution_policy(false, false)
        };
        self.execute_command_with_policy(device, queue, source, cmd, coalesce_key, &policy)
    }

    pub fn execute_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: CommandSource,
        label: impl Into<String>,
        cmds: Vec<EngineCommand>,
    ) -> Result<CommandReceipt, String> {
        let policy = if source == CommandSource::Ui {
            engine_command::ExecutionPolicy::lenient_ui()
        } else {
            self.active_execution_policy(false, false)
        };
        self.execute_batch_with_policy(device, queue, source, label, cmds, &policy)
    }

    pub fn reconcile_dirty(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dirty: DirtyFlags,
    ) -> Result<Option<String>, String> {
        let extra = if dirty.is_empty() {
            None
        } else {
            Some(DirtySet::from_flags(dirty))
        };
        self.run_sync_schedule(device, queue, extra)
    }

    /// Poll RON/JSON hot-reloader and advance animation/simulation clocks for the current frame.
    pub fn tick_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
        viewport_w: u32,
        viewport_h: u32,
    ) -> u32 {
        let dt = dt.clamp(0.0001, 0.1);
        self.frame_counter = self.frame_counter.saturating_add(1);
        engine_debug::global_log_hub().set_frame_context(self.frame_counter, self.clock.sim_time);
        self.sync_debug_cvars();
        self.profiler.begin_frame(self.frame_counter);
        let inst_fps = 1.0 / dt;
        self.fps_smooth = self.fps_smooth * 0.9 + inst_fps * 0.1;
        self.frame_ms = 1000.0 / self.fps_smooth.max(1.0);
        self.debug_draw.tick(dt);

        if self.state.camera.auto_turntable {
            self.state.camera.yaw += dt * self.state.camera.turntable_speed;
        }

        // Poll RON/JSON hot-reloader (disabled in packed shipping mode)
        if !self.mode.is_playing() && !self.project.vfs.is_shipping() {
            if let Some(changed_path) = self.reloader.poll_changed_path() {
                match SceneDoc::load_from_path(&changed_path) {
                    Ok(doc) => {
                        self.reloader.last_status = format!("Hot-reloaded '{}'", doc.meta.name);
                        let _ = self.execute_command(
                            device,
                            queue,
                            CommandSource::Cli,
                            EngineCommand::LoadSceneDoc {
                                doc,
                                reframe: false,
                            },
                            None,
                        );
                    }
                    Err(err) => {
                        log::warn!("Hot-reload error: {err}");
                        self.reloader.last_status = err.clone();
                        self.status_message = err;
                    }
                }
            }
            for (changed_uri, _disk_path) in self.reloader.poll_changed_assets() {
                if let Err(err) = self.reimport_asset_uri(device, queue, &changed_uri) {
                    log::warn!("External asset hot-reload error for '{changed_uri}': {err}");
                }
            }
        }

        let vw = viewport_w.max(64);
        let vh = viewport_h.max(64);
        // Record gameplay / HUD viewport dimensions ONLY; per-viewport render sizing happens inside
        // `encode_viewport_frame` / `encode_render_stage` so Runtime dimensions never clear Scene history.
        self.last_viewport_size = (vw, vh);
        // Execute any deferred SPXG v2 milestone/completion static shadow + GI burst on a low-upload tick
        // so PCIe page uploads and static shadow rebuilds never collide on the same frame!
        let spxg_page_budget = if self.pending_spxg_milestone_refresh {
            self.pending_spxg_milestone_refresh = false;
            self.pool.mark_static_shadow_dirty();
            let burst = std::mem::take(&mut self.pending_spxg_gi_burst);
            if burst > 0 {
                self.renderer.trigger_gi_burst(burst);
            }
            2
        } else {
            8
        };
        // Pump M5 SPXG v2 fine-LOD pages under a strict 2.5 ms wall-clock budget.
        self.pump_spxg_v2_streams(device, queue, spxg_page_budget);

        // M03: Reset the shared per-display-frame spring-arm probe quota ONCE at the start of each display frame.
        self.frame_probe_calls
            .store(0, std::sync::atomic::Ordering::Relaxed);

        let (fixed_ticks, tick_dt) = match self.mode {
            EngineMode::Edit => {
                if self.state.settings.animate {
                    let adv = dt * self.state.settings.anim_speed;
                    self.elapsed_anim += adv;
                    self.pending_video_dt += adv;
                }
                (0, self.clock.fixed_dt)
            }
            EngineMode::Play { paused: false } => {
                let time_scale = self.debug_cvars.get_f32("time.scale", 1.0).clamp(0.05, 4.0);
                let acc = self.clock.accumulate_detailed(dt * time_scale);
                self.pending_dropped_backlog |= acc.dropped_backlog;
                self.elapsed_anim = self.clock.sim_time * self.state.settings.anim_speed;
                self.pending_video_dt += dt * time_scale * self.state.settings.anim_speed;
                (acc.ticks, self.clock.fixed_dt)
            }
            EngineMode::Play { paused: true } => {
                self.input.clear_frame_edges();
                return self.promote_pending_step_ticks();
            }
        };

        self.pending_sim_ticks = self.pending_sim_ticks.saturating_add(fixed_ticks);
        self.pending_script_ticks = self.pending_script_ticks.saturating_add(fixed_ticks);
        self.pending_anim_ticks = self.pending_anim_ticks.saturating_add(fixed_ticks);
        self.pending_vfx_ticks = self.pending_vfx_ticks.saturating_add(fixed_ticks);
        self.pending_cinematics_ticks = self.pending_cinematics_ticks.saturating_add(fixed_ticks);
        self.pending_sim_dt = tick_dt;

        // Godot-style per-render-frame `on_frame(ctx, self, dt)` (and initial `on_ready`) when actively playing.
        // Always flush pending ECS/Render sync and `copy_rest_to_live` BEFORE running Luau so frame-0
        // `ctx.splat.update_range` patches are never overwritten by a deferred rest->live copy!
        if matches!(self.mode, EngineMode::Play { paused: false }) {
            self.pending_late_frame_dt = Some(dt);
            if !self.state.dirty.is_empty()
                || !self.state.pending_runtime_hooks.is_empty()
                || self.pending_mpm_rest_instance_restore
            {
                self.run_sync_stages_from_flush(device, queue);
            }
            self.flush_pending_rest_to_live_copy(device, queue);
            let has_frame_scripts = self.play_world.as_ref().is_some_and(|pw| {
                pw.ecs
                    .query::<&engine_ecs::components::ScriptComp>()
                    .iter()
                    .next()
                    .is_some()
            }) || !self.project.manifest.scripts.autoloads.is_empty()
                || self.scripts.running_task_count() > 0;
            if has_frame_scripts {
                let eff_cam = self.play_camera();
                if let Some(mut pw) = self.play_world.take() {
                    let _probe_guard = self.publish_probe_snapshot_for_world(&pw);
                    self.push_script_runtime_snapshot_for_phase(&eff_cam, true, None);
                    let frame_keys_just = self.input.frame_just_pressed.clone();
                    let frame_out = self.scripts.step_frame(
                        &mut pw,
                        dt,
                        self.clock.sim_time,
                        &self.input.pressed,
                        &frame_keys_just,
                    );
                    drop(_probe_guard);
                    self.scripts.clear_spring_arm_probe_provider();
                    self.play_world = Some(pw);
                    self.input.clear_frame_edges();
                    self.apply_play_world_script_output(device, queue, &frame_out);
                }
            } else {
                self.input.clear_frame_edges();
            }

            // On zero-tick high-FPS frames (`fixed_ticks == 0`), advance ONLY CameraBrainRuntime up to
            // the exact accepted continuous simulation clock (`sim_time_f64 + accumulator_f64`) so
            // Luau `on_frame` poses & SpringArm render smoothly at 144Hz/240Hz/300Hz without double-stepping!
            if fixed_ticks == 0 {
                self.reconcile_camera_subframe_tail();
            }
        }
        fixed_ticks
    }

    /// Reconcile `CameraBrainRuntime` to the exact accepted continuous simulation time
    /// (`clock.sim_time_f64 + clock.accumulator_f64`) without advancing Sequencer or VFX.
    pub(crate) fn reconcile_camera_subframe_tail(&mut self) {
        if !self.mode.is_playing() {
            return;
        }
        if self.pending_dropped_backlog {
            self.camera_clock_time = self.clock.sim_time_f64;
            self.pending_dropped_backlog = false;
            return;
        }
        if !matches!(self.mode, EngineMode::Play { paused: false }) {
            return;
        }
        let target_t = self.clock.continuous_time_f64();
        let cam_dt = (target_t - self.camera_clock_time).max(0.0) as f32;
        if let Some(pw) = self.play_world.take() {
            let has_vcam = pw
                .ecs
                .query::<&engine_cinematics::VirtualCameraComp>()
                .iter()
                .next()
                .is_some();
            if has_vcam {
                let _ = self.step_camera_brain_for_world(&pw, cam_dt);
            } else if self.camera_brain.current_pose.is_some()
                || self.camera_brain.active_vcam.is_some()
            {
                self.camera_brain.current_pose = None;
                self.camera_brain.active_vcam = None;
            }
            self.play_world = Some(pw);
        }
        if target_t > self.camera_clock_time {
            self.camera_clock_time = target_t;
        }
    }

    /// Advance Sequencer at fixed `tick_dt` and CameraBrainRuntime by exact ledger delta for one fixed tick.
    pub(crate) fn step_sequencers_and_camera_brain_for_tick(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tick_dt: f32,
        step_end_time_f64: f64,
    ) {
        let cam_dt = if self.pending_manual_step_ticks > 0 {
            self.pending_manual_step_ticks -= 1;
            self.camera_clock_time += tick_dt as f64;
            tick_dt
        } else {
            let delta = (step_end_time_f64 - self.camera_clock_time).max(0.0) as f32;
            if step_end_time_f64 > self.camera_clock_time {
                self.camera_clock_time = step_end_time_f64;
            }
            delta
        };
        self.pending_cinematics_ticks = self.pending_cinematics_ticks.saturating_sub(1);
        self.step_sequencers_and_camera_brain_split(device, queue, tick_dt, cam_dt);
    }

    /// Promote queued `StepSim` ticks into `pending_sim_ticks`, `pending_script_ticks`, & `pending_anim_ticks`.
    fn promote_pending_step_ticks(&mut self) -> u32 {
        if self.pending_step_ticks == 0 {
            return 0;
        }
        let n = self.pending_step_ticks;
        self.pending_step_ticks = 0;
        let step_dt = self.pending_step_dt.take();
        let _ = self.clock.step_exact(n, step_dt);
        self.elapsed_anim = self.clock.sim_time * self.state.settings.anim_speed;
        self.pending_sim_ticks = self.pending_sim_ticks.saturating_add(n);
        self.pending_script_ticks = self.pending_script_ticks.saturating_add(n);
        self.pending_anim_ticks = self.pending_anim_ticks.saturating_add(n);
        self.pending_vfx_ticks = self.pending_vfx_ticks.saturating_add(n);
        self.pending_cinematics_ticks = self.pending_cinematics_ticks.saturating_add(n);
        self.pending_manual_step_ticks = self.pending_manual_step_ticks.saturating_add(n);
        self.pending_sim_dt = step_dt.unwrap_or(self.clock.fixed_dt);
        self.pending_video_dt += (n as f32) * self.pending_sim_dt * self.state.settings.anim_speed;
        n
    }

    /// Stage 2 (`ScriptAndGasStage`): advance Luau scripts, GAS active effects/tags, KCC, and per-tick
    /// Sequencer + CameraBrain step-by-step so multi-tick batches match single-step and flush paths identically!
    pub(crate) fn run_script_and_gas_ticks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        self.promote_pending_step_ticks();
        if !self.mode.is_playing() || self.pending_script_ticks == 0 {
            self.pending_script_ticks = 0;
            return false;
        }
        self.flush_pending_rest_to_live_copy(device, queue);
        let ticks = self.pending_script_ticks;
        self.pending_script_ticks = 0;
        let tick_dt = self.pending_sim_dt;
        let start_t_f64 = (self.clock.sim_time_f64 - (ticks as f64) * (tick_dt as f64)).max(0.0);

        let mut merged_out = ScriptStepOutput::default();
        if let Some(mut pw) = self.play_world.take() {
            let has_script_or_gas = pw
                .ecs
                .query::<&engine_ecs::components::ScriptComp>()
                .iter()
                .next()
                .is_some()
                || pw.ecs.query::<&AbilitySystemComp>().iter().next().is_some()
                || !self.project.manifest.scripts.autoloads.is_empty()
                || self.scripts.running_task_count() > 0
                || !self.pending_clicked_ui_nodes.is_empty();
            let has_ui_canvas = pw
                .ecs
                .query::<&engine_ui::UiCanvasComp>()
                .iter()
                .next()
                .is_some();
            for t in 0..ticks {
                let step_end_f64 = start_t_f64 + ((t + 1) as f64) * (tick_dt as f64);
                let step_time = step_end_f64 as f32;
                let eff_cam = self.effective_camera();
                if let Some((amp, mut rem, dur, freq)) = self.camera_shake {
                    rem -= tick_dt;
                    self.camera_shake = if rem > 1e-4 {
                        Some((amp, rem, dur, freq))
                    } else {
                        None
                    };
                }
                if has_ui_canvas {
                    self.poll_ui_mouse_clicks_in_world(&mut pw, &eff_cam, step_time, &mut merged_out);
                }
                let t_in = engine_core::time::Instant::now();
                self.advance_enhanced_input_tick(tick_dt);
                self.profiler
                    .record_scope_us("Input", "input", t_in.elapsed().as_micros() as u64);
                let run_scripts = has_script_or_gas
                    || !self.pending_clicked_ui_nodes.is_empty()
                    || !self.contacts.pending_script_events.is_empty();
                if run_scripts {
                    sync_luau_audio_telemetry(&self.audio, &mut self.scripts);
                    let _probe_guard = self.publish_probe_snapshot_for_world(&pw);
                    self.push_script_runtime_snapshot_for_phase(&eff_cam, false, None);
                    self.drain_pending_contact_script_events();
                    let t_sc = engine_core::time::Instant::now();
                    let out = self.scripts.step_tick(
                        &mut pw,
                        tick_dt,
                        step_time,
                        &self.input.pressed,
                        &self.input.just_pressed,
                    );
                    drop(_probe_guard);
                    self.scripts.clear_spring_arm_probe_provider();
                    self.profiler
                        .record_scope_us("ScriptAndGas", "script", t_sc.elapsed().as_micros() as u64);
                    // F06/F07: Invalidate spatial/surface caches immediately when `step_tick` mutates
                    // transforms, topology, chemistry, voxels, or terrain so same-tick triggers & cues see live data!
                    if out.structure_changed || !out.dirty_instances.is_empty() {
                        self.play_spatial_cache_dirty = true;
                    }
                    if !out.chem_injects.is_empty()
                        || !out.destruct_blasts.is_empty()
                        || !out.terrain_craters.is_empty()
                    {
                        self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
                    }
                    merged_out.extend_from(out);
                }
                if !merged_out.input_actions.is_empty() {
                    let iacts = std::mem::take(&mut merged_out.input_actions);
                    self.apply_script_input_actions(&iacts);
                }
                if !merged_out.debug_actions.is_empty() {
                    let dacts = std::mem::take(&mut merged_out.debug_actions);
                    self.apply_script_debug_actions(&dacts);
                }
                if !merged_out.vfx_actions.is_empty() {
                    let vacts = std::mem::take(&mut merged_out.vfx_actions);
                    self.apply_script_vfx_actions_in_world(&mut pw, &vacts);
                }
                if !merged_out.contact_actions.is_empty() {
                    let cacts = std::mem::take(&mut merged_out.contact_actions);
                    let mut contact_cues = Vec::new();
                    self.apply_script_contact_actions_in_world(
                        &mut pw,
                        step_time,
                        &cacts,
                        &mut contact_cues,
                    );
                    self.route_contact_gameplay_cues_in_world(
                        &mut pw,
                        step_time,
                        contact_cues,
                        Some(&mut merged_out.cues),
                    );
                }
                if let Some(locked) = merged_out.cursor_locked.take() {
                    self.input.cursor_lock_requested = locked;
                }
                if let Some(armed) = merged_out.cursor_relock_on_next_click.take() {
                    self.input.cursor_relock_on_next_click = armed;
                }
                // Apply & drain camera/sequence actions per tick so KCC immediately sees THIS tick's
                // winning camera basis and shake/trauma actions are NEVER double-applied later!
                if !merged_out.camera_actions.is_empty() || !merged_out.sequence_actions.is_empty() {
                    let cacts = std::mem::take(&mut merged_out.camera_actions);
                    let sacts = std::mem::take(&mut merged_out.sequence_actions);
                    self.play_world = Some(pw);
                    self.apply_script_camera_actions(&cacts);
                    self.apply_script_cinematics_actions(&cacts, &sacts);
                    pw = self.play_world.take().expect("play_world restored");
                }
                // Standard Gameplay Tick (2.5D NavGrid + NavAgent RVO + 3-source KCC + Anim sync + TriggerVolumes)
                let t_gp = engine_core::time::Instant::now();
                let mut landing_contacts = Vec::new();
                let (gp_moved, trigger_events) = step_play_gameplay_tick(
                    &mut pw,
                    &self.input,
                    &mut self.enhanced_input,
                    &self.project.manifest.input_actions,
                    &self.project.manifest.conventions,
                    &eff_cam,
                    self.move_basis_yaw_override,
                    &mut self.char_move_holds,
                    tick_dt,
                    &mut merged_out,
                    &mut landing_contacts,
                );
                if gp_moved {
                    self.play_spatial_cache_dirty = true;
                }
                // F06: Dispatch Luau TriggerVolume callbacks AFTER gameplay movement & transform rebuild
                // with a freshly rebuilt `WorldSpatialCache` snapshot!
                if !trigger_events.is_empty() {
                    let _trig_guard = self.publish_probe_snapshot_for_world(&pw);
                    let trig_out = self.scripts.dispatch_trigger_events(
                        &mut pw,
                        &trigger_events,
                        tick_dt,
                        step_time,
                        &self.input.pressed,
                        &self.input.just_pressed,
                    );
                    drop(_trig_guard);
                    self.scripts.clear_spring_arm_probe_provider();
                    if trig_out.structure_changed || !trig_out.dirty_instances.is_empty() {
                        self.play_spatial_cache_dirty = true;
                    }
                    if !trig_out.chem_injects.is_empty()
                        || !trig_out.destruct_blasts.is_empty()
                        || !trig_out.terrain_craters.is_empty()
                    {
                        self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
                    }
                    merged_out.extend_from(trig_out);
                }
                self.profiler
                    .record_scope_us("Gameplay", "gameplay", t_gp.elapsed().as_micros() as u64);
                engine_ecs::plugin::NativeExtensionHost::tick_all(
                    &mut self.native_plugins,
                    tick_dt,
                    true,
                );
                for (topic, payload) in
                    engine_ecs::plugin::NativeExtensionHost::drain_emitted_bus_events(
                        &mut self.native_plugins,
                    )
                {
                    log::debug!("[native-plugin bus] {topic}: {payload}");
                }

                if !landing_contacts.is_empty() {
                    let mut landing_cues = Vec::new();
                    for ev in landing_contacts {
                        let _ = self.dispatch_contact_event_in_world(
                            &mut pw,
                            step_time,
                            ev,
                            0,
                            &mut landing_cues,
                        );
                    }
                    self.route_contact_gameplay_cues_in_world(
                        &mut pw,
                        step_time,
                        landing_cues,
                        Some(&mut merged_out.cues),
                    );
                }

                // Dispatch same-tick Luau audio actions & cues, then step AudioServer / Wwise Spatial Audio!
                if !merged_out.audio_actions.is_empty() {
                    let actions = std::mem::take(&mut merged_out.audio_actions);
                    apply_script_audio_actions(
                        &pw,
                        &mut self.audio,
                        &actions,
                        &mut self.script_playing_id_map,
                    );
                }
                if !merged_out.cues.is_empty() {
                    for cue in &merged_out.cues {
                        dispatch_gameplay_cue_audio(
                            &pw,
                            &mut self.audio,
                            cue,
                            &self.project.manifest.audio.cue_routing,
                        );
                    }
                    merged_out.cues.clear();
                }
                step_play_audio_tick(&mut pw, &mut self.audio, &eff_cam, tick_dt);

                // Latch mouse delta/wheel for post-KCC `on_late_frame` before clearing edge triggers!
                self.late_frame_mouse_delta[0] += self.input.mouse_delta[0];
                self.late_frame_mouse_delta[1] += self.input.mouse_delta[1];
                self.late_frame_mouse_wheel += self.input.mouse_wheel;
                // Consume edge triggers AFTER both Script/GAS and Gameplay KCC jump have observed them!
                self.input.clear_edge_triggers();
                self.enhanced_input.clear_edge_triggers();

                self.play_world = Some(pw);
                if merged_out.structure_changed || !merged_out.dirty_instances.is_empty() {
                    self.play_spatial_cache_dirty = true;
                }
                // Advance Sequencer & CameraBrain per fixed tick so multi-tick batches match single-step/flush!
                self.step_sequencers_and_camera_brain_for_tick(device, queue, tick_dt, step_end_f64);
                pw = self.play_world.take().expect("play_world restored");
            }
            self.play_world = Some(pw);
        }
        self.apply_play_world_script_output(device, queue, &merged_out);
        true
    }

    /// Post-gameplay / post-animation, pre-`CameraBrain` late frame pass (`on_late_frame`).
    /// Gives logic-layer cameras & attachments fresh post-KCC `GlobalTransform`s, exact `WorldSpatialCache`
    /// sphere-casts, and latched frame mouse deltas with zero 1-frame lag before rendering.
    pub(crate) fn run_late_frame_scripts(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
    ) -> bool {
        let latched_delta = std::mem::take(&mut self.late_frame_mouse_delta);
        let latched_wheel = std::mem::take(&mut self.late_frame_mouse_wheel);
        let has_scripts = self.play_world.as_ref().is_some_and(|pw| {
            pw.ecs
                .query::<&engine_ecs::components::ScriptComp>()
                .iter()
                .next()
                .is_some()
        }) || !self.project.manifest.scripts.autoloads.is_empty();
        if !has_scripts {
            return false;
        }
        let eff_cam = self.effective_camera();
        let saved_delta = self.input.mouse_delta;
        let saved_wheel = self.input.mouse_wheel;
        if self.input.mouse_delta == [0.0, 0.0] && latched_delta != [0.0, 0.0] {
            self.input.mouse_delta = latched_delta;
        }
        if self.input.mouse_wheel == 0.0 && latched_wheel != 0.0 {
            self.input.mouse_wheel = latched_wheel;
        }
        let mut ran = false;
        if let Some(mut pw) = self.play_world.take() {
            let _probe_guard = self.publish_probe_snapshot_for_world(&pw);
            self.push_script_runtime_snapshot_for_phase(&eff_cam, false, None);
            let late_out = self.scripts.step_late_frame(
                &mut pw,
                dt,
                self.clock.sim_time,
                &self.input.pressed,
                &self.input.just_pressed,
            );
            drop(_probe_guard);
            self.scripts.clear_spring_arm_probe_provider();
            self.play_world = Some(pw);
            // M01: Unconditionally apply ALL deferred ScriptStepOutput actions (contact_actions,
            // scene_actions, paint_actions, etc.) so single-field outputs are never silently dropped.
            self.apply_play_world_script_output(device, queue, &late_out);
            ran = !late_out.camera_actions.is_empty()
                || !late_out.sequence_actions.is_empty()
                || !late_out.dirty_instances.is_empty()
                || late_out.structure_changed;
        }
        self.input.mouse_delta = saved_delta;
        self.input.mouse_wheel = saved_wheel;
        ran
    }

    pub(crate) fn apply_play_world_script_output(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &ScriptStepOutput,
    ) {
        for &(pos, imp, rad) in &out.impulses {
            self.mpm.queue_impulse(pos, imp, rad);
        }
        for &(pos, dir, rad, strength) in &out.fluid_impulses {
            self.renderer.push_fluid_impulse(pos, dir, rad, strength);
        }
        if out.volumes_changed {
            self.state.dirty.flags.insert(DirtyFlags::VOLUMES);
        }
        if !out.dirty_instances.is_empty() || out.structure_changed {
            self.play_spatial_cache_dirty = true;
            self.apply_play_world_visual_script_output(device, queue, out);
            if !out.dirty_instances.is_empty() {
                if let Some(mut pw) = self.play_world.take() {
                    rebuild_play_nav_for_dirty_static_entities(&mut pw, &out.dirty_instances);
                    self.play_world = Some(pw);
                }
            }
        }
        for &([x, z], channel, radius, strength) in &out.terrain_trails {
            let _ = self.inject_play_terrain_trail(x, z, channel, radius, strength);
        }
        for &([x, z], radius, depth) in &out.terrain_craters {
            self.play_spatial_cache_dirty = true;
            self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
            // Luau `flush_commands` already stamped the crater onto `play_world` so same-tick
            // callbacks observe it; reconcile GPU splats + MPM heightfield + shockwave trails ONCE!
            let _ = self.apply_play_terrain_crater_inner(device, queue, x, z, radius, depth, true);
        }
        if !out.chem_injects.is_empty() {
            // Luau `flush_commands` already injected into `play_world`; refresh GPU chemistry texture & NavGrid costs!
            if let Some(mut pw) = self.play_world.take() {
                refresh_play_nav_chemistry_costs(&mut pw);
                self.upload_world_chemistry_texture(device, queue, &mut pw, self.clock.sim_time);
                self.play_world = Some(pw);
            }
        }
        for &(entity_opt, pos, radius, power) in &out.destruct_blasts {
            self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
            self.play_spatial_cache_dirty = true;
            let _ = self.handle_destruct_blast(device, queue, entity_opt, pos, radius, power);
        }
        if !out.audio_actions.is_empty() {
            let w = self.play_world.as_ref().unwrap_or(&self.state.world);
            apply_script_audio_actions(
                w,
                &mut self.audio,
                &out.audio_actions,
                &mut self.script_playing_id_map,
            );
        }
        if !out.cues.is_empty() {
            let w = self.play_world.as_ref().unwrap_or(&self.state.world);
            for cue in &out.cues {
                dispatch_gameplay_cue_audio(
                    w,
                    &mut self.audio,
                    cue,
                    &self.project.manifest.audio.cue_routing,
                );
            }
        }
        if let Some(locked) = out.cursor_locked {
            self.input.cursor_lock_requested = locked;
        }
        if let Some(armed) = out.cursor_relock_on_next_click {
            self.input.cursor_relock_on_next_click = armed;
        }
        if !out.bus_events.is_empty() {
            for ev in &out.bus_events {
                let payload_str = ev.payload.to_string();
                engine_ecs::plugin::NativeExtensionHost::dispatch_event(
                    &self.native_plugins,
                    &ev.topic,
                    &payload_str,
                );
            }
        }
        if !out.camera_actions.is_empty() || !out.sequence_actions.is_empty() {
            self.apply_script_camera_actions(&out.camera_actions);
            self.apply_script_cinematics_actions(&out.camera_actions, &out.sequence_actions);
        }
        if !out.input_actions.is_empty() {
            self.apply_script_input_actions(&out.input_actions);
        }
        if !out.debug_actions.is_empty() {
            self.apply_script_debug_actions(&out.debug_actions);
        }
        if !out.vfx_actions.is_empty() {
            self.apply_script_vfx_actions(&out.vfx_actions);
        }
        if !out.contact_actions.is_empty() {
            let sim_time = self.clock.sim_time as f32;
            let mut contact_cues = Vec::new();
            if let Some(mut pw) = self.play_world.take() {
                self.apply_script_contact_actions_in_world(
                    &mut pw,
                    sim_time,
                    &out.contact_actions,
                    &mut contact_cues,
                );
                self.route_contact_gameplay_cues_in_world(&mut pw, sim_time, contact_cues, None);
                self.play_world = Some(pw);
            } else {
                let mut tmp = std::mem::take(&mut self.state.world);
                self.apply_script_contact_actions_in_world(
                    &mut tmp,
                    sim_time,
                    &out.contact_actions,
                    &mut contact_cues,
                );
                self.route_contact_gameplay_cues_in_world(&mut tmp, sim_time, contact_cues, None);
                self.state.world = tmp;
            }
        }
        if !out.wind_actions.is_empty() {
            self.apply_script_wind_actions(&out.wind_actions);
        }
        if !out.paint_actions.is_empty() {
            for act in &out.paint_actions {
                if let Some(mut pw) = self.play_world.take() {
                    if let Some(e) = pw.hecs_entity(act.entity) {
                        let global = pw
                            .ecs
                            .get::<&GlobalTransform>(e)
                            .map(|g| g.0)
                            .unwrap_or(Mat4::IDENTITY);
                        let lp = global.inverse().transform_point3(Vec3::from(act.world_pos));
                        let mut layer = pw
                            .ecs
                            .get::<&SplatPaintLayerComp>(e)
                            .map(|l| (*l).clone())
                            .unwrap_or_default();
                        let mut style = engine_splat::paint::PaintStrokeStyle {
                            color: act.color,
                            opacity: 1.0,
                            hardness: 0.85,
                            ..Default::default()
                        };
                        if act.roughness.is_some() || act.metallic.is_some() {
                            if let Some(mut preset) = engine_splat::paint::PaintMaterialPreset::default_palette()
                                .into_iter()
                                .next()
                            {
                                let idx = layer.palette.len().min(62) as u8 + 1;
                                preset.name = format!("ScriptDecal_{idx}");
                                preset.metallic = act.metallic.unwrap_or(0.05);
                                preset.roughness = act.roughness.unwrap_or(0.55);
                                layer.palette.push(preset);
                                style.material_slot = Some(idx);
                            }
                        }
                        layer.ops.push(engine_splat::paint::PaintOp::Stroke {
                            dabs: vec![engine_splat::paint::PaintDab {
                                pos: lp.to_array(),
                                normal: [0.0, 1.0, 0.0],
                                radius: act.radius,
                            }],
                            style,
                        });
                        let _ = pw.ecs.insert_one(e, layer);
                    }
                    self.rebuild_play_gpu_world(device, queue, &mut pw);
                    self.play_world = Some(pw);
                }
            }
        }
        if let Some(scene_act) = out.scene_actions.last().cloned() {
            let target_uri = match scene_act {
                crate::script_shim::ScriptSceneAction::Load { uri } => uri,
                crate::script_shim::ScriptSceneAction::Reload => self.current_scene_uri.clone(),
            };
            if !target_uri.trim().is_empty() {
                if let Err(err) = self.transition_play_scene(device, queue, &target_uri) {
                    log::error!("ctx.scene transition failed for '{target_uri}': {err}");
                    self.status_message = err;
                }
            }
        }
        self.apply_render_ext_script_output(device, queue, out);
    }

    fn apply_render_ext_script_output(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &ScriptStepOutput,
    ) {
        use crate::script_shim::{ScriptRenderExtCmd, ScriptTextureCmd};
        use engine_render_config::render_ext::DynamicTextureFormat;
        use engine_splat::types::{AnimMode, FootprintShape, SplatGpu};

        for cmd in &out.render_cmds {
            match cmd {
                ScriptRenderExtCmd::LoadGraph { uri } => {
                    if let Err(e) = self.load_custom_render_graph_uri(device, queue, uri) {
                        log::warn!("ctx.render.load_graph('{uri}') failed: {e}");
                    }
                }
                ScriptRenderExtCmd::SetGraphEnabled { name, enabled } => {
                    self.renderer.set_custom_graph_enabled(name, *enabled);
                }
                ScriptRenderExtCmd::SetParamFloats {
                    graph,
                    buffer,
                    values,
                } => {
                    if let Err(e) = self
                        .renderer
                        .set_custom_graph_param(queue, graph, buffer, values)
                    {
                        log::warn!("ctx.render.set_param('{graph}', '{buffer}') failed: {e}");
                    }
                }
                ScriptRenderExtCmd::ApplyLightingPreset { uri_or_json } => {
                    let trimmed = uri_or_json.trim();
                    let parsed = if trimmed.starts_with('{') {
                        serde_json::from_str::<engine_render_config::render_settings::LightingAtmospherePreset>(
                            trimmed,
                        )
                        .map_err(|e| format!("Invalid lighting preset JSON table: {e}"))
                    } else {
                        self.project.vfs.read_res_string(trimmed).and_then(|text| {
                            ron::from_str::<engine_render_config::render_settings::LightingAtmospherePreset>(
                                &text,
                            )
                            .or_else(|_| serde_json::from_str(&text))
                            .map_err(|e| format!("Invalid LightingAtmospherePreset '{trimmed}': {e}"))
                        })
                    };
                    match parsed {
                        Ok(preset) => preset.apply_to(&mut self.state.settings),
                        Err(e) => log::warn!("ctx.render.apply_lighting_preset failed: {e}"),
                    }
                }
                ScriptRenderExtCmd::SetLodBias { bias } => {
                    self.state.settings.lod.lod_bias = bias.clamp(0.1, 4.0);
                }
                ScriptRenderExtCmd::SetForcedLod { level } => {
                    self.state.settings.lod.forced_lod = level.map(|v| v.min(6));
                }
                ScriptRenderExtCmd::SetHlodEnabled { enabled } => {
                    self.state.settings.lod.hlod_enabled = *enabled;
                }
            }
        }

        let mut frame_upload_pixels: usize = 0;
        let mut upload_budget_warned = false;
        for cmd in &out.texture_cmds {
            match cmd {
                ScriptTextureCmd::Create {
                    name,
                    width,
                    height,
                    format,
                } => {
                    let fmt = DynamicTextureFormat::from_str_name(format).unwrap_or_default();
                    let _ = self
                        .renderer
                        .dynamic_textures_mut()
                        .ensure_slot(device, name, *width, *height, fmt);
                }
                ScriptTextureCmd::UploadRgba8 {
                    name,
                    width,
                    height,
                    srgb,
                    bytes,
                } => {
                    let pixels = (*width as usize).saturating_mul(*height as usize);
                    let next_total = frame_upload_pixels.saturating_add(pixels);
                    if next_total > engine_render_config::render_ext::SCRIPT_TEX_UPLOAD_MAX_PIXELS {
                        log::warn!(
                            "[script-tex] Rejected ctx.texture.upload_rgba8('{name}', {width}x{height}): \
                             per-frame upload budget ({next_total} > {} pixels) exceeded. \
                             Avoid CPU soft-rasterizing into dynamic textures; render 3D scenes via 3DGS splats/meshes.",
                            engine_render_config::render_ext::SCRIPT_TEX_UPLOAD_MAX_PIXELS
                        );
                        continue;
                    }
                    frame_upload_pixels = next_total;
                    if !upload_budget_warned
                        && frame_upload_pixels > engine_render_config::render_ext::SCRIPT_TEX_UPLOAD_WARN_PIXELS
                    {
                        upload_budget_warned = true;
                        log::warn!(
                            "[script-tex] High per-frame texture upload ({frame_upload_pixels} > {} pixels) on slot '{name}'",
                            engine_render_config::render_ext::SCRIPT_TEX_UPLOAD_WARN_PIXELS
                        );
                    }
                    let _ = self.renderer.dynamic_textures_mut().upload_rgba8(
                        device,
                        queue,
                        name,
                        *width,
                        *height,
                        *srgb,
                        bytes,
                    );
                }
                ScriptTextureCmd::DrawTextGrid {
                    name,
                    cols,
                    rows,
                    text,
                    fg,
                    bg,
                } => {
                    let c = (*cols).clamp(1, 256) as usize;
                    let r = (*rows).clamp(1, 128) as usize;
                    let mut cells = vec![b' '; c * r];
                    for (ri, line) in text.lines().take(r).enumerate() {
                        for (ci, ch) in line.bytes().take(c).enumerate() {
                            cells[ri * c + ci] = ch;
                        }
                    }
                    let _ = self.renderer.dynamic_textures_mut().draw_text_grid(
                        device,
                        queue,
                        name,
                        *cols,
                        *rows,
                        &cells,
                        *fg,
                        *bg,
                    );
                }
            }
        }

        if (!out.splat_patches.is_empty() || !out.splat_active_counts.is_empty())
            && self.pending_rest_to_live_copy
        {
            // Flush any pending rest->live copy BEFORE patching `live_splats_buf` so same-frame
            // `spawn_particle_burst` / `rebuild_play_gpu_world` + `ctx.splat.update_range` writes
            // are never overwritten later in the frame by a deferred `encode_rest_to_live_copy`!
            self.pool.ensure_live_allocated(device, queue);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("flush_rest_to_live_before_splat_patch"),
            });
            self.encode_rest_to_live_copy(&mut enc);
            queue.submit(Some(enc.finish()));
            self.pending_rest_to_live_copy = false;
            self.skinner.mark_dirty();
            self.terrain_trails.mark_dirty();
            self.chemistry_surface.mark_dirty();
        }

        for patch in &out.splat_patches {
            let abs_off = if patch.entity.0 == 0 {
                patch.offset
            } else if let Some(&(base, cap)) = self.dynamic_splat_ranges.get(&patch.entity) {
                if patch.offset >= cap {
                    continue;
                }
                base + patch.offset
            } else {
                continue;
            };
            let max_len = if patch.entity.0 == 0 {
                patch.splats.len()
            } else {
                let cap = self.dynamic_splat_ranges[&patch.entity].1;
                patch.splats.len().min((cap - patch.offset) as usize)
            };
            let (default_fp, default_ramp, default_outline_group) = if patch.entity.0 != 0 {
                let w = self.active_world();
                if let Some(he) = w.hecs_entity(patch.entity) {
                    if let Ok(mat) = w.ecs.get::<&engine_splat::MaterialComp>(he) {
                        (mat.footprint, mat.ramp_id, mat.outline_group_id)
                    } else {
                        (FootprintShape::default(), 0u8, 0u16)
                    }
                } else {
                    (FootprintShape::default(), 0u8, 0u16)
                }
            } else {
                (FootprintShape::default(), 0u8, 0u16)
            };
            let gpu_splats: Vec<SplatGpu> = patch.splats[..max_len]
                .iter()
                .map(|pt| {
                    let sx = pt.scale[0].max(1e-4);
                    let sy = pt.scale[1].max(1e-4);
                    let sz = pt.scale[2].max(1e-4);
                    let cov = if let Some(r) = pt.rot {
                        let q_raw = glam::Quat::from_xyzw(r[0], r[1], r[2], r[3]);
                        let q = if q_raw.length_squared() > 1e-8 {
                            q_raw.normalize()
                        } else {
                            glam::Quat::IDENTITY
                        };
                        let rot_m = glam::Mat3::from_quat(q);
                        let m0 = rot_m.x_axis * sx;
                        let m1 = rot_m.y_axis * sy;
                        let m2 = rot_m.z_axis * sz;
                        let r0 = Vec3::new(m0.x, m1.x, m2.x);
                        let r1 = Vec3::new(m0.y, m1.y, m2.y);
                        let r2 = Vec3::new(m0.z, m1.z, m2.z);
                        [
                            r0.dot(r0),
                            r0.dot(r1),
                            r0.dot(r2),
                            r1.dot(r1),
                            r1.dot(r2),
                            r2.dot(r2),
                        ]
                    } else {
                        [sx * sx, 0.0, 0.0, sy * sy, 0.0, sz * sz]
                    };
                    let fp = pt
                        .footprint
                        .and_then(|idx| FootprintShape::ALL.get(idx as usize).copied())
                        .unwrap_or(default_fp);
                    let ramp = pt
                        .ramp_id
                        .map(|r| r.min(255) as u8)
                        .unwrap_or(default_ramp);
                    let kind_id = pt
                        .outline_group_id
                        .map(|g| g.min(u16::MAX as u32) as u16)
                        .unwrap_or(default_outline_group);
                    let mut sp = SplatGpu::new(
                        Vec3::from(pt.pos),
                        pt.opacity,
                        cov,
                        pt.color,
                        ramp,
                        kind_id,
                        fp,
                        0,
                        Vec3::from(pt.normal),
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    );
                    if let Some(ms) = pt.mat_slot {
                        sp.cov1_kind[3] =
                            engine_splat::types::pack_kind_footprint_mat(kind_id, fp, 0, ms);
                    }
                    sp
                })
                .collect();
            if let Ok(n) = self.pool.patch_splat_slice(queue, abs_off, &gpu_splats) {
                let start = abs_off as usize;
                let end = (start + n).min(self.pool_splats_cpu.len());
                if end > start {
                    self.pool_splats_cpu[start..end].copy_from_slice(&gpu_splats[..(end - start)]);
                }
                if patch.entity.0 != 0 {
                    let prev_active = self
                        .dynamic_splat_active_counts
                        .get(&patch.entity)
                        .copied()
                        .unwrap_or(0);
                    self.dynamic_splat_active_counts
                        .insert(patch.entity, prev_active.max(patch.offset + (n as u32)));
                }
            }
        }

        for cmd in &out.splat_active_counts {
            let Some(&(base, cap)) = self.dynamic_splat_ranges.get(&cmd.entity) else {
                continue;
            };
            let target = cmd.count.min(cap);
            let prev = self
                .dynamic_splat_active_counts
                .get(&cmd.entity)
                .copied()
                .unwrap_or(cap);
            if target < prev {
                let placeholder = SplatGpu::new(
                    Vec3::ZERO,
                    0.0,
                    [0.0001, 0.0, 0.0, 0.0001, 0.0, 0.0001],
                    [0, 0, 0],
                    0,
                    0,
                    FootprintShape::default(),
                    0,
                    Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                let mut cur = target;
                while cur < prev {
                    let chunk = ((prev - cur) as usize).min(16_384);
                    let zeros = vec![placeholder; chunk];
                    if let Ok(n) = self.pool.patch_splat_slice(queue, base + cur, &zeros) {
                        let start = (base + cur) as usize;
                        let end = (start + n).min(self.pool_splats_cpu.len());
                        if end > start {
                            self.pool_splats_cpu[start..end]
                                .copy_from_slice(&zeros[..(end - start)]);
                        }
                        if n == 0 {
                            break;
                        }
                        cur += n as u32;
                    } else {
                        break;
                    }
                }
            }
            self.dynamic_splat_active_counts.insert(cmd.entity, target);
        }
    }

    /// Push live keyboard/mouse, camera, viewport, UI clicks & scene URI into `LuauRuntime`.
    fn push_script_runtime_snapshot_for_phase(
        &mut self,
        eff_cam: &OrbitCamera,
        is_frame_phase: bool,
        basis_override: Option<([f32; 2], [f32; 2])>,
    ) {
        let clicked = std::mem::take(&mut self.pending_clicked_ui_nodes);
        let (vw, vh) = self.last_viewport_size;
        if self.cvar_snapshot_dirty || !self.debug_cvars.dirty_cvars.is_empty() {
            self.cached_cvar_snapshot.clear();
            for e in self.debug_cvars.list(None) {
                self.cached_cvar_snapshot.insert(e.name, e.value.as_string());
            }
            self.cvar_snapshot_dirty = false;
        }
        let (fwd_xz, right_xz) = basis_override.unwrap_or_else(|| {
            crate::gameplay::camera_horizontal_basis(eff_cam, self.move_basis_yaw_override)
        });
        let (keys_just_released, mouse_delta, mouse_wheel, mouse_just_pressed, capture_clicked) =
            if is_frame_phase {
                (
                    self.input.frame_just_released.clone(),
                    self.input.frame_mouse_delta,
                    self.input.frame_mouse_wheel,
                    self.input.frame_mouse_just_pressed,
                    self.input.frame_cursor_capture_clicked,
                )
            } else {
                (
                    self.input.just_released.clone(),
                    self.input.mouse_delta,
                    self.input.mouse_wheel,
                    self.input.mouse_just_pressed,
                    self.input.cursor_capture_clicked,
                )
            };
        self.scripts
            .set_runtime_snapshot(crate::script_shim::ScriptRuntimeSnapshot {
                keys_just_released,
                mouse_pos: self.input.mouse_pos,
                mouse_delta,
                mouse_wheel,
                mouse_pressed: self.input.mouse_pressed,
                mouse_just_pressed,
                cursor_locked: self.input.cursor_locked,
                cursor_capture_clicked: capture_clicked,
                input_actions: self.project.manifest.input_actions.clone(),
                enhanced_input: crate::script_shim::EnhancedInputSnapshot::from_engine(
                    &self.enhanced_input,
                ),
                cvar_snapshot: self.cached_cvar_snapshot.clone(),
                profiler_stats: self.profiler.stats(),
                camera_eye: eff_cam.eye_position().to_array(),
                camera_target: eff_cam.target.to_array(),
                camera_fov_deg: eff_cam.fov_y_deg,
                camera_forward_xz: fwd_xz,
                camera_right_xz: right_xz,
                viewport_size: [vw.max(64), vh.max(64)],
                clicked_ui_nodes: clicked,
                current_scene_uri: self.current_scene_uri.clone(),
                contact_matrix_version: self.contacts.registry.version(),
            });
        let cur_contact_ver = self.contacts.registry.version();
        if cur_contact_ver != self.last_pushed_contact_matrix_version {
            self.scripts
                .set_contact_registry(Some(Arc::new(self.contacts.registry.clone())));
            self.last_pushed_contact_matrix_version = cur_contact_ver;
        }
    }

    fn sync_player_input_components_for_play(&mut self, pw: &GameWorld) {
        for (_, (ea, pi)) in pw
            .ecs
            .query::<(&EffectiveActive, &engine_input::PlayerInputComp)>()
            .iter()
        {
            if !ea.0 || !pi.auto_possess {
                continue;
            }
            let p = self.enhanced_input.player_mut(pi.player_index);
            if let Some(slot) = pi.paired_gamepad_slot {
                p.paired_gamepad = (slot as usize).min(engine_input::MAX_GAMEPADS - 1);
            }
            if !pi.default_contexts.is_empty() {
                p.clear_contexts();
                for c in &pi.default_contexts {
                    p.add_context(c.context.clone(), c.priority);
                }
            }
        }
    }

    fn advance_enhanced_input_tick(&mut self, tick_dt: f32) {
        let playing_replay = self.enhanced_input.replay.is_playing();
        if !playing_replay {
            self.enhanced_input.sync_from_legacy(&self.input);
        }
        self.enhanced_input.tick(tick_dt);
        // Mirror replayed keys & mouse back into `self.input` so legacy `ctx.input.is_pressed` & UI clicks replay deterministically!
        if playing_replay {
            self.input.pressed.clear();
            self.input.just_pressed.clear();
            self.input.just_released.clear();
            for &kc in &self.enhanced_input.raw.keys_down {
                self.input.pressed.insert(kc.legacy_token().to_string());
            }
            for &kc in &self.enhanced_input.raw.keys_just_pressed {
                self.input.just_pressed.insert(kc.legacy_token().to_string());
            }
            for &kc in &self.enhanced_input.raw.keys_just_released {
                self.input.just_released.insert(kc.legacy_token().to_string());
            }
            for i in 0..3 {
                self.input.mouse_pressed[i] = self.enhanced_input.raw.mouse_buttons[i];
                self.input.mouse_just_pressed[i] = self.enhanced_input.raw.mouse_just_pressed[i];
                self.input.mouse_just_released[i] = self.enhanced_input.raw.mouse_just_released[i];
            }
            self.input.mouse_pos = self.enhanced_input.raw.mouse_pos;
            self.input.mouse_delta = self.enhanced_input.raw.mouse_delta;
            self.input.mouse_wheel = self.enhanced_input.raw.mouse_wheel;
        }
    }

    /// Persist a player's Enhanced Input binding overrides to `user://input_overrides*.ron`.
    pub fn save_input_overrides(&self, player_index: u8) {
        if let Ok(text) = self
            .enhanced_input
            .player(player_index)
            .overrides
            .to_ron_pretty()
        {
            let key = if player_index == 0 {
                "input_overrides.ron".to_string()
            } else {
                format!("input_overrides_p{player_index}.ron")
            };
            let _ = self.project.vfs.write_user_bytes(&key, text.as_bytes());
        }
    }

    /// Clear a player's Enhanced Input binding overrides and persist the reset file.
    pub fn reset_input_overrides(&mut self, player_index: u8) {
        self.enhanced_input
            .player_mut(player_index)
            .overrides
            .clear();
        self.save_input_overrides(player_index);
    }

    pub fn apply_script_input_actions(
        &mut self,
        actions: &[crate::script_shim::ScriptInputAction],
    ) {
        use crate::script_shim::ScriptInputAction;
        for act in actions {
            match act {
                ScriptInputAction::AddContext {
                    player_index,
                    context,
                    priority,
                } => {
                    self.enhanced_input
                        .player_mut(*player_index)
                        .add_context(context.clone(), *priority);
                }
                ScriptInputAction::RemoveContext {
                    player_index,
                    context,
                } => {
                    self.enhanced_input
                        .player_mut(*player_index)
                        .remove_context(context);
                }
                ScriptInputAction::ClearContexts { player_index } => {
                    self.enhanced_input.player_mut(*player_index).clear_contexts();
                }
                ScriptInputAction::ConsumeBuffered {
                    player_index,
                    action,
                } => {
                    self.enhanced_input
                        .player_mut(*player_index)
                        .consume_buffered_action(action);
                }
                ScriptInputAction::BeginRebind {
                    player_index,
                    context,
                    action,
                    mapping_index,
                    timeout_sec,
                } => {
                    self.enhanced_input.begin_rebind(
                        *player_index,
                        context.clone(),
                        action.clone(),
                        *mapping_index,
                        *timeout_sec,
                    );
                }
                ScriptInputAction::CancelRebind => {
                    self.enhanced_input.cancel_rebind();
                }
                ScriptInputAction::SaveOverrides { player_index } => {
                    self.save_input_overrides(*player_index);
                }
                ScriptInputAction::ResetOverrides { player_index } => {
                    self.reset_input_overrides(*player_index);
                }
                ScriptInputAction::PlayRumble {
                    player_index,
                    low_freq,
                    high_freq,
                    duration_sec,
                } => {
                    self.enhanced_input.play_rumble(
                        *player_index,
                        *low_freq,
                        *high_freq,
                        *duration_sec,
                    );
                }
                ScriptInputAction::StopRumble { player_index } => {
                    self.enhanced_input.stop_rumble(*player_index);
                }
            }
        }
    }

    /// Enable rotating JSONL log file under `user://logs/splax.jsonl` (called by Studio & Player per A1).
    pub fn enable_project_log_file(&self, role: &str) {
        if !self.project.manifest.debug.log_to_file {
            return;
        }
        let log_path = self.project.vfs.user_data_root().join("logs").join("splax.jsonl");
        let max_bytes = (self.project.manifest.debug.max_log_file_mb.max(1) as u64) * 1024 * 1024;
        let meta = serde_json::json!({
            "role": role,
            "pid": std::process::id(),
            "project": self.project.manifest.name,
            "scene": self.state.world.meta.name,
            "shipping": self.project.vfs.is_shipping(),
        });
        if let Err(e) = engine_debug::global_log_hub().enable_file_sink(
            log_path,
            max_bytes,
            engine_debug::DEFAULT_ROTATE_KEEP_FILES,
            Some(meta),
        ) {
            log::warn!("Could not open rotating log file: {e}");
        }
    }

    /// Synchronize dirty CVar changes (`log.*`, `r.*`, `debug.*`, `prof.*`, `sim.pause`) into live subsystems.
    pub fn sync_debug_cvars(&mut self) {
        let dirty = self.debug_cvars.drain_dirty();
        if !dirty.is_empty() {
            self.cvar_snapshot_dirty = true;
        }
        for name in dirty {
            match name.as_str() {
                "log.level" => {
                    if let Some(s) = self.debug_cvars.get_string("log.level") {
                        if let Some(lvl) = engine_debug::LogLevel::parse(&s) {
                            engine_debug::global_log_hub().set_min_level(lvl);
                        }
                    }
                }
                "log.file_enabled" => {
                    if self.debug_cvars.get_bool("log.file_enabled", true) {
                        self.enable_project_log_file("runtime");
                    } else {
                        engine_debug::global_log_hub().disable_file_sink();
                    }
                }
                "r.debug_view" => {
                    if let Some(s) = self.debug_cvars.get_string("r.debug_view") {
                        if let Some(dv) = parse_debug_view_token(&s) {
                            self.state.settings.debug_view = dv;
                        }
                    }
                }
                "r.pixel_scale" => {
                    let sc = self.debug_cvars.get_i64("r.pixel_scale", 2).clamp(1, 6) as u32;
                    self.state.settings.pixel_scale = sc;
                }
                "r.style_preset" => {
                    if let Some(s) = self.debug_cvars.get_string("r.style_preset") {
                        match s.trim().to_ascii_lowercase().as_str() {
                            "none" | "none_pbr" | "pbr" | "raw" | "off" | "desktop_realistic" | "realistic" => {
                                self.state.settings.apply_none_pbr_preset();
                            }
                            "web_mobile" | "web" | "mobile" => {
                                self.state.settings.apply_web_mobile_preset();
                            }
                            "stylized" | "stylized_pbr_pixel" | "pixel" => {
                                self.state.settings.apply_stylized_pbr_pixel_preset();
                            }
                            "painterly" | "painterly_oil" | "oil" => {
                                self.state.settings.apply_painterly_oil_preset();
                            }
                            "painterly_impasto" | "impasto" => {
                                self.state.settings.apply_painterly_impasto_preset();
                            }
                            "painterly_watercolor" | "watercolor" => {
                                self.state.settings.apply_painterly_watercolor_preset();
                            }
                            "painterly_anime_cel" | "painterly_anime" | "anime_cel" | "anime" | "manga" => {
                                self.state.settings.apply_painterly_anime_cel_preset();
                            }
                            _ => {}
                        }
                    }
                }
                "debug.draw" => {
                    self.debug_draw.enabled = self.debug_cvars.get_bool("debug.draw", true);
                }
                "debug.draw.camera" => {
                    let show = self.debug_cvars.get_bool("debug.draw.camera", true);
                    if show {
                        self.debug_draw
                            .disabled_categories
                            .remove(&engine_debug::DebugDrawCategory::Camera);
                    } else {
                        self.debug_draw
                            .disabled_categories
                            .insert(engine_debug::DebugDrawCategory::Camera);
                    }
                }
                "prof.enabled" => {
                    self.profiler.enabled = self.debug_cvars.get_bool("prof.enabled", true);
                }
                "sim.pause" => {
                    let want_pause = self.debug_cvars.get_bool("sim.pause", false);
                    if self.mode.is_playing() {
                        self.mode = EngineMode::Play { paused: want_pause };
                    }
                }
                _ => {}
            }
        }
    }

    pub fn apply_script_debug_actions(&mut self, actions: &[crate::script_shim::ScriptDebugAction]) {
        use crate::script_shim::ScriptDebugAction;
        for act in actions {
            match act {
                ScriptDebugAction::Draw {
                    primitive,
                    color,
                    category,
                    duration_sec,
                    thickness,
                } => {
                    self.debug_draw
                        .push(primitive.clone(), *color, *category, *duration_sec, *thickness);
                }
                ScriptDebugAction::ClearDraw => {
                    self.debug_draw.clear();
                }
                ScriptDebugAction::CVarSet { name, value } => {
                    if let Err(e) = self.debug_cvars.set_from_str(name, value) {
                        log::warn!("Luau cvar_set('{name}') rejected: {e}");
                    }
                    self.sync_debug_cvars();
                }
                ScriptDebugAction::ConsoleExec { line } => {
                    let res = self.debug_cvars.execute_line(line);
                    if !res.ok {
                        log::warn!("Luau debug.exec('{line}'): {}", res.output);
                    }
                    self.sync_debug_cvars();
                }
                ScriptDebugAction::ProfileScope { name, duration_us } => {
                    self.profiler
                        .record_scope_us(name.clone(), "luau", *duration_us);
                }
            }
        }
    }

    /// Build a compact, token-efficient unified diagnostic JSON bundle for Coding Agents (`splax debug bundle`).
    pub fn build_debug_bundle_json(
        &self,
        since_seq: Option<u64>,
        since_mark: Option<&str>,
    ) -> serde_json::Value {
        let log_summary = engine_debug::global_log_hub().summary(since_seq, since_mark, 10);
        let prof_stats = self.profiler.stats();
        let rg = self.renderer.last_graph_stats();
        let active_cvars: serde_json::Map<String, serde_json::Value> = self
            .debug_cvars
            .list(None)
            .into_iter()
            .map(|e| (e.name, serde_json::json!(e.value)))
            .collect();
        serde_json::json!({
            "project": self.project.manifest.name,
            "scene": self.state.world.meta.name,
            "mode": self.mode.label(),
            "shipping": self.project.vfs.is_shipping(),
            "frame": self.frame_counter,
            "sim_time": self.clock.sim_time,
            "fps_smooth": self.fps_smooth,
            "world": {
                "entity_count": self.active_world().entity_count(),
                "splat_count": self.pool.splat_count,
                "mpm_particles": self.mpm.particle_count(),
                "debug_draw_primitives": self.debug_draw.len(),
            },
            "render_graph": {
                "passes_total": rg.total_passes,
                "passes_live": rg.live_passes,
                "passes_culled": rg.culled_passes,
                "live_transient_textures": rg.live_transient_textures,
                "live_transient_buffers": rg.live_transient_buffers,
            },
            "profiler": prof_stats,
            "log_summary": log_summary,
            "cvars": active_cvars,
            "log_file": engine_debug::global_log_hub().file_sink_path().map(|p| p.display().to_string()),
        })
    }

    fn apply_script_camera_actions(&mut self, actions: &[crate::script_shim::ScriptCameraAction]) {
        use crate::script_shim::ScriptCameraAction;
        for act in actions {
            match act {
                ScriptCameraAction::SetPose {
                    entity,
                    pos,
                    rot_deg,
                } => {
                    let updated_comp = entity.and_then(|eid| {
                        let pw = self.play_world.as_mut()?;
                        let e = pw.hecs_entity(eid)?;
                        let mut tr = pw.ecs.get::<&mut Transform>(e).ok()?;
                        tr.pos = *pos;
                        if let Some(r) = rot_deg {
                            tr.rot_deg = *r;
                        }
                        Some(())
                    });
                    if updated_comp.is_some() {
                        if let Some(pw) = self.play_world.as_mut() {
                            pw.rebuild_children_and_transforms();
                        }
                    } else {
                        let fallback = self
                            .play_fallback_camera
                            .get_or_insert_with(|| self.state.camera.clone());
                        let eye = Vec3::from(*pos);
                        if let Some(r) = rot_deg {
                            let pitch = r[0].to_radians();
                            let yaw = r[1].to_radians();
                            let fwd = Vec3::new(
                                yaw.sin() * pitch.cos(),
                                -pitch.sin(),
                                -yaw.cos() * pitch.cos(),
                            )
                            .normalize_or_zero();
                            let dist = fallback.distance.max(1.0);
                            fallback.target = eye + fwd * dist;
                            fallback.yaw = yaw;
                            fallback.pitch = pitch;
                        } else {
                            let delta = eye - fallback.target;
                            let dist = delta.length().max(0.25);
                            fallback.distance = dist;
                            fallback.yaw = delta.x.atan2(delta.z);
                            fallback.pitch = (delta.y / dist).clamp(-0.98, 0.98).asin();
                        }
                    }
                }
                ScriptCameraAction::LookAt { entity, target } => {
                    let tgt = Vec3::from(*target);
                    let mut applied_ent = false;
                    if let Some(eid) = *entity {
                        if let Some(pw) = self.play_world.as_mut() {
                            if let Some(e) = pw.hecs_entity(eid) {
                                let eye = pw
                                    .ecs
                                    .get::<&Transform>(e)
                                    .map(|t| Vec3::from(t.pos))
                                    .unwrap_or(Vec3::ZERO);
                                let d = (tgt - eye).normalize_or_zero();
                                if d.length_squared() > 1e-6 {
                                    let yaw = d.x.atan2(-d.z).to_degrees();
                                    let pitch = (-d.y).clamp(-0.99, 0.99).asin().to_degrees();
                                    if let Ok(mut tr) = pw.ecs.get::<&mut Transform>(e) {
                                        tr.rot_deg = [pitch, yaw, 0.0];
                                    }
                                    applied_ent = true;
                                }
                            }
                            if applied_ent {
                                pw.rebuild_children_and_transforms();
                            }
                        }
                    }
                    if !applied_ent {
                        let fallback = self
                            .play_fallback_camera
                            .get_or_insert_with(|| self.state.camera.clone());
                        let eye = fallback.eye_position();
                        fallback.target = tgt;
                        let delta = eye - tgt;
                        let dist = delta.length().max(0.25);
                        fallback.distance = dist;
                        fallback.yaw = delta.x.atan2(delta.z);
                        fallback.pitch = (delta.y / dist).clamp(-0.98, 0.98).asin();
                    }
                }
                ScriptCameraAction::SetFov { entity, fov_deg } => {
                    let fov = fov_deg.clamp(10.0, 140.0);
                    if let Some(eid) = *entity {
                        if let Some(pw) = self.play_world.as_mut() {
                            if let Some(e) = pw.hecs_entity(eid) {
                                if let Ok(mut cam) = pw.ecs.get::<&mut engine_ecs::components::CameraComp>(e) {
                                    cam.fov_y_deg = fov;
                                }
                                if let Ok(mut vc) = pw.ecs.get::<&mut engine_cinematics::VirtualCameraComp>(e) {
                                    vc.lens.fov_y_deg = fov;
                                }
                            }
                        }
                    } else {
                        let fallback = self
                            .play_fallback_camera
                            .get_or_insert_with(|| self.state.camera.clone());
                        fallback.fov_y_deg = fov;
                    }
                }
                ScriptCameraAction::SetActive { entity } => {
                    if let Some(pw) = self.play_world.as_mut() {
                        let ids = pw.entity_ids().to_vec();
                        for id in ids {
                            if let Some(e) = pw.hecs_entity(id) {
                                if let Ok(mut cam) = pw.ecs.get::<&mut engine_ecs::components::CameraComp>(e) {
                                    cam.is_primary = id == *entity;
                                }
                            }
                        }
                    }
                    self.preview_game_camera = true;
                }
                ScriptCameraAction::Shake {
                    amplitude,
                    duration,
                    frequency,
                } => {
                    if *duration > 1e-4 && *amplitude > 1e-4 {
                        self.camera_shake = Some((*amplitude, *duration, *duration, *frequency));
                    }
                }
                ScriptCameraAction::SetVirtualPriority { .. }
                | ScriptCameraAction::BlendTo { .. }
                | ScriptCameraAction::AddTrauma { .. }
                | ScriptCameraAction::SetDolly { .. }
                | ScriptCameraAction::SetVirtualPose { .. }
                | ScriptCameraAction::SetMoveBasisYaw { .. } => {}
            }
        }
    }

    /// Seamless runtime Play-mode scene transition (`ctx.scene.load(uri)`) that stays in Play mode
    /// while preserving `ctx.game_state` & Project Autoload Singletons!
    /// Strictly sandboxed through `self.project.vfs` (`res://` containment).
    pub fn transition_play_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uri: &str,
    ) -> Result<(), String> {
        let doc = SceneDoc::load_from_vfs(self.project.vfs.as_ref(), uri)?;
        if let Some(mut old_pw) = self.play_world.take() {
            let _ = self
                .scripts
                .notify_scene_changing(&mut old_pw, uri, self.clock.sim_time);
            let _ = self.scripts.notify_play_stop(&mut old_pw, self.clock.sim_time);
        }
        self.scripts.reset_for_scene_transition();
        self.contacts.reset_runtime();
        self.play_paint_gpu.clear();
        self.pending_base_motion_delta_clear = true;
        self.scripts.clear_spring_arm_probe_provider();
        self.camera_brain.reset();
        self.external_vcam_poses.clear();
        self.external_vcam_pose_meta.clear();
        self.move_basis_yaw_override = None;
        self.pending_late_frame_dt = None;
        self.late_frame_mouse_delta = [0.0, 0.0];
        self.late_frame_mouse_wheel = 0.0;
        // M03: Do NOT reset `frame_probe_calls` on mid-frame scene transition (only new display frames mint quota).
        self.camera_clock_time = self.clock.sim_time_f64;
        self.camera_shake = None;
        self.play_spatial_cache = None;
        self.play_spatial_cache_dirty = true;
        self.play_surface_snapshot = None;
        self.pending_dropped_backlog = false;
        self.input.clear_all();
        self.enhanced_input.raw.clear_all();
        self.input.cursor_lock_requested = false;
        self.input.cursor_relock_on_next_click = false;
        self.input.cursor_locked = false;
        self.env_status_tags.clear();
        self.char_move_holds.clear();
        self.pending_clicked_ui_nodes.clear();

        let new_edit_world = doc
            .to_world_expanded(self.project.vfs.as_ref())
            .unwrap_or_else(|e| {
                log::warn!("Prefab expansion failed on scene transition '{uri}': {e}");
                doc.to_world()
            });
        if let Some(rs) = doc.render_settings {
            self.state.settings = rs;
        }
        // H03: Always reset Play fallback camera to the new scene's camera (or None when omitted),
        // keeping Editor `state.camera` untouched and never inheriting Scene A's fallback camera!
        self.play_fallback_camera = doc.editor_camera;
        self.camera_brain.reset();
        self.renderer.reset_all_viewport_histories();
        self.bump_scene_epoch();
        let mut new_pw = clone_play_world_initialized(&new_edit_world);
        self.current_scene_uri = uri.to_string();
        sync_audio_bank_for_play(&mut new_pw, &mut self.audio);
        self.play_baked_materials.clear();
        self.dynamic_splat_ranges.clear();
        self.dynamic_splat_active_counts.clear();
        self.rebuild_play_gpu_world(device, queue, &mut new_pw);
        self.play_world_structure_dirty = true;
        self.pending_anim_init_pose = true;

        let _scene_probe_guard = self.publish_probe_snapshot_for_world(&new_pw);
        let loaded_out = self
            .scripts
            .notify_scene_loaded(&mut new_pw, uri, self.clock.sim_time);
        drop(_scene_probe_guard);
        self.scripts.clear_spring_arm_probe_provider();
        self.play_world = Some(new_pw);
        self.apply_play_world_script_output(device, queue, &loaded_out);
        self.status_message = format!("Transitioned Play scene -> {uri}");
        Ok(())
    }

    /// Hit-test live mouse clicks against active `UiCanvasComp` widgets BEFORE `clear_edge_triggers()`
    /// so `ctx.ui.was_clicked(...)` and `on_click_event` `ctx.bus` handlers execute deterministically
    /// with all side-effects merged into `out`!
    fn poll_ui_mouse_clicks_in_world(
        &mut self,
        pw: &mut GameWorld,
        eff_cam: &OrbitCamera,
        sim_time: f32,
        out: &mut ScriptStepOutput,
    ) {
        if !self.input.mouse_just_pressed[0] {
            return;
        }
        let (vw, vh) = self.last_viewport_size;
        let batch = crate::ui_bridge::build_world_ui_overlay_batch(
            pw,
            eff_cam,
            vw.max(64),
            vh.max(64),
            self.input.mouse_pos,
            self.input.mouse_pressed[0],
            true,
        );
        if !batch.clicked_events.is_empty() {
            self.enhanced_input.ui_consumed_pointer = true;
        }
        for ev in &batch.clicked_events {
            if !self.pending_clicked_ui_nodes.contains(&ev.node_id) {
                self.pending_clicked_ui_nodes.push(ev.node_id.clone());
            }
            if let Some(ref topic) = ev.event_name {
                let payload = serde_json::json!({
                    "canvas_entity": ev.canvas_entity,
                    "node_id": ev.node_id,
                });
                self.scripts.dispatch_bus_event(
                    pw,
                    topic,
                    &payload,
                    0.0,
                    sim_time,
                    &self.input.pressed,
                    &self.input.just_pressed,
                    out,
                    0,
                );
            }
        }
    }

    /// Build 2D pixel-art retained UI overlay quads for the active world and upload to `SplatRenderer`.
    /// Pure visual layout & hover/press highlight (click events are consumed before `clear_edge_triggers`).
    pub fn sync_ui_overlay_to_renderer(&mut self, eff_cam: &OrbitCamera, out_w: u32, out_h: u32) {
        let batch = crate::ui_bridge::build_world_ui_overlay_batch(
            self.active_world(),
            eff_cam,
            out_w,
            out_h,
            self.input.mouse_pos,
            self.input.mouse_pressed[0],
            false,
        );
        self.renderer
            .set_ui_overlay_batch(batch.vertices, batch.indices);
    }

    /// Build 2D pixel-art retained UI overlay quads for a specific viewport (creating its
    /// `ViewportRenderState` if needed) so Studio's `RunTime` viewport renders HUD without polluting `Scene`.
    pub fn sync_ui_overlay_to_renderer_for(
        &mut self,
        device: &wgpu::Device,
        viewport_id: engine_render::ViewportId,
        eff_cam: &OrbitCamera,
        out_w: u32,
        out_h: u32,
    ) {
        let batch = crate::ui_bridge::build_world_ui_overlay_batch(
            self.active_world(),
            eff_cam,
            out_w,
            out_h,
            self.input.mouse_pos,
            self.input.mouse_pressed[0],
            false,
        );
        self.renderer.set_ui_overlay_batch_for_device(
            device,
            viewport_id,
            out_w,
            out_h,
            batch.vertices,
            batch.indices,
        );
    }

    pub(crate) fn handle_audio_post_event(
        &mut self,
        event: &str,
        entity: Option<EntityId>,
        pos: Option<[f32; 3]>,
    ) -> Result<String, String> {
        let w = self.play_world.as_ref().unwrap_or(&self.state.world);
        let resolved_pos = pos.or_else(|| {
            entity.and_then(|eid| {
                w.hecs_entity(eid).and_then(|e| {
                    w.ecs
                        .get::<&GlobalTransform>(e)
                        .ok()
                        .map(|g| g.0.w_axis.truncate().to_array())
                        .or_else(|| w.ecs.get::<&Transform>(e).ok().map(|t| t.pos))
                })
            })
        });
        let spatial = resolved_pos.map(|p| VoiceSpatialParams {
            is_3d: true,
            transform: AudioTransform3D {
                pos: p,
                ..Default::default()
            },
            ..Default::default()
        });
        let pid = self
            .audio
            .post_event(event, entity.map(|e| e.0), spatial)?;
        Ok(format!("Posted audio event '{event}' (playing_id={})", pid.0))
    }

    /// Deterministically bounce `frames` of audio to a 16-bit stereo `.wav` (and optional waveform/spectrum PNG)
    /// using an isolated cloned world snapshot & `CaptureOffline` Native engine so live Play state is never disturbed.
    pub fn bounce_audio_wav(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        out_wav: &Path,
        viz_png: Option<&Path>,
        frames: u32,
        event: Option<&str>,
    ) -> Result<serde_json::Value, String> {
        if frames == 0 || frames > 3600 {
            return Err(format!(
                "Invalid bounce frame count {frames} (expected 1..=3600)"
            ));
        }
        if out_wav.as_os_str().is_empty() || out_wav.to_string_lossy().trim().is_empty() {
            return Err("out_wav path cannot be empty".to_string());
        }
        if let Some(vp) = viz_png {
            if vp.as_os_str().is_empty() || vp.to_string_lossy().trim().is_empty() {
                return Err("viz_png path cannot be empty".to_string());
            }
        }
        if let Some(ev) = event {
            if ev.trim().is_empty() {
                return Err("event name cannot be empty".to_string());
            }
        }

        // Clone the active world (Play if playing, else Edit) so live Play state & voices are NEVER disturbed,
        // and force Native CaptureOffline (unless Null) so PCM capture always works even when a Wwise DLL is loaded!
        let mut snap_world = self.active_world().clone_snapshot();
        let bounce_backend = if self.audio.backend_preference == AudioBackendKind::Null {
            AudioBackendKind::Null
        } else {
            AudioBackendKind::Native
        };
        let mut cap = AudioEngine::new(bounce_backend, AudioDriverMode::CaptureOffline);
        sync_audio_bank_for_play(&mut snap_world, &mut cap);
        // Re-apply live bus layout, event_map, and Wwise GameSyncs AFTER bank sync so live tweaks are honored!
        cap.select_backend(bounce_backend, "", false, 24024);
        if let Ok(guard) = self.audio.core.lock() {
            cap.set_bus_layout(guard.layout.clone());
        }
        cap.event_map = self.audio.event_map.clone();
        cap.global_states = self.audio.global_states.clone();
        cap.global_rtpcs = self.audio.global_rtpcs.clone();
        cap.object_switches = self.audio.object_switches.clone();
        cap.object_rtpcs = self.audio.object_rtpcs.clone();

        let eff_cam = self.effective_camera();
        let dt = 1.0 / 60.0;
        if let Some(ev) = event {
            let _ = cap.post_event(ev, None, None)?;
        }
        for _ in 0..frames {
            step_play_audio_tick(&mut snap_world, &mut cap, &eff_cam, dt);
        }

        let pcm = cap.take_captured_frames();
        let rate = cap.mix_rate();
        write_wav_file(out_wav, &pcm, rate)?;
        let metrics = measure_energy(&pcm);

        if let Some(png_path) = viz_png {
            let (w, h) = (1024u32, 512u32);
            let rgba = render_waveform_spectrum_rgba8(&pcm, rate, w, h, &[]);
            if let Some(parent) = png_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            let img = image::RgbaImage::from_raw(w, h, rgba)
                .ok_or_else(|| "Failed to construct waveform PNG buffer".to_string())?;
            img.save(png_path)
                .map_err(|e| format!("Failed to save '{}': {e}", png_path.display()))?;
        }

        let duration_sec = (pcm.len() as f64) / (rate.max(1) as f64);
        let out_str = out_wav.display().to_string();
        Ok(serde_json::json!({
            "out": out_str,
            "wav": out_wav.display().to_string(),
            "viz_png": viz_png.map(|p| p.display().to_string()),
            "frames": frames,
            "sample_rate": rate,
            "sample_frames": pcm.len(),
            "samples": pcm.len(),
            "duration_sec": duration_sec,
            "duration_seconds": duration_sec,
            "rms_db": engine_audio::linear_to_db(metrics.rms_total),
            "peak_db": engine_audio::linear_to_db(metrics.peak),
            "rms_left": metrics.rms_left,
            "rms_right": metrics.rms_right,
            "rms_total": metrics.rms_total,
            "peak": metrics.peak,
            "high_freq_rms": metrics.high_freq_rms,
        }))
    }

    fn apply_play_world_visual_script_output(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &ScriptStepOutput,
    ) {
        let Some(ref pw) = self.play_world else {
            return;
        };
        self.play_world_visuals_dirty = true;
        self.play_world_structure_dirty |= out.structure_changed;

        if self.mpm.particle_count() > 0 {
            // 1. O(dirty_subtree) GPU instance updates for base entities (static, skinned & MPM):
            //    supports hit-flash / shield tint overrides, Active visibility toggles,
            //    and delta-transform / local-space moves on static & animated entities with ZERO MPM reset!
            let dirty_targets: Vec<(EntityId, u32)> =
                if !out.structure_changed && !out.dirty_instances.is_empty() {
                    expand_dirty_with_descendants(pw, out.dirty_instances.iter().copied())
                        .into_iter()
                        .filter_map(|eid| self.entity_to_instance.get(&eid).map(|&idx| (eid, idx)))
                        .collect()
                } else {
                    self.entity_to_instance
                        .iter()
                        .map(|(&eid, &idx)| (eid, idx))
                        .collect()
                };
            for (eid, inst_idx) in dirty_targets {
                let active = pw.is_effective_active(eid);
                let is_mpm_ent = self
                    .mpm_meta
                    .as_ref()
                    .map(|m| m.is_mpm_entity(eid))
                    .unwrap_or(false);
                let mut new_inst = if !is_mpm_ent {
                    let cur_model = pw
                        .hecs_entity(eid)
                        .and_then(|e| pw.ecs.get::<&GlobalTransform>(e).ok().map(|g| g.0))
                        .unwrap_or(Mat4::IDENTITY);
                    let is_skinned = self
                        .mpm_meta
                        .as_ref()
                        .map(|m| m.is_skinned_entity(eid))
                        .unwrap_or(false);
                    if is_skinned {
                        GpuInstance::from_transform(eid.0, cur_model, active)
                    } else {
                        let rest_model = self
                            .mpm_meta
                            .as_ref()
                            .and_then(|m| m.static_rest_model(eid))
                            .unwrap_or(cur_model);
                        if !cur_model.abs_diff_eq(rest_model, 1e-4)
                            && rest_model.determinant().abs() > 1e-8
                        {
                            let delta = cur_model * rest_model.inverse();
                            GpuInstance::from_transform(eid.0, delta, active)
                        } else {
                            let mut inst = GpuInstance::identity_live(eid.0);
                            if !active {
                                inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                            }
                            inst
                        }
                    }
                } else {
                    let mut inst = GpuInstance::identity_live(eid.0);
                    if !active {
                        inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                    }
                    inst
                };

                if let Some(cur) = self.pool.instances_cpu.get(inst_idx as usize) {
                    new_inst.entity_id_flags[3] = cur.entity_id_flags[3];
                    new_inst.entity_id_flags[2] |=
                        cur.entity_id_flags[2] & PLAY_SYNC_PRESERVED_INSTANCE_FLAGS;
                }

                if let Some(m) = play_material_override(
                    &self.state.world,
                    &self.play_baked_materials,
                    pw,
                    eid,
                ) {
                    new_inst = new_inst.with_tint_override(m.color, m.opacity_mult, m.tint_override);
                }

                let changed = self
                    .pool
                    .instances_cpu
                    .get(inst_idx as usize)
                    .map(|cur| *cur != new_inst)
                    .unwrap_or(true);
                if changed {
                    self.pool.update_single_instance(queue, inst_idx, new_inst);
                }
            }

            // 2. Dynamic Play-mode overlay tail for runtime-spawned Pixel-GS VFX bursts / entities
            //    (appended at `[base_splat_count..]` in `live_splats_buf` with ZERO MPM reset!).
            let needs_overlay_sync = out.structure_changed
                || out
                    .dirty_instances
                    .iter()
                    .any(|id| !self.entity_to_instance.contains_key(id));
            if needs_overlay_sync {
                sync_play_mpm_live_overlay_fields(
                    device,
                    queue,
                    pw,
                    &self.entity_to_instance,
                    &mut self.state.assets,
                    self.state.bake_resolution,
                    &mut self.pool,
                    &mut self.pool_splats_cpu,
                );
            }
            return;
        }

        // Non-MPM instanced scenes: update GPU instances directly from `play_world`!
        let any_csg_child = out
            .dirty_instances
            .iter()
            .any(|&eid| pw.has_csg_group_parent(eid));
        if out.structure_changed || any_csg_child || self.entity_to_instance.is_empty() {
            let saved_dynamic_splats = self.snapshot_play_dynamic_splats(pw);
            let mut assembled = assemble_scene_instances(
                pw,
                &mut self.state.assets,
                Some(self.state.bake_resolution),
            );
            let restored_active_counts = Self::restore_play_dynamic_splats(
                &saved_dynamic_splats,
                &mut assembled.local_splats,
                &assembled.dynamic_splat_bindings,
            );
            sync_play_baked_materials_baseline_fields(
                &mut self.play_baked_materials,
                &assembled.entity_to_instance,
                pw,
                false,
            );
            let live_skin_palettes: Vec<(EntityId, Vec<Mat4>, bool)> = pw
                .ecs
                .query::<(&EntityId, &SkeletonComp)>()
                .iter()
                .filter_map(|(_, (eid, sk))| {
                    (sk.skinned && !sk.skin_matrices.is_empty()).then(|| {
                        (
                            *eid,
                            sk.skin_matrices.clone(),
                            sk.skin_mode == engine_anim::SkinMode::Dqs,
                        )
                    })
                })
                .collect();
            self.pool.upload_rest_instanced(
                device,
                queue,
                &assembled.local_splats,
                &assembled.splat_instance_ids,
                &assembled.instances,
            );
            self.apply_assembled_lod_specs(queue, &assembled.instance_lod_specs);
            self.pool
                .upload_materials(device, queue, &assembled.materials);
            self.pool.upload_sh_sideband(
                device,
                queue,
                &assembled.sh_coeffs_u32,
                &assembled.sh_instance_meta,
                assembled.sh_splat_count,
            );
            self.pool.upload_pbr_sideband(
                device,
                queue,
                &assembled.pbr_sideband_u32,
                &assembled.pbr_instance_meta,
                assembled.pbr_splat_count,
            );
            self.pool.upload_gstex_sideband(
                device,
                queue,
                &assembled.gstex_uvs,
                &assembled.gstex_instance_meta,
                assembled.gstex_atlas_dim,
                &assembled.gstex_layers,
                assembled.gstex_splat_count,
            );
            self.upload_skin_bindings(device, queue, &assembled.skinned_bindings);
            for (eid, mats, prefer_dqs) in live_skin_palettes {
                self.skinner
                    .update_entity_bones_with_mode(eid.0, &mats, prefer_dqs);
            }
            self.upload_terrain_trail_bindings(device, &assembled.terrain_trail_bindings);
            self.upload_chemistry_surface_bindings(device, &assembled.chemistry_surface_bindings);
            self.upload_wind_foliage_bindings_filtered(
                device,
                &assembled.wind_foliage_bindings,
                &assembled.local_splats,
            );
            self.pool_splats_cpu = assembled.local_splats;
            self.instance_local_bounds = assembled.instance_local_bounds;
            self.cached_world_bounds = None;
            self.entity_to_instance = assembled.entity_to_instance;
            self.sync_semantic_motion_bindings(device);
            self.entity_to_material = assembled.entity_to_material;
            self.dynamic_splat_ranges = assembled
                .dynamic_splat_bindings
                .into_iter()
                .map(|b| (b.entity_id, (b.splat_offset, b.capacity)))
                .collect();
            self.dynamic_splat_active_counts = restored_active_counts;
            self.pending_rest_to_live_copy = true;
            self.skinner.mark_dirty();
            self.terrain_trails.mark_dirty();
            self.chemistry_surface.mark_dirty();
        } else {
            // O(dirty_subtree) GPU instance & material hot-sync (expands dirty entities + descendants
            // instead of scanning all 2,000+ entries in `entity_to_instance`!).
            let dirty_targets: Vec<(EntityId, u32)> = if !out.dirty_instances.is_empty() {
                expand_dirty_with_descendants(pw, out.dirty_instances.iter().copied())
                    .into_iter()
                    .filter_map(|eid| self.entity_to_instance.get(&eid).map(|&idx| (eid, idx)))
                    .collect()
            } else {
                self.entity_to_instance
                    .iter()
                    .map(|(&eid, &idx)| (eid, idx))
                    .collect()
            };
            for (eid, inst_idx) in dirty_targets {
                let (mat_id, per_splat_mat) = self
                    .pool
                    .instances_cpu
                    .get(inst_idx as usize)
                    .map(|cur| {
                        (
                            cur.entity_id_flags[3],
                            (cur.entity_id_flags[2]
                                & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT)
                                != 0,
                        )
                    })
                    .unwrap_or((
                        self.entity_to_material.get(&eid).copied().unwrap_or(0),
                        false,
                    ));
                if let Some(mut new_inst) =
                    build_entity_gpu_instance_with_mat(pw, eid, mat_id, per_splat_mat)
                {
                    if let Some(cur) = self.pool.instances_cpu.get(inst_idx as usize) {
                        new_inst.entity_id_flags[2] |=
                            cur.entity_id_flags[2] & ASSET_PRESERVED_INSTANCE_FLAGS;
                    }
                    let is_external = pw
                        .hecs_entity(eid)
                        .map(|e| pw.ecs.get::<&SplatAssetRefComp>(e).is_ok())
                        .unwrap_or(false);
                    if !is_external {
                        if let Some(m) = play_material_override(
                            &self.state.world,
                            &self.play_baked_materials,
                            pw,
                            eid,
                        ) {
                            new_inst =
                                new_inst.with_tint_override(m.color, m.opacity_mult, m.tint_override);
                        }
                    }
                    let changed = self
                        .pool
                        .instances_cpu
                        .get(inst_idx as usize)
                        .map(|cur| *cur != new_inst)
                        .unwrap_or(true);
                    if changed {
                        self.pool.update_single_instance(queue, inst_idx, new_inst);
                    }
                }
                // O(1) GPU material table hot-sync (e.g. Sequencer / Luau live emissive pulses)
                if let Some(inst_cur) = self.pool.instances_cpu.get(inst_idx as usize) {
                    let mat_slot = inst_cur.material_id();
                    let is_per_splat = (inst_cur.entity_id_flags[2]
                        & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT)
                        != 0;
                    if mat_slot > 0 && !is_per_splat {
                        if let Some(new_mat) = build_entity_material_gpu(pw, eid) {
                            if self
                                .pool
                                .materials_cpu
                                .get(mat_slot as usize)
                                .map(|cur| *cur != new_mat)
                                .unwrap_or(false)
                            {
                                self.pool.update_material_slot(queue, mat_slot, new_mat);
                            }
                        }
                    }
                }
            }
        }
    }

    fn ensure_play_world_for_gas(&mut self) {
        if !self.mode.is_playing() {
            self.enter_play();
            self.mode = EngineMode::Play { paused: true };
        }
    }

    pub(crate) fn handle_gas_activate_ability(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        ability_id: &str,
        target: Option<EntityId>,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let sim_time = self.clock.sim_time;
        let res = if let Some(mut pw) = self.play_world.take() {
            let r = self
                .scripts
                .try_activate_ability(&mut pw, entity, ability_id, target, sim_time);
            self.play_world = Some(pw);
            r
        } else {
            Err("No active Play world".to_string())
        };
        match res {
            Ok((handle, out)) => {
                self.apply_play_world_script_output(device, queue, &out);
                let msg = format!(
                    "Activated '{ability_id}' on #{} (handle #{handle})",
                    entity.0
                );
                self.status_message = msg.clone();
                Ok(msg)
            }
            Err(err) => {
                self.scripts
                    .push_log(ScriptLogLevel::Warn, ability_id, err.clone());
                self.status_message = format!("GAS Activate failed: {err}");
                Err(err)
            }
        }
    }

    pub(crate) fn handle_gas_cancel_abilities(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        tags: &[GameplayTag],
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let sim_time = self.clock.sim_time;
        let (cnt, out) = if let Some(mut pw) = self.play_world.take() {
            let valid = pw
                .hecs_entity(entity)
                .map(|e| pw.ecs.get::<&AbilitySystemComp>(e).is_ok())
                .unwrap_or(false);
            if !valid {
                self.play_world = Some(pw);
                let err = format!("Entity #{} not found or has no AbilitySystemComp", entity.0);
                self.status_message = err.clone();
                return Err(err);
            }
            let r = self
                .scripts
                .cancel_abilities_with_tags(&mut pw, entity, tags, sim_time);
            self.play_world = Some(pw);
            r
        } else {
            return Err("No active Play world".to_string());
        };
        self.apply_play_world_script_output(device, queue, &out);
        let msg = format!("Cancelled {cnt} active ability(ies) on #{}", entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn handle_gas_apply_effect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: EntityId,
        target: EntityId,
        effect: GameplayEffectDef,
        set_by_caller: BTreeMap<String, f32>,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let eff_id = effect.id.clone();
        let sim_time = self.clock.sim_time;
        let mut cancel_out = ScriptStepOutput::default();
        let res = if let Some(mut pw) = self.play_world.take() {
            let r = self.scripts.apply_effect_with_custom_calc(
                &mut pw,
                source,
                target,
                effect,
                set_by_caller,
            );
            let canc_handles = pw
                .hecs_entity(target)
                .and_then(|e| {
                    pw.ecs
                        .get::<&mut AbilitySystemComp>(e)
                        .ok()
                        .map(|mut asc| asc.cancel_newly_blocked_abilities())
                })
                .unwrap_or_default();
            if !canc_handles.is_empty() {
                cancel_out = self
                    .scripts
                    .cancel_handles(&mut pw, target, &canc_handles, sim_time);
            }
            self.play_world = Some(pw);
            r
        } else {
            Err("No active Play world".to_string())
        };
        self.apply_play_world_script_output(device, queue, &cancel_out);
        match res {
            Ok(r) if r.applied => {
                let msg = format!("Applied GE '{eff_id}' -> #{} (stacks={})", target.0, r.stacks);
                self.status_message = msg.clone();
                Ok(msg)
            }
            Ok(r) => {
                let reason = r.reason.unwrap_or_else(|| "tag mismatch".into());
                let msg = format!("GE '{eff_id}' blocked: {reason}");
                self.status_message = msg.clone();
                Err(msg)
            }
            Err(err) => {
                self.status_message = format!("GE '{eff_id}' error: {err}");
                Err(err)
            }
        }
    }

    pub(crate) fn handle_gas_add_tag(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        tag: &GameplayTag,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let sim_time = self.clock.sim_time;
        let mut cancelled_count = 0usize;
        let mut cancel_out = ScriptStepOutput::default();
        if let Some(mut pw) = self.play_world.take() {
            let e = match pw.hecs_entity(entity) {
                Some(ent) => ent,
                None => {
                    self.play_world = Some(pw);
                    let err = format!("Entity #{} not found", entity.0);
                    self.status_message = err.clone();
                    return Err(err);
                }
            };
            let canc_opt = pw.ecs.get::<&mut AbilitySystemComp>(e).ok().map(|mut asc| {
                asc.add_loose_tag(tag);
                asc.cancel_newly_blocked_abilities()
            });
            let Some(canc) = canc_opt else {
                self.play_world = Some(pw);
                let err = format!("Entity #{} has no AbilitySystemComp", entity.0);
                self.status_message = err.clone();
                return Err(err);
            };
            cancelled_count = canc.len();
            if !canc.is_empty() {
                cancel_out = self.scripts.cancel_handles(&mut pw, entity, &canc, sim_time);
            }
            self.play_world = Some(pw);
        }
        self.apply_play_world_script_output(device, queue, &cancel_out);
        let msg = if cancelled_count > 0 {
            format!(
                "Added tag '{}' on #{} (interrupted {cancelled_count} ability)",
                tag.0, entity.0
            )
        } else {
            format!("Added tag '{}' on #{}", tag.0, entity.0)
        };
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn handle_gas_remove_tag(
        &mut self,
        entity: EntityId,
        tag: &GameplayTag,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let Some(ref pw) = self.play_world else {
            return Err("No active Play world".to_string());
        };
        let e = pw
            .hecs_entity(entity)
            .ok_or_else(|| format!("Entity #{} not found", entity.0))?;
        let mut asc = pw
            .ecs
            .get::<&mut AbilitySystemComp>(e)
            .map_err(|_| format!("Entity #{} has no AbilitySystemComp", entity.0))?;
        asc.remove_loose_tag(tag);
        let msg = format!("Removed tag '{}' on #{}", tag.0, entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn handle_gas_send_event(&mut self, event: GameplayEvent) -> String {
        self.ensure_play_world_for_gas();
        let msg = format!("Queued GameplayEvent '{}' -> #{}", event.tag.0, event.target);
        self.status_message = msg.clone();
        self.scripts.send_gameplay_event(event);
        msg
    }

    pub(crate) fn handle_script_reload(&mut self, module: Option<&str>) -> Result<String, String> {
        let res = match module {
            Some(m) => self
                .scripts
                .reload_module(m)
                .map(|()| format!("Reloaded '{m}'")),
            None => self
                .scripts
                .reload_all()
                .map(|n| format!("Reloaded Luau script cache ({n} module(s))")),
        };
        match res {
            Ok(msg) => {
                self.status_message = msg.clone();
                Ok(msg)
            }
            Err(err) => {
                self.scripts
                    .push_log(ScriptLogLevel::Error, "ScriptReload", err.clone());
                self.status_message = format!("Script reload error: {err}");
                Err(err)
            }
        }
    }

    pub(crate) fn handle_anim_play(
        &mut self,
        entity: EntityId,
        clip_or_state: &str,
        crossfade: f32,
    ) -> Result<String, String> {
        // Validate entity, component, and target clip/state BEFORE entering Play mode
        {
            let w = self.active_world();
            let e = w
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let ap = w
                .ecs
                .get::<&AnimPlayerComp>(e)
                .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
            let valid = ap
                .state_machine
                .as_ref()
                .and_then(|sm| sm.find_state(clip_or_state))
                .is_some()
                || ap.find_clip(clip_or_state).is_some();
            if !valid {
                return Err(format!(
                    "Animation state or clip '{clip_or_state}' not found on entity {}",
                    entity.0
                ));
            }
        }
        self.ensure_play_world_for_gas();
        let pw = self
            .play_world
            .take()
            .ok_or_else(|| "No active Play world".to_string())?;
        let res: Result<(), String> = (|| {
            let e = pw
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let mut ap = pw
                .ecs
                .get::<&mut AnimPlayerComp>(e)
                .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
            ap.play(clip_or_state, crossfade)
        })();
        self.play_world = Some(pw);
        res?;
        self.pending_anim_init_pose = true;
        let msg = format!("Playing animation '{clip_or_state}' on #{}", entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn handle_anim_play_layer(
        &mut self,
        entity: EntityId,
        layer_name: &str,
        clip_name: &str,
        mask: Option<engine_anim::BoneMask>,
        mode: Option<engine_anim::LayerBlendMode>,
        blend_in: f32,
        blend_out: f32,
        looping: bool,
    ) -> Result<String, String> {
        {
            let w = self.active_world();
            let e = w
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let ap = w
                .ecs
                .get::<&AnimPlayerComp>(e)
                .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
            if ap.find_clip(clip_name).is_none() {
                return Err(format!(
                    "Animation clip '{clip_name}' not found on entity {}",
                    entity.0
                ));
            }
        }
        self.ensure_play_world_for_gas();
        let pw = self
            .play_world
            .take()
            .ok_or_else(|| "No active Play world".to_string())?;
        let res: Result<(), String> = (|| {
            let e = pw
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let mut ap = pw
                .ecs
                .get::<&mut AnimPlayerComp>(e)
                .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
            ap.play_layer(layer_name, clip_name, mask, mode, blend_in, blend_out, looping)
        })();
        self.play_world = Some(pw);
        res?;
        self.pending_anim_init_pose = true;
        let msg = format!(
            "Playing animation layer '{layer_name}'='{clip_name}' on #{}",
            entity.0
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn handle_anim_set_param(
        &mut self,
        entity: EntityId,
        param: &str,
        value: engine_anim::AnimParamValue,
    ) -> Result<String, String> {
        {
            let w = self.active_world();
            let e = w
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            if w.ecs.get::<&AnimPlayerComp>(e).is_err() {
                return Err(format!("Entity {} has no AnimPlayerComp", entity.0));
            }
        }
        self.ensure_play_world_for_gas();
        let pw = self
            .play_world
            .take()
            .ok_or_else(|| "No active Play world".to_string())?;
        let res: Result<(), String> = (|| {
            let e = pw
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let mut ap = pw
                .ecs
                .get::<&mut AnimPlayerComp>(e)
                .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
            match value {
                engine_anim::AnimParamValue::Float(v) => ap.set_float(param, v),
                engine_anim::AnimParamValue::Bool(v) => ap.set_bool(param, v),
                engine_anim::AnimParamValue::Int(v) => ap.set_int(param, v),
                engine_anim::AnimParamValue::Trigger(true) => ap.set_trigger(param),
                engine_anim::AnimParamValue::Trigger(false) => {
                    ap.ensure_runtime_init();
                    ap.params
                        .insert(param.to_string(), engine_anim::AnimParamValue::Trigger(false));
                }
            }
            Ok(())
        })();
        self.play_world = Some(pw);
        res?;
        let msg = format!("Set animation param '{param}' on #{}", entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Stage 3a (`AnimationCpuStage`): evaluate skeletal clips, state machines, Procedural pose overrides,
    /// Squash/IK/Aim/Springs, bound/socketed child transforms, MPM kinematic colliders, AnimNotifies,
    /// and CPU bone palette updates BEFORE Stage 3b VFX/Overlay upload.
    pub(crate) fn step_animation_cpu_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        self.promote_pending_step_ticks();
        if !self.mode.is_playing() {
            return false;
        }
        let ticks = self.pending_anim_ticks;
        self.pending_anim_ticks = 0;
        let tick_dt = self.pending_sim_dt;
        let sim_time = self.clock.sim_time;
        self.step_animation_ticks_cpu(device, queue, ticks, tick_dt, sim_time)
    }

    /// Convert newly appended Play-mode `PersistentPaint` dabs into `PlayPaintPatchGpu` entries
    /// (against local rest splats in `pool_splats_cpu`) and encode the end-of-encoder bitwise pass.
    fn encode_play_paint_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        force_replay: bool,
    ) -> bool {
        if !self.mode.is_playing() {
            return false;
        }
        if self.contacts.play_paint_dirty && !self.contacts.play_paint_ops.is_empty() {
            let mut patches = Vec::new();
            for op in &self.contacts.play_paint_ops {
                let Some(&inst_idx) = self.entity_to_instance.get(&op.entity) else {
                    continue;
                };
                let Some((start, count)) = self.pool.base_instance_range(inst_idx) else {
                    continue;
                };
                let start_u = start as usize;
                let end_u = start_u
                    .saturating_add(count as usize)
                    .min(self.pool_splats_cpu.len());
                let center = Vec3::from(op.local_pos);
                let r2 = (op.radius.max(0.02)) * (op.radius.max(0.02));
                for idx in start_u..end_u {
                    let sp = &self.pool_splats_cpu[idx];
                    if sp.position().distance_squared(center) <= r2 {
                        patches.push(engine_gpu::play_paint::PlayPaintPatchGpu::new(
                            idx as u32,
                            op.color,
                            None,
                        ));
                    }
                }
            }
            self.play_paint_gpu.set_patches(patches);
            self.contacts.play_paint_dirty = false;
        }
        if !self.play_paint_gpu.has_patches() {
            return false;
        }
        self.pool.set_use_live(true);
        self.pool.ensure_live_allocated(device, queue);
        self.play_paint_gpu
            .encode_pass(device, queue, encoder, &self.pool, force_replay)
    }

    /// Stage 3c (`GpuDeformationStage`): record base motion-delta clear, `rest_to_live_copy`,
    /// `GpuSplatSkinner`, `TerrainTrails`, `ChemistrySurface`, `GpuWindFoliage`, `GpuSemanticMotion`,
    /// and end-of-encoder `GpuPlayPaintOverlay` AFTER Stage 3b has finalized all `GpuSplatPool` growth.
    pub(crate) fn encode_gpu_deformation_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        if !self.mode.is_playing() {
            let mut ran = false;
            if self.pending_base_motion_delta_clear && self.pool.is_live_allocated() {
                self.pool.encode_clear_base_motion_deltas(encoder);
                self.pending_base_motion_delta_clear = false;
                ran = true;
            }
            if self.edit_anim_preview_active && self.skinner.has_skinned_splats() {
                self.pool.ensure_live_allocated(device, queue);
                if self.pending_rest_to_live_copy {
                    self.encode_rest_to_live_copy(encoder);
                    self.pending_rest_to_live_copy = false;
                    self.skinner.mark_dirty();
                }
                ran |= self
                    .skinner
                    .encode_skin_pass(device, queue, encoder, &self.pool);
            }
            if self.gpu_semantic_motion.needs_dispatch() {
                self.pool.ensure_live_allocated(device, queue);
                if self.pending_rest_to_live_copy {
                    self.encode_rest_to_live_copy(encoder);
                    self.pending_rest_to_live_copy = false;
                }
                let t = self.elapsed_anim;
                ran |= self.encode_semantic_motion_pass(device, queue, encoder, 1.0 / 60.0, t);
            }
            return ran;
        }

        let tick_dt = self.pending_sim_dt;
        let sim_time = self.clock.sim_time;
        let has_play_paint =
            self.contacts.play_paint_dirty || self.play_paint_gpu.has_patches();
        let need_live_pass = self.pending_base_motion_delta_clear
            || self.pending_rest_to_live_copy
            || self.skinner.has_skinned_splats()
            || self.terrain_trails.has_terrain_splats()
            || self.chemistry_surface.needs_pass()
            || self.wind_state.config.enabled
            || self.gpu_wind_foliage.needs_pass()
            || self.gpu_semantic_motion.needs_dispatch()
            || has_play_paint;
        if need_live_pass {
            let was_live_alloc = self.pool.is_live_allocated();
            self.pool.ensure_live_allocated(device, queue);
            if !was_live_alloc && self.pool.is_live_allocated() {
                self.pending_base_motion_delta_clear = true;
            }
            let mut cleared_deltas = false;
            if self.pending_base_motion_delta_clear {
                // Clears ONLY base [0..base_splat_count), preserving Stage 3b overlay particle deltas & `w` trail colors!
                self.pool.encode_clear_base_motion_deltas(encoder);
                self.pending_base_motion_delta_clear = false;
                cleared_deltas = true;
            }
            let mut rest_copied = false;
            if self.pending_rest_to_live_copy {
                self.encode_rest_to_live_copy(encoder);
                self.pending_rest_to_live_copy = false;
                self.skinner.mark_dirty();
                self.terrain_trails.mark_dirty();
                self.chemistry_surface.mark_dirty();
                rest_copied = true;
            }
            let wind_ran = self.encode_wind_gpu_step(device, queue, encoder, tick_dt);
            let skin_dirty = self.skinner.is_dirty();
            let dirty_skin_insts: Vec<u32> = if skin_dirty && self.skinner.has_skinned_splats() {
                self.skinner
                    .dirty_splat_offsets()
                    .iter()
                    .filter_map(|&off| self.pool.splat_instance_ids_cpu.get(off as usize).copied())
                    .collect()
            } else {
                Vec::new()
            };
            let skinned = if self.skinner.has_skinned_splats() {
                self.skinner
                    .encode_skin_pass(device, queue, encoder, &self.pool)
            } else {
                false
            };
            let trails_ran = if self.terrain_trails.has_terrain_splats() {
                self.terrain_trails
                    .encode_pass(device, queue, encoder, &self.pool)
            } else {
                false
            };
            let chem_ran = if self.chemistry_surface.needs_pass() {
                self.chemistry_surface
                    .encode_pass(device, queue, encoder, &self.pool, trails_ran);
                true
            } else {
                false
            };
            let foliage_ran = self.encode_wind_foliage_pass(device, queue, encoder, tick_dt);
            let sem_ran = self.encode_semantic_motion_pass(
                device,
                queue,
                encoder,
                tick_dt,
                sim_time as f32,
            );
            let force_paint_replay =
                rest_copied || skinned || trails_ran || chem_ran || foliage_ran || sem_ran;
            let paint_ran =
                self.encode_play_paint_pass(device, queue, encoder, force_paint_replay);
            if foliage_ran || sem_ran || paint_ran {
                self.pool.mark_dynamic_shadow_dirty();
            } else if skinned && skin_dirty {
                if dirty_skin_insts.is_empty() {
                    self.pool.mark_dynamic_shadow_dirty();
                } else {
                    for inst_idx in dirty_skin_insts {
                        self.pool.mark_instance_dynamic_dirty(inst_idx);
                    }
                }
            }
            return cleared_deltas
                || rest_copied
                || wind_ran
                || skinned
                || trails_ran
                || chem_ran
                || foliage_ran
                || sem_ran
                || paint_ran;
        }
        false
    }

    /// Combined test helper (`step_animation_cpu_stage` + `encode_gpu_deformation_stage`).
    #[cfg(test)]
    pub(crate) fn run_animation_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        let ran_cpu = self.step_animation_cpu_stage(device, queue);
        let ran_gpu = self.encode_gpu_deformation_stage(device, queue, encoder);
        ran_cpu || ran_gpu
    }

    /// Step interactive `TerrainTrails` contact ages on `play_world` and upload active world-space
    /// contacts to `GpuTerrainTrails`.
    fn step_play_terrain_trails_cpu(&mut self, pw: &mut GameWorld, dt: f32) -> bool {
        let mut gpu_contacts: Vec<TrailContactGpu> = Vec::new();
        for (_, (ea, global, tc)) in pw
            .ecs
            .query_mut::<(&EffectiveActive, &GlobalTransform, &mut TerrainComp)>()
        {
            if !ea.0 {
                continue;
            }
            if dt > 0.0 {
                tc.step_trails(dt);
            }
            let default_dur = tc.trails_config.decay_seconds.max(0.1);
            for c in &tc.active_trails {
                let wp = global.0.transform_point3(Vec3::new(c.pos_xz[0], 0.0, c.pos_xz[1]));
                let dur = if c.duration > 0.0 {
                    c.duration
                } else {
                    default_dur
                };
                gpu_contacts.push(TrailContactGpu {
                    pos_rad_str: [wp.x, wp.z, c.radius, c.strength],
                    age_dur_chan: [c.age, dur, c.channel.as_u32() as f32, 0.0],
                });
            }
        }
        self.terrain_trails.set_contacts(&gpu_contacts);
        !gpu_contacts.is_empty()
    }

    /// Inject a transient Play-mode interactive `TerrainTrails` contact (`Print`, `Press`, `Ripple`)
    /// at world `(world_x, world_z)`. Never mutates Edit-mode `state.world`.
    pub fn inject_play_terrain_trail(
        &mut self,
        world_x: f32,
        world_z: f32,
        channel: TrailChannel,
        radius: f32,
        strength: f32,
    ) -> Result<String, String> {
        if !world_x.is_finite()
            || !world_z.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !strength.is_finite()
            || strength <= 0.0
        {
            return Err(
                "Invalid terrain trail parameters (world_x/z must be finite, radius > 0, strength > 0)"
                    .to_string(),
            );
        }
        // Validate an active TerrainComp with trails enabled exists BEFORE entering Play mode!
        let has_enabled_terrain = find_terrain_at_world_xz(self.active_world(), world_x, world_z)
            .and_then(|tid| {
                let e = self.active_world().hecs_entity(tid)?;
                self.active_world()
                    .ecs
                    .get::<&TerrainComp>(e)
                    .ok()
                    .map(|tc| tc.trails_config.enabled)
            })
            .unwrap_or(false);
        if !has_enabled_terrain {
            return Err(
                "No active TerrainComp entity with trails enabled in scene".to_string(),
            );
        }
        self.ensure_play_world_for_gas();
        let Some(mut pw) = self.play_world.take() else {
            return Err("No active Play world".to_string());
        };
        let injected = inject_terrain_trail_into_world(
            &mut pw,
            world_x,
            world_z,
            channel,
            radius,
            strength,
        );
        if injected {
            self.step_play_terrain_trails_cpu(&mut pw, 0.0);
        }
        self.play_world = Some(pw);
        if injected {
            Ok(format!(
                "Stamped terrain trail ({channel:?}) at ({world_x:.2}, {world_z:.2})"
            ))
        } else {
            Err("Terrain trail contact rejected (disabled or invalid)".to_string())
        }
    }

    /// Re-synchronize transient Play-mode VFX overlay splats/instances in an MPM scene
    /// without polluting `pool.base_instance_count` or resetting live MPM particles.
    fn sync_play_mpm_live_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pw: &GameWorld,
    ) {
        sync_play_mpm_live_overlay_fields(
            device,
            queue,
            pw,
            &self.entity_to_instance,
            &mut self.state.assets,
            self.state.bake_resolution,
            &mut self.pool,
            &mut self.pool_splats_cpu,
        );
    }

    /// Runtime Play-mode impact crater deformation (`ctx.terrain.stamp_crater`).
    /// Mutates ONLY `play_world` (never `state.world`), incrementally re-bakes ONLY dirty chunks
    /// via `AssetServer`, updates GPU splats + MPM `terrain_height_tex` (without resetting MPM
    /// particles!), and marks `play_world_structure_dirty` so Stop rolls back cleanly!
    pub fn apply_play_terrain_crater(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_x: f32,
        world_z: f32,
        radius: f32,
        depth: f32,
    ) -> Result<String, String> {
        self.apply_play_terrain_crater_inner(device, queue, world_x, world_z, radius, depth, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_play_terrain_crater_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_x: f32,
        world_z: f32,
        radius: f32,
        depth: f32,
        already_stamped_cpu: bool,
    ) -> Result<String, String> {
        if !world_x.is_finite()
            || !world_z.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !depth.is_finite()
            || depth <= 0.0
        {
            return Err(
                "Invalid crater parameters (world_x/z must be finite, radius > 0, depth > 0)"
                    .to_string(),
            );
        }
        if find_terrain_at_world_xz(self.active_world(), world_x, world_z).is_none() {
            return Err("No active TerrainComp entity in scene".to_string());
        }
        self.ensure_play_world_for_gas();
        // Flush any pending initial MPM rest-reset BEFORE uploading the cratered heightfield
        // so a deferred `reset_to_rest` can never overwrite our fresh crater!
        if self.pending_mpm_reset {
            self.mpm.reset_to_rest(queue);
            self.pending_mpm_reset = false;
        }
        let Some(mut pw) = self.play_world.take() else {
            return Err("No active Play world".to_string());
        };

        let Some(tid) = find_terrain_at_world_xz(&pw, world_x, world_z) else {
            self.play_world = Some(pw);
            return Err("No active TerrainComp entity in Play world".to_string());
        };

        let (global, dirty_chunks_count) = {
            let e = pw.hecs_entity(tid).expect("terrain hecs entity");
            let global = pw
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            if already_stamped_cpu {
                let dc = pw
                    .ecs
                    .get::<&TerrainComp>(e)
                    .map(|tc| tc.dirty_chunks.len())
                    .unwrap_or(0);
                (global, dc)
            } else {
                let surface_y = pw
                    .ecs
                    .get::<&TerrainComp>(e)
                    .map(|tc| tc.sample_world(global, world_x, world_z).pos[1])
                    .unwrap_or(0.0);
                let inv = if global.is_finite() && global.determinant().abs() > 1e-8 {
                    global.inverse()
                } else {
                    Mat4::IDENTITY
                };
                let lp = inv.transform_point3(Vec3::new(world_x, surface_y, world_z));
                let sx = global.x_axis.truncate().length().max(1e-3);
                let sy = global.y_axis.truncate().length().max(1e-3);
                let sz = global.z_axis.truncate().length().max(1e-3);
                let local_radius = radius / ((sx + sz) * 0.5);
                let local_depth = depth / sy;
                let res = {
                    let mut tc = pw
                        .ecs
                        .get::<&mut TerrainComp>(e)
                        .expect("TerrainComp present");
                    tc.stamp_crater_local(lp.x, lp.z, local_radius, local_depth)
                };
                (global, res.dirty_chunks.len())
            }
        };

        // Also stamp shockwave footprint + grass press trail at crater center
        inject_terrain_trail_into_world(
            &mut pw,
            world_x,
            world_z,
            TrailChannel::Print,
            (radius * 0.9).max(0.4),
            1.15,
        );
        inject_terrain_trail_into_world(
            &mut pw,
            world_x,
            world_z,
            TrailChannel::Press,
            (radius * 1.35).max(0.6),
            1.1,
        );

        // Incremental GPU update (ONLY dirty chunks rebake via AssetServer!)
        if self.mpm.particle_count() > 0 {
            if let Some(e) = pw.hecs_entity(tid) {
                if let Ok(tc) = pw.ecs.get::<&TerrainComp>(e) {
                    let field = extract_mpm_terrain_field(&tc, global);
                    self.mpm.upload_terrain_field(device, queue, Some(&field));
                }
            }
            if !self.rebuild_mpm_static_tail_gpu(device, queue, &pw) {
                self.rebuild_play_gpu_world(device, queue, &mut pw);
            }
        } else {
            let live_skin_palettes: Vec<(EntityId, Vec<Mat4>, bool)> = pw
                .ecs
                .query::<(&EntityId, &SkeletonComp)>()
                .iter()
                .filter_map(|(_, (eid, sk))| {
                    (sk.skinned && !sk.skin_matrices.is_empty()).then(|| {
                        (
                            *eid,
                            sk.skin_matrices.clone(),
                            sk.skin_mode == engine_anim::SkinMode::Dqs,
                        )
                    })
                })
                .collect();
            let saved_dynamic_splats = self.snapshot_play_dynamic_splats(&pw);
            let mut assembled = assemble_scene_instances(
                &pw,
                &mut self.state.assets,
                Some(self.state.bake_resolution),
            );
            if let Some(ref manifest) = self.active_hlod_manifest {
                engine_scene::hlod::mount_hlod_manifest_into_assembled(
                    &mut assembled,
                    &mut self.state.assets,
                    manifest,
                );
            }
            self.hlod_cell_bindings = std::mem::take(&mut assembled.hlod_cell_bindings);
            let restored_active_counts = Self::restore_play_dynamic_splats(
                &saved_dynamic_splats,
                &mut assembled.local_splats,
                &assembled.dynamic_splat_bindings,
            );
            self.pool.upload_rest_instanced(
                device,
                queue,
                &assembled.local_splats,
                &assembled.splat_instance_ids,
                &assembled.instances,
            );
            self.apply_assembled_lod_specs(queue, &assembled.instance_lod_specs);
            self.pool
                .upload_materials(device, queue, &assembled.materials);
            self.pool.upload_sh_sideband(
                device,
                queue,
                &assembled.sh_coeffs_u32,
                &assembled.sh_instance_meta,
                assembled.sh_splat_count,
            );
            self.pool.upload_pbr_sideband(
                device,
                queue,
                &assembled.pbr_sideband_u32,
                &assembled.pbr_instance_meta,
                assembled.pbr_splat_count,
            );
            self.pool.upload_gstex_sideband(
                device,
                queue,
                &assembled.gstex_uvs,
                &assembled.gstex_instance_meta,
                assembled.gstex_atlas_dim,
                &assembled.gstex_layers,
                assembled.gstex_splat_count,
            );
            self.upload_skin_bindings(device, queue, &assembled.skinned_bindings);
            for (eid, mats, prefer_dqs) in live_skin_palettes {
                self.skinner
                    .update_entity_bones_with_mode(eid.0, &mats, prefer_dqs);
            }
            self.upload_terrain_trail_bindings(device, &assembled.terrain_trail_bindings);
            self.upload_chemistry_surface_bindings(device, &assembled.chemistry_surface_bindings);
            self.upload_wind_foliage_bindings_filtered(
                device,
                &assembled.wind_foliage_bindings,
                &assembled.local_splats,
            );
            self.pool_splats_cpu = assembled.local_splats;
            self.instance_local_bounds = assembled.instance_local_bounds;
            self.cached_world_bounds = None;
            self.entity_to_instance = assembled.entity_to_instance;
            sync_play_baked_materials_baseline_fields(
                &mut self.play_baked_materials,
                &self.entity_to_instance,
                &pw,
                false,
            );
            self.sync_semantic_motion_bindings(device);
            self.entity_to_material = assembled.entity_to_material;
            self.dynamic_splat_ranges = assembled
                .dynamic_splat_bindings
                .into_iter()
                .map(|b| (b.entity_id, (b.splat_offset, b.capacity)))
                .collect();
            self.dynamic_splat_active_counts = restored_active_counts;
            self.pending_rest_to_live_copy = true;
            self.skinner.mark_dirty();
            self.terrain_trails.mark_dirty();
            self.chemistry_surface.mark_dirty();
        }

        self.step_play_terrain_trails_cpu(&mut pw, 0.0);
        rebuild_play_nav_region(
            &mut pw,
            [world_x - radius - 0.35, world_z - radius - 0.35],
            [world_x + radius + 0.35, world_z + radius + 0.35],
        );
        self.play_world = Some(pw);
        self.play_world_structure_dirty = true;
        let msg = format!(
            "Stamped runtime crater at ({world_x:.2}, {world_z:.2}, r={radius:.2}, d={depth:.2}, {dirty_chunks_count} dirty chunk(s))"
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Inject an elemental chemistry impulse (`Fire`, `Water`, `Oil`, `Frost`, `Electricity`, `Fuel`, `Extinguish`)
    /// into Play mode's persistent `EnvironmentFieldComp` without mutating Edit `state.world`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn handle_chemistry_inject(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: Option<EntityId>,
        pos_xz: [f32; 2],
        radius: f32,
        element: ElementKind,
        strength: f32,
    ) -> Result<String, String> {
        if !pos_xz[0].is_finite()
            || !pos_xz[1].is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !strength.is_finite()
            || strength <= 0.0
        {
            return Err(
                "Invalid chemistry inject parameters (pos_xz finite, radius > 0, strength > 0)"
                    .to_string(),
            );
        }
        let target_id = {
            let w = self.active_world();
            match entity {
                Some(id) => {
                    let e = w
                        .hecs_entity(id)
                        .ok_or_else(|| format!("Entity {} not found", id.0))?;
                    if w.ecs.get::<&EnvironmentFieldComp>(e).is_err() {
                        return Err(format!("Entity {} has no EnvironmentFieldComp", id.0));
                    }
                    id
                }
                None => find_active_chemistry_entity(w)
                    .ok_or_else(|| "No active EnvironmentFieldComp entity in scene".to_string())?,
            }
        };

        self.ensure_play_world_for_gas();
        let Some(mut pw) = self.play_world.take() else {
            return Err("No active Play world".to_string());
        };
        let affected = if let Some(e) = pw.hecs_entity(target_id) {
            if let Ok(mut ef) = pw.ecs.get::<&mut EnvironmentFieldComp>(e) {
                let grid = ef.ensure_grid();
                let n = grid.inject(pos_xz[0], pos_xz[1], radius, element, strength);
                ef.dirty_texture = true;
                n
            } else {
                0
            }
        } else {
            0
        };
        let sim_time = self.clock.sim_time;
        if matches!(element, ElementKind::Fire | ElementKind::Oil) {
            self.wildfire_accum_dt = 0.10;
        }
        refresh_play_nav_chemistry_costs(&mut pw);
        self.upload_world_chemistry_texture(device, queue, &mut pw, sim_time);
        self.play_world = Some(pw);
        self.play_world_visuals_dirty = true;
        let msg = format!(
            "Injected {:?} (r={radius:.2}, s={strength:.2}) at ({:.2}, {:.2}) -> {affected} cell(s)",
            element, pos_xz[0], pos_xz[1]
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Deterministically advance Play mode's persistent chemistry field & cross-system reactions
    /// (wildfire voxel burning, GAS exposure tags, updrafts, GPU texture upload) by `steps` ticks.
    pub(crate) fn handle_chemistry_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        steps: u32,
        dt: f32,
    ) -> Result<String, String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err("Chemistry step dt must be finite and > 0".to_string());
        }
        if find_active_chemistry_entity(self.active_world()).is_none() {
            return Err("No active EnvironmentFieldComp entity in scene".to_string());
        }
        let n_steps = steps.clamp(1, 600);
        let step_dt = dt.clamp(0.001, 0.1);
        self.ensure_play_world_for_gas();
        let Some(mut pw) = self.play_world.take() else {
            return Err("No active Play world".to_string());
        };
        let mut sim_t = self.clock.sim_time;
        for _ in 0..n_steps {
            sim_t += step_dt;
            self.step_play_living_world_cpu(device, queue, &mut pw, step_dt, sim_t);
        }
        self.play_world = Some(pw);
        self.play_world_visuals_dirty = true;
        let msg = format!("Stepped chemistry field by {n_steps} tick(s) (dt={step_dt:.4}s)");
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Execute a Play-mode explosive destruction blast against one or all `DestructibleVoxelComp`
    /// entities, propagating bounded `Explosive` chain reactions, spawning detached `DebrisIsland`s
    /// as independent secondarily-destructible `MpmBodyComp(DynamicRigid)` entities, and rebuilding
    /// Play GPU/MPM buffers while keeping Edit `state.world` 100% untouched for lossless Stop rollback.
    pub(crate) fn handle_destruct_blast(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: Option<EntityId>,
        world_center: [f32; 3],
        radius: f32,
        power: f32,
    ) -> Result<String, String> {
        if !world_center[0].is_finite()
            || !world_center[1].is_finite()
            || !world_center[2].is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !power.is_finite()
            || power <= 0.0
        {
            return Err(
                "Invalid destruct blast parameters (center finite, radius > 0, power > 0)"
                    .to_string(),
            );
        }
        {
            let w = self.active_world();
            if let Some(eid) = entity {
                let e = w
                    .hecs_entity(eid)
                    .ok_or_else(|| format!("Entity {} not found", eid.0))?;
                if w.ecs.get::<&DestructibleVoxelComp>(e).is_err() {
                    return Err(format!("Entity {} has no DestructibleVoxelComp", eid.0));
                }
            } else {
                let has_any = w.entity_ids().iter().any(|&id| {
                    w.is_effective_active(id)
                        && w.hecs_entity(id)
                            .map(|e| w.ecs.get::<&DestructibleVoxelComp>(e).is_ok())
                            .unwrap_or(false)
                });
                if !has_any {
                    return Err("No active DestructibleVoxelComp entity in scene".to_string());
                }
            }
        }

        self.ensure_play_world_for_gas();
        let Some(mut pw) = self.play_world.take() else {
            return Err("No active Play world".to_string());
        };
        let (removed_total, islands_spawned, sec_count) = self.apply_destruct_blast_in_play_world(
            device,
            queue,
            &mut pw,
            entity,
            Vec3::from(world_center),
            radius,
            power,
        );
        self.play_world = Some(pw);
        let msg = format!(
            "Destruct blast at ({:.2}, {:.2}, {:.2}, r={radius:.2}, p={power:.2}): removed {removed_total} voxel(s), spawned {islands_spawned} rigid island(s), {sec_count} secondary detonation(s)",
            world_center[0], world_center[1], world_center[2]
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    fn apply_destruct_blast_in_play_world(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pw: &mut GameWorld,
        target_entity: Option<EntityId>,
        world_center: Vec3,
        radius: f32,
        power: f32,
    ) -> (usize, usize, usize) {
        let (
            total_removed,
            islands_spawned,
            total_secondary,
            any_mpm_voxel_modified,
            fire_ignitions,
            fx_batch,
        ) = self.apply_destruct_blasts_cpu(pw, vec![(world_center, radius, power, target_entity)]);
        self.emit_destruct_fx_batch(pw, &fx_batch);

        // Secondary explosive detonations ignite the persistent chemistry field as well!
        if !fire_ignitions.is_empty() {
            if let Some(cid) = find_active_chemistry_entity(pw) {
                if let Some(ce) = pw.hecs_entity(cid) {
                    if let Ok(mut ef) = pw.ecs.get::<&mut EnvironmentFieldComp>(ce) {
                        let grid = ef.ensure_grid();
                        for (pos_xz, r) in &fire_ignitions {
                            grid.inject(pos_xz[0], pos_xz[1], *r, ElementKind::Fire, 1.0);
                            grid.inject(pos_xz[0], pos_xz[1], *r * 0.85, ElementKind::Oil, 0.5);
                        }
                        ef.dirty_texture = true;
                    }
                }
            }
            let sim_t = self.clock.sim_time;
            self.upload_world_chemistry_texture(device, queue, pw, sim_t);
        }

        if total_removed > 0 || islands_spawned > 0 {
            self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
            self.play_spatial_cache_dirty = true;
            if self.mpm.particle_count() > 0 && islands_spawned == 0 && !any_mpm_voxel_modified {
                if !self.rebuild_mpm_static_tail_gpu(device, queue, pw) {
                    self.rebuild_play_gpu_world(device, queue, pw);
                }
            } else {
                self.rebuild_play_gpu_world(device, queue, pw);
            }
            self.mpm.queue_impulse(
                world_center.to_array(),
                [0.0, (power * 0.22).clamp(0.45, 2.2), 0.0],
                radius.max(0.75),
            );
            // Incrementally rebuild local 2.5D NavGrid spans around the blast so AI reroutes immediately!
            let pad = radius + 0.65;
            rebuild_play_nav_region(
                pw,
                [world_center.x - pad, world_center.z - pad],
                [world_center.x + pad, world_center.z + pad],
            );
            let blast_cue = engine_gas::GameplayCueEvent {
                cue_tag: GameplayTag::new("Cue.Destruct.Blast"),
                op: engine_gas::GameplayCueOp::Executed,
                source_entity: 0,
                target_entity: target_entity.map(|e| e.0).unwrap_or(0),
                magnitude: power,
                position: Some(world_center.to_array()),
                payload: serde_json::Value::Null,
            };
            dispatch_gameplay_cue_audio(
                pw,
                &mut self.audio,
                &blast_cue,
                &self.project.manifest.audio.cue_routing,
            );
        }

        (total_removed, islands_spawned, total_secondary)
    }

    /// Bake one (or the first active) `NavGridComp` strictly inside Play mode's `play_world`
    /// (`edit_persistent == false` NEVER mutates Edit `state.world`!).
    pub(crate) fn handle_nav_bake(&mut self, entity: Option<EntityId>) -> Result<String, String> {
        let target_id = {
            let w = self.active_world();
            match entity {
                Some(id) => {
                    let e = w
                        .hecs_entity(id)
                        .ok_or_else(|| format!("Entity {} not found", id.0))?;
                    if w.ecs.get::<&NavGridComp>(e).is_err() {
                        return Err(format!("Entity {} has no NavGridComp", id.0));
                    }
                    id
                }
                None => find_active_nav_grid_entity(w)
                    .ok_or_else(|| "No active NavGridComp entity in scene".to_string())?,
            }
        };

        self.ensure_play_world_for_gas();
        let Some(pw) = self.play_world.take() else {
            return Err("No active Play world".to_string());
        };
        let cw = build_gameplay_collision_world(&pw);
        let bake_res: Result<(usize, u64, usize, usize), String> = (|| {
            let e = pw
                .hecs_entity(target_id)
                .ok_or_else(|| format!("Entity {} not found in Play world", target_id.0))?;
            let mut ng = pw
                .ecs
                .get::<&mut NavGridComp>(e)
                .map_err(|_| format!("Entity {} has no NavGridComp", target_id.0))?;
            ng.bake_full(&cw);
            Ok((
                ng.runtime.walkable_span_count,
                ng.runtime.generation,
                ng.runtime.width,
                ng.runtime.depth,
            ))
        })();
        // Always restore `play_world` even if lookup returned Err!
        self.play_world = Some(pw);
        let (spans, gen_id, w_cells, d_cells) = bake_res?;
        let msg = format!(
            "Baked NavGrid #{} ({w_cells}x{d_cells}, {spans} walkable spans, gen={gen_id})",
            target_id.0
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Update a `NavAgentComp`'s runtime `NavGoal` in Play mode (never mutates Edit `state.world`).
    pub(crate) fn handle_nav_set_goal(
        &mut self,
        entity: EntityId,
        goal: NavGoal,
    ) -> Result<String, String> {
        {
            let w = self.active_world();
            let e = w
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            if w.ecs.get::<&NavAgentComp>(e).is_err() {
                return Err(format!("Entity {} has no NavAgentComp", entity.0));
            }
        }
        self.ensure_play_world_for_gas();
        let Some(ref mut pw) = self.play_world else {
            return Err("No active Play world".to_string());
        };
        let e = pw
            .hecs_entity(entity)
            .ok_or_else(|| format!("Entity {} not found in Play world", entity.0))?;
        let mut na = pw
            .ecs
            .get::<&mut NavAgentComp>(e)
            .map_err(|_| format!("Entity {} has no NavAgentComp", entity.0))?;
        na.goal = goal;
        na.reset_runtime();
        let msg = format!("Updated NavAgent #{} goal (Play runtime)", entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Queue a Play-mode movement/jump/sprint impulse (or timed hold) onto a `CharacterControllerComp`.
    pub(crate) fn handle_char_move(
        &mut self,
        entity: EntityId,
        wish_xz: [f32; 2],
        jump: bool,
        sprint: bool,
        duration: f32,
    ) -> Result<String, String> {
        {
            let w = self.active_world();
            let e = w
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            if w.ecs.get::<&CharacterControllerComp>(e).is_err() {
                return Err(format!("Entity {} has no CharacterControllerComp", entity.0));
            }
        }
        self.ensure_play_world_for_gas();
        let Some(ref mut pw) = self.play_world else {
            return Err("No active Play world".to_string());
        };
        let e = pw
            .hecs_entity(entity)
            .ok_or_else(|| format!("Entity {} not found in Play world", entity.0))?;
        let mut cc = pw
            .ecs
            .get::<&mut CharacterControllerComp>(e)
            .map_err(|_| format!("Entity {} has no CharacterControllerComp", entity.0))?;
        if duration > 1e-4 {
            self.char_move_holds.insert(
                entity,
                CharMoveHold {
                    wish_xz,
                    jump,
                    sprint,
                    remaining: duration,
                },
            );
        } else {
            cc.runtime.scripted_wish_xz = wish_xz;
            if jump {
                cc.runtime.scripted_jump = true;
            }
            cc.runtime.scripted_sprint = sprint;
        }
        let msg = format!(
            "Queued CharMove #{} wish=({:.2},{:.2}) jump={jump} sprint={sprint} dur={duration:.2}s",
            entity.0, wish_xz[0], wish_xz[1]
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    /// Teleport an entity in Play mode (resets KCC velocity/grounded and syncs GPU instances).
    pub(crate) fn handle_char_teleport(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        pos: [f32; 3],
    ) -> Result<String, String> {
        {
            let w = self.active_world();
            if w.hecs_entity(entity).is_none() {
                return Err(format!("Entity {} not found", entity.0));
            }
        }
        self.ensure_play_world_for_gas();
        self.char_move_holds.remove(&entity);
        let mut dirty_out = ScriptStepOutput::default();
        if let Some(ref mut pw) = self.play_world {
            let e = pw
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found in Play world", entity.0))?;
            if let Ok(mut tr) = pw.ecs.get::<&mut Transform>(e) {
                tr.pos = pos;
            } else {
                return Err(format!("Entity {} has no Transform", entity.0));
            }
            if let Ok(mut cc) = pw.ecs.get::<&mut CharacterControllerComp>(e) {
                cc.runtime.velocity = [0.0; 3];
                cc.runtime.grounded = false;
                cc.runtime.ground_entity = None;
                cc.runtime.coyote_timer = 0.0;
                cc.runtime.jump_buffer_timer = 0.0;
                cc.runtime.scripted_jump_rising = false;
            }
            pw.rebuild_children_and_transforms();
            dirty_out.dirty_instances.push(entity);
            let mut stack: Vec<EntityId> = pw.children_of(entity).to_vec();
            while let Some(cid) = stack.pop() {
                dirty_out.dirty_instances.push(cid);
                stack.extend(pw.children_of(cid));
            }
        }
        self.apply_play_world_visual_script_output(device, queue, &dirty_out);
        let msg = format!(
            "Teleported entity #{} to ({:.2}, {:.2}, {:.2}) (Play runtime)",
            entity.0, pos[0], pos[1], pos[2]
        );
        self.status_message = msg.clone();
        Ok(msg)
    }

    #[allow(clippy::type_complexity)]
    fn apply_destruct_blasts_cpu(
        &self,
        pw: &mut GameWorld,
        seeds: Vec<(Vec3, f32, f32, Option<EntityId>)>,
    ) -> (
        usize,
        usize,
        usize,
        bool,
        Vec<([f32; 2], f32)>,
        crate::living_fx_bridge::DestructFxBatch,
    ) {
        use std::collections::VecDeque;

        const MAX_CHAIN_EPICENTERS: usize = 16;
        let mut queue_blasts: VecDeque<(Vec3, f32, f32, Option<EntityId>)> = VecDeque::new();
        let mut processed_epicenters: Vec<Vec3> = Vec::new();
        for seed in seeds {
            if processed_epicenters.len() < MAX_CHAIN_EPICENTERS {
                processed_epicenters.push(seed.0);
                queue_blasts.push_back(seed);
            }
        }

        let mut total_removed = 0usize;
        let mut total_secondary = 0usize;
        let mut any_mpm_voxel_modified = false;
        let mut pending_islands: Vec<PendingDebrisIslandSpawn> = Vec::new();
        let mut fire_ignitions: Vec<([f32; 2], f32)> = Vec::new();
        let mut fx_batch = crate::living_fx_bridge::DestructFxBatch::default();

        while let Some((center, rad, pwr, explicit_target)) = queue_blasts.pop_front() {
            let candidates: Vec<EntityId> = match explicit_target {
                Some(eid) => vec![eid],
                None => pw
                    .entity_ids()
                    .iter()
                    .copied()
                    .filter(|&id| {
                        pw.is_effective_active(id)
                            && pw
                                .hecs_entity(id)
                                .map(|e| pw.ecs.get::<&DestructibleVoxelComp>(e).is_ok())
                                .unwrap_or(false)
                    })
                    .collect(),
            };

            for eid in candidates {
                let Some(e) = pw.hecs_entity(eid) else {
                    continue;
                };
                let global = pw
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                if !global.is_finite() || global.determinant().abs() <= 1e-8 {
                    continue;
                }
                let inv = global.inverse();
                let sx = global.x_axis.truncate().length();
                let sy = global.y_axis.truncate().length();
                let sz = global.z_axis.truncate().length();
                let scale_avg = ((sx + sy + sz) / 3.0).max(1e-4);
                let local_center = inv.transform_point3(center);
                let local_radius = rad / scale_avg;

                let parent_name = pw
                    .ecs
                    .get::<&Name>(e)
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|_| format!("Voxel_{}", eid.0));
                let parent_material = pw
                    .ecs
                    .get::<&PixelMaterialComp>(e)
                    .ok()
                    .map(|m| (*m).clone());
                let is_mpm_ent = self
                    .mpm_meta
                    .as_ref()
                    .map(|m| m.is_mpm_entity(eid))
                    .unwrap_or(false)
                    || pw.ecs.get::<&MpmBodyComp>(e).is_ok();

                let (res, splat_scale, outline_group, generation): (BlastResult, f32, u16, u32) = {
                    let Ok(mut dv) = pw.ecs.get::<&mut DestructibleVoxelComp>(e) else {
                        continue;
                    };
                    let r = dv.carve_sphere(local_center, local_radius, pwr);
                    (r, dv.splat_scale, dv.outline_group_id, dv.generation)
                };

                if res.removed_count == 0 && res.detached_islands.is_empty() {
                    continue;
                }

                total_removed += res.removed_count;
                if is_mpm_ent {
                    any_mpm_voxel_modified = true;
                }
                let has_sec = !res.secondary_explosions.is_empty();
                fx_batch
                    .blast_sites
                    .push((center, rad, res.primary_material, has_sec));
                crate::living_fx_bridge::push_local_debris_to_batch(
                    &mut fx_batch,
                    global,
                    &res.blast_debris,
                );
                crate::living_fx_bridge::push_local_debris_to_batch(
                    &mut fx_batch,
                    global,
                    &res.micro_debris,
                );
                let island_color = res
                    .primary_material
                    .map(|m| m.props().color)
                    .unwrap_or([164, 152, 138]);
                for sec_local in &res.secondary_explosions {
                    let sec_world = global.transform_point3(Vec3::from(*sec_local));
                    if !sec_world.is_finite() {
                        continue;
                    }
                    total_secondary += 1;
                    fx_batch.secondary_sites.push(sec_world);
                    fire_ignitions.push(([sec_world.x, sec_world.z], (rad * 1.15).clamp(1.2, 4.0)));
                    let far_enough = processed_epicenters
                        .iter()
                        .all(|&p| p.distance_squared(sec_world) >= 0.65 * 0.65);
                    if far_enough && processed_epicenters.len() < MAX_CHAIN_EPICENTERS {
                        processed_epicenters.push(sec_world);
                        queue_blasts.push_back((sec_world, 2.2, 6.0, None));
                    }
                }
                for island in res.detached_islands {
                    let iw = global * Mat4::from_translation(island.local_offset);
                    let wpos = iw.w_axis.truncate();
                    let wvel = global
                        .transform_vector3(island.linear_vel)
                        .clamp(Vec3::splat(-14.0), Vec3::splat(14.0));
                    fx_batch
                        .falling_islands
                        .push((wpos, wvel, island.voxel_count, island_color));
                    pending_islands.push(PendingDebrisIslandSpawn {
                        parent_name: parent_name.clone(),
                        parent_global: global,
                        splat_scale,
                        outline_group,
                        parent_gen: generation,
                        parent_material: parent_material.clone(),
                        island,
                    });
                }
            }
        }

        let islands_spawned = Self::spawn_detached_islands_in_play_world(pw, pending_islands);
        (
            total_removed,
            islands_spawned,
            total_secondary,
            any_mpm_voxel_modified,
            fire_ignitions,
            fx_batch,
        )
    }

    /// Incrementally rebuild ONLY the tail-packed static `TerrainComp` + static `DestructibleVoxelComp`
    /// splats and their GPU `TerrainTrails` / `ChemistrySurface` bindings in an active MPM scene —
    /// preserving all live MPM particles & falling `DynamicRigid` debris with ZERO reset or teleportation!
    fn rebuild_mpm_static_tail_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pw: &GameWorld,
    ) -> bool {
        let tail_offset = self
            .mpm_meta
            .as_ref()
            .map(|m| m.terrain_tail_splat_offset as usize)
            .unwrap_or(0);
        let base_inst_ids: Vec<u32> = self
            .mpm_meta
            .as_ref()
            .map(|m| m.splat_instance_ids[..m.splat_instance_ids.len().min(tail_offset)].to_vec())
            .unwrap_or_default();
        if tail_offset > self.pool_splats_cpu.len() || base_inst_ids.len() != tail_offset {
            return false;
        }
        let mut new_splats = self.pool_splats_cpu[..tail_offset].to_vec();
        let mut new_inst_ids = base_inst_ids;
        // Strictly slice BASE instances only (never bake live VFX overlays into base_instance_count!)
        let base_inst_count =
            (self.pool.base_instance_count as usize).min(self.pool.instances_cpu.len());
        let cur_base_instances = self.pool.instances_cpu[..base_inst_count].to_vec();
        let mut trail_bindings = Vec::new();
        let mut chem_bindings = Vec::new();

        // 1. Re-append all active TerrainComp splats (matches builder.rs Step 7 order)
        for &id in pw.entity_ids() {
            if !pw.is_effective_active(id) {
                continue;
            }
            let Some(resolved) =
                resolve_entity_terrain_chunks(pw, id, &mut self.state.assets, false)
            else {
                continue;
            };
            let inst_idx = self.entity_to_instance.get(&id).copied().unwrap_or(0);
            let is_identity = resolved.model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let splat_offset = new_splats.len() as u32;
            let mut local_chunk_splats = Vec::new();
            let mut reactions = Vec::new();
            for &aid in &resolved.chunk_asset_ids {
                if let Some(asset) = self.state.assets.get(aid) {
                    local_chunk_splats.extend_from_slice(&asset.splats);
                    if resolved.trails_enabled {
                        for i in 0..asset.splats.len() {
                            reactions.push(asset.extra_meta.get(i).copied().unwrap_or(0));
                        }
                    }
                }
            }
            apply_entity_paint_layer_in_place(pw, id, &mut local_chunk_splats, 0);
            for ls in local_chunk_splats {
                let s = if is_identity {
                    ls
                } else {
                    ls.transformed(resolved.model)
                };
                new_splats.push(s);
                new_inst_ids.push(inst_idx);
            }
            let splat_count = (new_splats.len() as u32).saturating_sub(splat_offset);
            if resolved.trails_enabled && splat_count > 0 {
                trail_bindings.push(TerrainTrailBinding {
                    entity_id: id,
                    splat_offset,
                    splat_count,
                    reactions,
                    model: resolved.model,
                    is_world_space: true,
                    ripple_speed: resolved.ripple_speed,
                    print_depth: resolved.print_depth,
                    press_displacement: resolved.press_displacement,
                });
            }
            if splat_count > 0 {
                chem_bindings.push(ChemistrySurfaceBinding {
                    entity_id: id,
                    splat_offset,
                    splat_count,
                    model: resolved.model,
                    is_world_space: true,
                    reactivity: 0b111,
                });
            }
        }

        // 2. Re-append all active static (non-MPM) DestructibleVoxelComp splats!
        for &id in pw.entity_ids() {
            if !pw.is_effective_active(id)
                || self
                    .mpm_meta
                    .as_ref()
                    .map(|m| m.is_mpm_entity(id))
                    .unwrap_or(false)
            {
                continue;
            }
            let is_mpm_body = pw
                .hecs_entity(id)
                .map(|e| pw.ecs.get::<&MpmBodyComp>(e).is_ok())
                .unwrap_or(false);
            if is_mpm_body {
                continue;
            }
            let Some(resolved) =
                resolve_entity_destruct_bricks(pw, id, &mut self.state.assets, false)
            else {
                continue;
            };
            let inst_idx = self.entity_to_instance.get(&id).copied().unwrap_or(0);
            let is_identity = resolved.model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let splat_offset = new_splats.len() as u32;
            let mut local_brick_splats = Vec::new();
            for &aid in &resolved.brick_asset_ids {
                if let Some(asset) = self.state.assets.get(aid) {
                    local_brick_splats.extend_from_slice(&asset.splats);
                }
            }
            apply_entity_paint_layer_in_place(pw, id, &mut local_brick_splats, 0);
            for ls in local_brick_splats {
                let s = if is_identity {
                    ls
                } else {
                    ls.transformed(resolved.model)
                };
                new_splats.push(s);
                new_inst_ids.push(inst_idx);
            }
            let splat_count = (new_splats.len() as u32).saturating_sub(splat_offset);
            if splat_count > 0 {
                chem_bindings.push(ChemistrySurfaceBinding {
                    entity_id: id,
                    splat_offset,
                    splat_count,
                    model: resolved.model,
                    is_world_space: true,
                    reactivity: 0b111,
                });
            }
        }

        self.pool.upload_rest_instanced(
            device,
            queue,
            &new_splats,
            &new_inst_ids,
            &cur_base_instances,
        );
        self.pool_splats_cpu = new_splats;
        self.upload_terrain_trail_bindings(device, &trail_bindings);
        self.upload_chemistry_surface_bindings(device, &chem_bindings);
        // Re-attach any active Play-mode VFX live overlay tail cleanly!
        self.sync_play_mpm_live_overlay(device, queue, pw);
        self.pending_rest_to_live_copy = true;
        self.terrain_trails.mark_dirty();
        self.chemistry_surface.mark_dirty();
        self.play_world_structure_dirty = true;
        self.play_world_visuals_dirty = true;
        true
    }

    fn spawn_detached_islands_in_play_world(
        pw: &mut GameWorld,
        islands: Vec<PendingDebrisIslandSpawn>,
    ) -> usize {
        if islands.is_empty() {
            return 0;
        }
        let mut spawned = 0usize;
        for (idx, item) in islands.into_iter().enumerate() {
            let PendingDebrisIslandSpawn {
                parent_name,
                parent_global,
                splat_scale,
                outline_group,
                parent_gen,
                parent_material,
                island,
            } = item;
            if island.voxel_count == 0 {
                continue;
            }
            let island_world = parent_global * Mat4::from_translation(island.local_offset);
            let tr = decompose_local_mat4_safe(island_world);
            let world_vel = parent_global
                .transform_vector3(island.linear_vel)
                .clamp(Vec3::splat(-14.0), Vec3::splat(14.0));
            let world_ang_vel = parent_global
                .transform_vector3(island.angular_vel)
                .clamp(Vec3::splat(-6.0), Vec3::splat(6.0));
            let dv = DestructibleVoxelComp::from_fragment_volume(
                island.volume,
                splat_scale,
                outline_group,
                parent_gen.saturating_add(1),
            );
            let mpm_body = MpmBodyComp {
                material: MpmMaterialKind::DynamicRigid,
                youngs_modulus: 600.0,
                poissons_ratio: 0.25,
                density: (island.mass / (island.voxel_count as f32).max(1.0)).clamp(0.8, 4.0),
                friction_angle_deg: 40.0,
                fill_interior: false,
                initial_velocity: world_vel.to_array(),
                initial_angular_velocity: world_ang_vel.to_array(),
                ..MpmBodyComp::default()
            };
            let mut debris_mat = parent_material.unwrap_or_else(|| PixelMaterialComp {
                color: [220, 214, 204],
                ramp_id: 2,
                outline_group_id: outline_group,
                ..PixelMaterialComp::default()
            });
            debris_mat.outline_group_id = outline_group;
            // Detached DebrisIsland splats carry per-voxel VoxelPalette RGB & inner fracture colors;
            // never let a flat tint_override mask the palette!
            debris_mat.tint_override = false;
            let bp = EntityBlueprint {
                name: format!("{parent_name}_Debris_{}", idx + 1),
                transform: tr,
                ..EntityBlueprint::default()
            }
            .with_comp("material", &debris_mat)
            .with_comp("mpm_body", &mpm_body)
            .with_comp("destructible_voxel", &dv);
            pw.spawn_blueprint(bp);
            spawned += 1;
        }
        if spawned > 0 {
            pw.rebuild_children_and_transforms();
        }
        spawned
    }

    /// Snapshot live Play-mode `DynamicSplatComp` CPU slices before a non-MPM GPU pool rebuild
    /// (e.g., spawning/expiring `cue_vfx` particles or stamping terrain craters) so painted/scripted
    /// dynamic splats survive across pool rebuilds without flickering or vanishing.
    fn snapshot_play_dynamic_splats(&self, pw: &GameWorld) -> Vec<(EntityId, Vec<SplatGpu>)> {
        self.dynamic_splat_active_counts
            .iter()
            .filter_map(|(&eid, &active_count)| {
                if active_count == 0 || pw.hecs_entity(eid).is_none() {
                    return None;
                }
                let &(old_base, old_cap) = self.dynamic_splat_ranges.get(&eid)?;
                let count = active_count.min(old_cap) as usize;
                let start = old_base as usize;
                let end = start.saturating_add(count).min(self.pool_splats_cpu.len());
                if end <= start {
                    return None;
                }
                Some((eid, self.pool_splats_cpu[start..end].to_vec()))
            })
            .collect()
    }

    fn restore_play_dynamic_splats(
        saved: &[(EntityId, Vec<SplatGpu>)],
        local_splats: &mut [SplatGpu],
        bindings: &[engine_scene::scene_doc::DynamicSplatBinding],
    ) -> HashMap<EntityId, u32> {
        let mut restored = HashMap::new();
        if saved.is_empty() || bindings.is_empty() {
            return restored;
        }
        let new_ranges: HashMap<EntityId, (u32, u32)> = bindings
            .iter()
            .map(|b| (b.entity_id, (b.splat_offset, b.capacity)))
            .collect();
        for (eid, slice) in saved {
            if let Some(&(new_base, new_cap)) = new_ranges.get(eid) {
                let copy_len = slice.len().min(new_cap as usize);
                let start = new_base as usize;
                let end = start.saturating_add(copy_len).min(local_splats.len());
                if end > start {
                    let actual = end - start;
                    local_splats[start..end].copy_from_slice(&slice[..actual]);
                    restored.insert(*eid, actual as u32);
                }
            }
        }
        restored
    }

    /// Rebuild Play-mode GPU splat/instance/MPM buffers directly from `pw` (used when runtime voxel
    /// destruction or wildfire collapses carve geometry or spawn new `DynamicRigid` debris islands),
    /// while leaving Edit `state.world` completely untouched for 100% lossless Stop rollback.
    fn rebuild_play_gpu_world(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pw: &mut GameWorld,
    ) {
        self.bump_scene_epoch();
        hydrate_world_destructibles(pw, &mut self.state.assets, false);
        pw.rebuild_children_and_transforms();
        let live_skin_palettes: Vec<(EntityId, Vec<Mat4>, bool)> = pw
            .ecs
            .query::<(&EntityId, &SkeletonComp)>()
            .iter()
            .filter_map(|(_, (&eid, sk))| {
                if sk.skinned && !sk.skin_matrices.is_empty() {
                    Some((
                        eid,
                        sk.skin_matrices.clone(),
                        sk.skin_mode == engine_anim::SkinMode::Dqs,
                    ))
                } else {
                    None
                }
            })
            .collect();

        if world_has_mpm(pw) {
            self.entity_to_material.clear();
            self.instance_local_bounds.clear();
            let (wb, meta) = rebuild_mpm_from_world_with_assets(
                &mut self.mpm,
                device,
                queue,
                pw,
                Some(&mut self.state.assets),
                Some(self.state.bake_resolution),
                &mut self.pool,
            );
            self.entity_to_instance = meta.entity_to_instance.clone();
            self.entity_to_material.clear();
            for (&eid, &inst_idx) in &self.entity_to_instance {
                if let Some(inst) = self.pool.instances_cpu.get(inst_idx as usize) {
                    let mat_slot = inst.material_id();
                    let is_per_splat = (inst.entity_id_flags[2]
                        & engine_gpu::splat_pool::INSTANCE_FLAG_PER_SPLAT_MAT)
                        != 0;
                    if mat_slot > 0 && !is_per_splat {
                        self.entity_to_material.insert(eid, mat_slot);
                    }
                }
            }
            self.cached_world_bounds = None;
            if self.mpm.particle_count() > 0 {
                // Mark MPM-owned world-live instances as dynamic shadow casters so static
                // architecture shadows remain cached while MPM particles cast live overlay shadows.
                let live_inst_indices: Vec<u32> = self
                    .pool
                    .instances_cpu
                    .iter()
                    .enumerate()
                    .filter_map(|(i, inst)| {
                        if inst.is_world_space_live() {
                            Some(i as u32)
                        } else {
                            None
                        }
                    })
                    .collect();
                for inst_idx in live_inst_indices {
                    self.pool.mark_instance_dynamic_shadow(inst_idx);
                }
            }
            let bindings = meta.skinned_bindings.clone();
            self.upload_skin_bindings(device, queue, &bindings);
            for (eid, mats, prefer_dqs) in live_skin_palettes {
                self.skinner
                    .update_entity_bones_with_mode(eid.0, &mats, prefer_dqs);
            }
            let trail_bindings = meta.terrain_trail_bindings.clone();
            self.upload_terrain_trail_bindings(device, &trail_bindings);
            let chem_bindings = meta.chemistry_surface_bindings.clone();
            self.upload_chemistry_surface_bindings(device, &chem_bindings);
            let wind_bindings = meta.wind_foliage_bindings.clone();
            self.upload_wind_foliage_bindings_filtered(device, &wind_bindings, &wb.splats);
            self.sync_semantic_motion_bindings_with_splats(device, &wb.splats);
            self.mpm_meta = Some(meta);
            self.pool_splats_cpu = wb.splats;
            self.sync_play_mpm_live_overlay(device, queue, pw);
        } else {
            self.mpm.clear();
            self.mpm_meta = None;
            let saved_dynamic_splats = self.snapshot_play_dynamic_splats(pw);
            let mut assembled = assemble_scene_instances(
                pw,
                &mut self.state.assets,
                Some(self.state.bake_resolution),
            );
            let restored_active_counts = Self::restore_play_dynamic_splats(
                &saved_dynamic_splats,
                &mut assembled.local_splats,
                &assembled.dynamic_splat_bindings,
            );
            self.pool.upload_rest_instanced(
                device,
                queue,
                &assembled.local_splats,
                &assembled.splat_instance_ids,
                &assembled.instances,
            );
            self.apply_assembled_lod_specs(queue, &assembled.instance_lod_specs);
            self.pool
                .upload_materials(device, queue, &assembled.materials);
            self.pool.upload_sh_sideband(
                device,
                queue,
                &assembled.sh_coeffs_u32,
                &assembled.sh_instance_meta,
                assembled.sh_splat_count,
            );
            self.pool.upload_pbr_sideband(
                device,
                queue,
                &assembled.pbr_sideband_u32,
                &assembled.pbr_instance_meta,
                assembled.pbr_splat_count,
            );
            self.pool.upload_gstex_sideband(
                device,
                queue,
                &assembled.gstex_uvs,
                &assembled.gstex_instance_meta,
                assembled.gstex_atlas_dim,
                &assembled.gstex_layers,
                assembled.gstex_splat_count,
            );
            self.upload_skin_bindings(device, queue, &assembled.skinned_bindings);
            for (eid, mats, prefer_dqs) in live_skin_palettes {
                self.skinner
                    .update_entity_bones_with_mode(eid.0, &mats, prefer_dqs);
            }
            self.upload_terrain_trail_bindings(device, &assembled.terrain_trail_bindings);
            self.upload_chemistry_surface_bindings(device, &assembled.chemistry_surface_bindings);
            self.upload_wind_foliage_bindings_filtered(
                device,
                &assembled.wind_foliage_bindings,
                &assembled.local_splats,
            );
            self.pool_splats_cpu = assembled.local_splats;
            self.instance_local_bounds = assembled.instance_local_bounds;
            self.cached_world_bounds = None;
            self.entity_to_instance = assembled.entity_to_instance;
            self.sync_semantic_motion_bindings(device);
            self.entity_to_material = assembled.entity_to_material;
            self.dynamic_splat_ranges = assembled
                .dynamic_splat_bindings
                .into_iter()
                .map(|b| (b.entity_id, (b.splat_offset, b.capacity)))
                .collect();
            self.dynamic_splat_active_counts = restored_active_counts;
        }
        sync_play_baked_materials_baseline_fields(
            &mut self.play_baked_materials,
            &self.entity_to_instance,
            pw,
            false,
        );
        self.pool.set_use_live(true);
        self.pending_rest_to_live_copy = true;
        self.pending_mpm_reset = false;
        self.skinner.mark_dirty();
        self.terrain_trails.mark_dirty();
        self.chemistry_surface.mark_dirty();
        self.play_world_structure_dirty = true;
        self.play_world_visuals_dirty = true;
    }

    /// Surgical in-place GPU splat patch for wildfire-carved `DestructibleVoxelComp` entities
    /// when no detached rigid islands were spawned and no MPM voxel bodies were mutated.
    /// Re-bakes ONLY dirty 8x8x8 bricks via `AssetServer`, pads removed tail slots with zeroed
    /// splats, and updates both `rest_splats_buf` & `live_splats_buf` in O(entity_splats) with
    /// ZERO `rebuild_play_gpu_world` and ZERO MPM reset! Returns `false` to fall back cleanly
    /// if any mutated entity grew beyond its existing slot count or lacks a contiguous slot range.
    fn try_patch_destructibles_in_place(
        &mut self,
        queue: &wgpu::Queue,
        pw: &GameWorld,
        mutated_vids: &[EntityId],
    ) -> bool {
        if mutated_vids.is_empty() {
            return true;
        }
        let mut patches: Vec<(u32, u32, Vec<SplatGpu>)> = Vec::with_capacity(mutated_vids.len());
        for &vid in mutated_vids {
            let Some(&inst_idx) = self.entity_to_instance.get(&vid) else {
                return false;
            };
            let Some((base_offset, existing_slot_count)) = self.pool.instance_splat_range(inst_idx)
            else {
                return false;
            };
            if existing_slot_count == 0 {
                return false;
            }
            let Some(is_world_live) = self
                .pool
                .instances_cpu
                .get(inst_idx as usize)
                .map(|ins| ins.is_world_space_live())
            else {
                return false;
            };
            let Some(resolved) =
                resolve_entity_destruct_bricks(pw, vid, &mut self.state.assets, false)
            else {
                return false;
            };
            let mut new_splats: Vec<SplatGpu> = Vec::with_capacity(existing_slot_count as usize);
            for &aid in &resolved.brick_asset_ids {
                if let Some(asset) = self.state.assets.get(aid) {
                    new_splats.extend_from_slice(&asset.splats);
                }
            }
            if new_splats.len() > existing_slot_count as usize {
                return false;
            }
            apply_entity_paint_layer_in_place(pw, vid, &mut new_splats, 0);
            if is_world_live && !resolved.model.abs_diff_eq(Mat4::IDENTITY, 1e-5) {
                for s in &mut new_splats {
                    *s = s.transformed(resolved.model);
                }
            }
            new_splats.resize(existing_slot_count as usize, bytemuck::Zeroable::zeroed());
            patches.push((inst_idx, base_offset, new_splats));
        }

        for (inst_idx, base_offset, patched) in patches {
            if self
                .pool
                .patch_instance_splats_in_place(queue, inst_idx, base_offset, &patched)
                .is_err()
            {
                return false;
            }
            let start = base_offset as usize;
            let end = start + patched.len();
            if end <= self.pool_splats_cpu.len() {
                self.pool_splats_cpu[start..end].copy_from_slice(&patched);
            }
        }
        self.chemistry_surface.mark_dirty();
        self.play_world_structure_dirty = true;
        self.play_world_visuals_dirty = true;
        true
    }

    /// Step Play mode's persistent 2.5D chemistry field, upload `Rgba32Float` GPU texture,
    /// apply thermal updrafts to MPM, sync canonical elemental GAS status tags (`State.Burning`,
    /// `State.Wet`, `State.Frozen`, `State.Electrified`), and burn/melt overlapping flammable/ice
    /// `DestructibleVoxelComp` entities (allowing wildfire to collapse wooden bridges!).
    fn step_play_living_world_cpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pw: &mut GameWorld,
        dt: f32,
        sim_time: f32,
    ) -> bool {
        // 0. Step Unified 3D Wind Field CPU mirror + Wind Streaks + Chemistry/Audio coupling BEFORE Chemistry!
        let cam_target = self.state.camera.target;
        let cam_eye = self.state.camera.eye_position();
        let focus_pos = crate::wind_bridge::resolve_wind_focus_pos(pw, cam_target);
        let wind_active = self.step_wind_cpu_for_world(pw, focus_pos, cam_eye, dt);

        let Some(cid) = find_active_chemistry_entity(pw) else {
            self.chemistry_surface.deactivate_and_restore();
            return wind_active;
        };
        let Some(ce) = pw.hecs_entity(cid) else {
            return false;
        };

        let (
            events,
            chem_changed,
            has_visual_channels,
            dirty_tex_flag,
            enabled,
            cell_size,
            origin_xz,
            grid_dims,
        ) = {
            let Ok(mut ef) = pw.ecs.get::<&mut EnvironmentFieldComp>(ce) else {
                return false;
            };
            if !ef.enabled {
                self.chemistry_surface.deactivate_and_restore();
                return false;
            }
            let (evs, changed, has_vis, cell_size, origin_xz, grid_dims) = {
                let grid = ef.ensure_grid();
                let (evs, changed) = if dt > 0.0 {
                    let step_out = step_environment_field(grid, dt);
                    (step_out.events, step_out.changed)
                } else {
                    (Vec::new(), true)
                };
                (
                    evs,
                    changed,
                    grid.has_active_visual_channels(),
                    grid.cell_size(),
                    [grid.origin_x(), grid.origin_z()],
                    [grid.grid_x(), grid.grid_z()],
                )
            };
            if dt > 0.0 && changed {
                ef.dirty_texture = true;
            }
            (
                evs,
                changed,
                has_vis,
                ef.dirty_texture,
                true,
                cell_size,
                origin_xz,
                grid_dims,
            )
        };
        if !enabled {
            return false;
        }

        // 1. Upload Rgba32Float chemistry texture ONLY when first activating or field state changed;
        //    when unchanged with active fire/charge shimmer, only advance `sim_time`!
        if !self.chemistry_surface.is_active() || chem_changed || dirty_tex_flag {
            self.upload_world_chemistry_texture(device, queue, pw, sim_time);
        } else if has_visual_channels {
            self.chemistry_surface.set_sim_time(sim_time);
        }

        if dt <= 0.0 {
            return true;
        }

        // 2. Route thermal updraft events to MPM velocity impulses (capped per tick for stability)
        let mut updrafts_emitted = 0usize;
        for ev in &events {
            if ev.kind == ChemistryEventKind::ThermalUpdraft && updrafts_emitted < 4 {
                let ground_y = find_terrain_at_world_xz(pw, ev.pos_xz[0], ev.pos_xz[1])
                    .and_then(|tid| {
                        let te = pw.hecs_entity(tid)?;
                        let tc = pw.ecs.get::<&TerrainComp>(te).ok()?;
                        let g = pw
                            .ecs
                            .get::<&GlobalTransform>(te)
                            .map(|gt| gt.0)
                            .unwrap_or(Mat4::IDENTITY);
                        Some(tc.sample_world(g, ev.pos_xz[0], ev.pos_xz[1]).pos[1])
                    })
                    .unwrap_or(0.0);
                self.mpm.queue_impulse(
                    [ev.pos_xz[0], ground_y + 0.5, ev.pos_xz[1]],
                    [0.0, (ev.intensity * 5.0).clamp(0.5, 7.5), 0.0],
                    ev.radius.max(1.2),
                );
                updrafts_emitted += 1;
            }
        }

        // 2b. Drive 3D elemental VFX, jagged lightning bolts, steam clouds, flickering firelights & Smolder smoke plumes!
        // Borrow `&EnvironmentFieldGrid` directly without cloning `ef.runtime_grid`!
        if let Ok(ef) = pw.ecs.get::<&EnvironmentFieldComp>(ce) {
            if let Some(ref grid_ref) = ef.runtime_grid {
                self.emit_chemistry_visual_fx(pw, grid_ref, &events, dt);
            }
        }

        // 3. Synchronize elemental exposure GAS status tags on active AbilitySystemComp entities (direct hecs query!)
        if self.project.manifest.conventions.chemistry_auto_gas_tags {
            let asc_positions: Vec<(EntityId, [f32; 2])> = pw
                .ecs
                .query::<(&EntityId, &EffectiveActive, &AbilitySystemComp, &GlobalTransform)>()
                .iter()
                .filter_map(|(_, (id, ea, _, g))| {
                    if !ea.0 {
                        return None;
                    }
                    let pos = g.0.w_axis.truncate();
                    Some((*id, [pos.x, pos.z]))
                })
                .collect();
            if !asc_positions.is_empty() {
                let hints: Vec<(EntityId, engine_chemistry::ChemStatusHint)> = {
                    if let Ok(ef) = pw.ecs.get::<&EnvironmentFieldComp>(ce) {
                        if let Some(ref grid) = ef.runtime_grid {
                            asc_positions
                                .iter()
                                .map(|&(id, xz)| (id, grid.status_hint_at(xz[0], xz[1])))
                                .collect()
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    }
                };
                const TAG_SPECS: [(u8, &str); 4] = [
                    (1 << 0, engine_chemistry::TAG_STATE_BURNING),
                    (1 << 1, engine_chemistry::TAG_STATE_WET),
                    (1 << 2, engine_chemistry::TAG_STATE_FROZEN),
                    (1 << 3, engine_chemistry::TAG_STATE_ELECTRIFIED),
                ];
                for (id, hint) in hints {
                    let mut want_mask = 0u8;
                    if hint.burning >= 0.15 {
                        want_mask |= 1 << 0;
                    }
                    if hint.wet >= 0.35 && hint.frozen < 0.35 {
                        want_mask |= 1 << 1;
                    }
                    if hint.frozen >= 0.35 {
                        want_mask |= 1 << 2;
                    }
                    if hint.electrified >= 0.15 {
                        want_mask |= 1 << 3;
                    }
                    let prev_mask = self.env_status_tags.get(&id).copied().unwrap_or(0);
                    if want_mask == prev_mask {
                        continue;
                    }
                    if let Some(e) = pw.hecs_entity(id) {
                        if let Ok(mut asc) = pw.ecs.get::<&mut AbilitySystemComp>(e) {
                            for &(bit, tag_str) in &TAG_SPECS {
                                let had = (prev_mask & bit) != 0;
                                let want = (want_mask & bit) != 0;
                                if want && !had {
                                    asc.add_loose_tag(&GameplayTag::new(tag_str));
                                } else if !want && had {
                                    asc.remove_loose_tag(&GameplayTag::new(tag_str));
                                }
                            }
                        }
                    }
                    if want_mask == 0 {
                        self.env_status_tags.remove(&id);
                    } else {
                        self.env_status_tags.insert(id, want_mask);
                    }
                }
            }
        }

        // 4. Wildfire / heat <-> flammable & ice `DestructibleVoxelComp` cross-system coupling!
        // Throttled to ~10 Hz (while initialized to 0.10 so tick 0 & fire injection always run immediately).
        self.wildfire_accum_dt += dt;
        if self.wildfire_accum_dt < 0.10 {
            return true;
        }
        let eff_dt = self.wildfire_accum_dt;
        self.wildfire_accum_dt = 0.0;

        let mut voxel_ids: Vec<EntityId> = pw
            .ecs
            .query::<(&EntityId, &EffectiveActive, &DestructibleVoxelComp)>()
            .iter()
            .filter_map(|(_, (id, ea, dv))| (ea.0 && dv.generation < 2).then_some(*id))
            .collect();
        voxel_ids.sort_unstable_by_key(|id| id.0);

        if !voxel_ids.is_empty() && grid_dims[0] >= 2 && grid_dims[1] >= 2 && cell_size > 1e-4 {
            // Collect hot burning cells overlapping each voxel structure's world XZ footprint
            let mut burn_tasks: Vec<(EntityId, Vec<([f32; 2], f32, f32)>)> = Vec::new();
            for &vid in &voxel_ids {
                let Some(ve) = pw.hecs_entity(vid) else {
                    continue;
                };
                let global = pw
                    .ecs
                    .get::<&GlobalTransform>(ve)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                let (lmin, lmax) = match pw.ecs.get::<&DestructibleVoxelComp>(ve) {
                    Ok(dv) => dv.volume_cow().local_bounds(),
                    Err(_) => continue,
                };
                let corners = [
                    Vec3::new(lmin.x, lmin.y, lmin.z),
                    Vec3::new(lmax.x, lmin.y, lmin.z),
                    Vec3::new(lmin.x, lmax.y, lmin.z),
                    Vec3::new(lmax.x, lmax.y, lmin.z),
                    Vec3::new(lmin.x, lmin.y, lmax.z),
                    Vec3::new(lmax.x, lmin.y, lmax.z),
                    Vec3::new(lmin.x, lmax.y, lmax.z),
                    Vec3::new(lmax.x, lmax.y, lmax.z),
                ];
                let mut wmin = Vec3::splat(f32::INFINITY);
                let mut wmax = Vec3::splat(f32::NEG_INFINITY);
                for c in corners {
                    let wc = global.transform_point3(c);
                    wmin = wmin.min(wc);
                    wmax = wmax.max(wc);
                }
                let pad = cell_size * 0.75;
                let max_ix = (grid_dims[0] - 1) as i32;
                let max_iz = (grid_dims[1] - 1) as i32;
                let raw_ix0 = ((wmin.x - pad - origin_xz[0]) / cell_size).floor() as i32;
                let raw_ix1 = ((wmax.x + pad - origin_xz[0]) / cell_size).ceil() as i32;
                let raw_iz0 = ((wmin.z - pad - origin_xz[1]) / cell_size).floor() as i32;
                let raw_iz1 = ((wmax.z + pad - origin_xz[1]) / cell_size).ceil() as i32;
                if raw_ix1 < 0 || raw_ix0 > max_ix || raw_iz1 < 0 || raw_iz0 > max_iz {
                    continue;
                }
                let ix0 = raw_ix0.clamp(0, max_ix) as u32;
                let ix1 = raw_ix1.clamp(0, max_ix) as u32;
                let iz0 = raw_iz0.clamp(0, max_iz) as u32;
                let iz1 = raw_iz1.clamp(0, max_iz) as u32;
                if ix0 > ix1 || iz0 > iz1 {
                    continue;
                }
                let mut hot_spots: Vec<([f32; 2], f32, f32)> = Vec::new();
                if let Ok(ef) = pw.ecs.get::<&EnvironmentFieldComp>(ce) {
                    if let Some(ref grid) = ef.runtime_grid {
                        for iz in iz0..=iz1 {
                            for ix in ix0..=ix1 {
                                if let Some(cell) = grid.cell_at(ix, iz) {
                                    if cell.burn >= 0.25 || cell.temperature >= 180.0 {
                                        let pos = grid.cell_to_world(ix, iz);
                                        hot_spots.push((pos, cell.burn, cell.temperature));
                                    }
                                }
                            }
                        }
                    }
                }
                if !hot_spots.is_empty() {
                    // Prioritize hottest cells first (capped to keep per-tick cost bounded)
                    hot_spots.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    hot_spots.truncate(6);
                    burn_tasks.push((vid, hot_spots));
                }
            }

            let mut any_voxel_changed = false;
            let mut any_mpm_voxel_modified = false;
            let mut mutated_vids: Vec<EntityId> = Vec::new();
            let mut spawned_islands: Vec<PendingDebrisIslandSpawn> = Vec::new();
            let mut secondary_blasts: Vec<Vec3> = Vec::new();

            for (vid, hot_spots) in burn_tasks {
                let Some(ve) = pw.hecs_entity(vid) else {
                    continue;
                };
                let is_mpm_ent = self
                    .mpm_meta
                    .as_ref()
                    .map(|m| m.is_mpm_entity(vid))
                    .unwrap_or(false)
                    || pw.ecs.get::<&MpmBodyComp>(ve).is_ok();
                let global = pw
                    .ecs
                    .get::<&GlobalTransform>(ve)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                if !global.is_finite() || global.determinant().abs() <= 1e-8 {
                    continue;
                }
                let inv = global.inverse();
                let sx = global.x_axis.truncate().length();
                let sy = global.y_axis.truncate().length();
                let sz = global.z_axis.truncate().length();
                let scale_avg = ((sx + sy + sz) / 3.0).max(1e-4);
                let parent_name = pw
                    .ecs
                    .get::<&Name>(ve)
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|_| format!("Voxel_{}", vid.0));
                let parent_material = pw
                    .ecs
                    .get::<&PixelMaterialComp>(ve)
                    .ok()
                    .map(|m| (*m).clone());

                let Ok(mut dv) = pw.ecs.get::<&mut DestructibleVoxelComp>(ve) else {
                    continue;
                };
                let (lmin, lmax) = dv.volume_cow().local_bounds();
                let local_mid_y = 0.5 * (lmin.y + lmax.y);
                let vs = dv.voxel_size;
                let world_high_y = global
                    .transform_point3(Vec3::new(0.0, (lmax.y - vs * 0.5).max(lmin.y), 0.0))
                    .y;
                let world_mid_y = global.transform_point3(Vec3::new(0.0, local_mid_y, 0.0)).y;
                let world_low_y = global
                    .transform_point3(Vec3::new(0.0, (lmin.y + vs * 1.5).min(lmax.y), 0.0))
                    .y;
                let burn_rad_world = (cell_size * 1.15).max(0.65);
                let local_rad = burn_rad_world / scale_avg;
                let splat_scale = dv.splat_scale;
                let outline_group = dv.outline_group_id;
                let generation = dv.generation;

                // Batch ALL overlapping burn/melt spheres into ONE `burn_and_melt_batch` call
                // (runs connected-component flood-fill & fingerprint ONCE instead of up to 36x!).
                let mut spheres: Vec<(Vec3, f32, f32, bool)> =
                    Vec::with_capacity(hot_spots.len() * 3);
                for (pos_xz, burn, temp) in hot_spots {
                    let intensity = (burn.max((temp - 150.0) / 300.0).clamp(0.0, 1.0))
                        * (eff_dt * 12.0).clamp(0.35, 1.5);
                    let allow_melt = temp >= 45.0;
                    for sample_y in [world_high_y, world_mid_y, world_low_y] {
                        let lp = inv.transform_point3(Vec3::new(pos_xz[0], sample_y, pos_xz[1]));
                        spheres.push((lp, local_rad, intensity, allow_melt));
                    }
                }
                let res = dv.burn_and_melt_batch(&spheres);
                if res.removed_count > 0 || !res.detached_islands.is_empty() {
                    any_voxel_changed = true;
                    mutated_vids.push(vid);
                    if is_mpm_ent {
                        any_mpm_voxel_modified = true;
                    }
                    for sec in res.secondary_explosions {
                        secondary_blasts.push(global.transform_point3(Vec3::from(sec)));
                    }
                    for island in res.detached_islands {
                        spawned_islands.push(PendingDebrisIslandSpawn {
                            parent_name: parent_name.clone(),
                            parent_global: global,
                            splat_scale,
                            outline_group,
                            parent_gen: generation,
                            parent_material: parent_material.clone(),
                            island,
                        });
                    }
                }
            }

            let mut spawned_n = Self::spawn_detached_islands_in_play_world(pw, spawned_islands);
            let mut had_secondary_blast = false;
            if !secondary_blasts.is_empty() {
                let seeds: Vec<(Vec3, f32, f32, Option<EntityId>)> = secondary_blasts
                    .into_iter()
                    .take(4)
                    .map(|p| (p, 2.2, 6.0, None))
                    .collect();
                let (sec_rem, sec_isl, _, sec_mpm_mod, fire_ignitions, sec_fx_batch) =
                    self.apply_destruct_blasts_cpu(pw, seeds);
                self.emit_destruct_fx_batch(pw, &sec_fx_batch);
                if sec_rem > 0 {
                    any_voxel_changed = true;
                    had_secondary_blast = true;
                }
                spawned_n += sec_isl;
                any_mpm_voxel_modified |= sec_mpm_mod;
                if !fire_ignitions.is_empty() {
                    if let Ok(mut ef) = pw.ecs.get::<&mut EnvironmentFieldComp>(ce) {
                        let grid = ef.ensure_grid();
                        for (pos_xz, r) in &fire_ignitions {
                            grid.inject(pos_xz[0], pos_xz[1], *r, ElementKind::Fire, 1.0);
                            grid.inject(pos_xz[0], pos_xz[1], *r * 0.85, ElementKind::Oil, 0.5);
                        }
                        ef.dirty_texture = true;
                    }
                    self.upload_world_chemistry_texture(device, queue, pw, sim_time);
                }
            }
            if any_voxel_changed || spawned_n > 0 {
                // Fast path: surgical in-place GPU patch of ONLY mutated destructibles (0 MPM reset, 0 full rebuild!).
                let patched_in_place = spawned_n == 0
                    && !any_mpm_voxel_modified
                    && !had_secondary_blast
                    && !mutated_vids.is_empty()
                    && self.try_patch_destructibles_in_place(queue, pw, &mutated_vids);
                if !patched_in_place {
                    if self.mpm.particle_count() > 0 && spawned_n == 0 && !any_mpm_voxel_modified {
                        if !self.rebuild_mpm_static_tail_gpu(device, queue, pw) {
                            self.rebuild_play_gpu_world(device, queue, pw);
                        }
                    } else {
                        self.rebuild_play_gpu_world(device, queue, pw);
                    }
                }
                // Incrementally rebuild NavGrid spans covering mutated (or all active) destructible voxel structures
                // so wildfire collapse / ice-melt gaps immediately reroute AI NavAgents!
                let mut min_x = f32::INFINITY;
                let mut min_z = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_z = f32::NEG_INFINITY;
                if patched_in_place {
                    for &vid in &mutated_vids {
                        if let Some(ve) = pw.hecs_entity(vid) {
                            if let Ok(g) = pw.ecs.get::<&GlobalTransform>(ve) {
                                let p = g.0.transform_point3(Vec3::ZERO);
                                if p.is_finite() {
                                    min_x = min_x.min(p.x - 4.0);
                                    min_z = min_z.min(p.z - 4.0);
                                    max_x = max_x.max(p.x + 4.0);
                                    max_z = max_z.max(p.z + 4.0);
                                }
                            }
                        }
                    }
                } else {
                    for (_, (ea, _, g)) in pw
                        .ecs
                        .query::<(&EffectiveActive, &DestructibleVoxelComp, &GlobalTransform)>()
                        .iter()
                    {
                        if !ea.0 {
                            continue;
                        }
                        let p = g.0.transform_point3(Vec3::ZERO);
                        if p.is_finite() {
                            min_x = min_x.min(p.x - 4.0);
                            min_z = min_z.min(p.z - 4.0);
                            max_x = max_x.max(p.x + 4.0);
                            max_z = max_z.max(p.z + 4.0);
                        }
                    }
                }
                if min_x.is_finite() && max_x.is_finite() {
                    rebuild_play_nav_region(pw, [min_x, min_z], [max_x, max_z]);
                }
            }
        }

        true
    }

    /// Evaluate CPU animation state (clips, state machine, IK/Aim/Springs, bound/socketed transforms,
    /// O(1) GPU instance updates, MPM kinematic colliders, and AnimNotify routing) for `ticks` fixed steps.
    fn step_animation_ticks_cpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ticks: u32,
        tick_dt: f32,
        sim_time: f32,
    ) -> bool {
        let init_pose = self.pending_anim_init_pose;
        self.pending_anim_init_pose = false;

        let Some(mut pw) = self.play_world.take() else {
            return false;
        };

        let has_any_rig_or_socket = pw
            .ecs
            .query::<(&EffectiveActive, &SkeletonComp)>()
            .iter()
            .any(|(_, (ea, _))| ea.0)
            || pw
                .ecs
                .query::<(&EffectiveActive, &BoneSocketComp)>()
                .iter()
                .any(|(_, (ea, _))| ea.0);
        if !has_any_rig_or_socket {
            let step_total_dt = (ticks as f32) * tick_dt;
            let trails_active = if ticks > 0 || init_pose {
                self.step_play_terrain_trails_cpu(&mut pw, step_total_dt)
            } else {
                false
            };
            let living_active = if ticks > 0 || init_pose {
                self.step_play_living_world_cpu(device, queue, &mut pw, step_total_dt, sim_time)
            } else {
                false
            };
            self.play_world = Some(pw);
            return trails_active || living_active;
        }

        let any_pose_dirty = ticks == 0
            && !init_pose
            && pw
                .ecs
                .query::<(&EffectiveActive, &SkeletonComp)>()
                .iter()
                .any(|(_, (ea, sk))| ea.0 && sk.pose_dirty);

        // Run `ticks` animation steps (or 1 zero-dt pass on Frame-0 init_pose OR high-refresh `on_frame` pose_dirty!)
        let eval_steps = if ticks > 0 {
            ticks
        } else if init_pose || any_pose_dirty {
            1
        } else {
            0
        };
        if eval_steps == 0 {
            self.play_world = Some(pw);
            return false;
        }

        let only_dirty_on_frame = ticks == 0 && !init_pose && any_pose_dirty;
        let step_dt = if ticks > 0 { tick_dt } else { 0.0 };
        let start_anim_t = (sim_time - (eval_steps as f32) * step_dt).max(0.0);
        let mut collected_notifies: Vec<(EntityId, f32, engine_anim::AnimNotifyEvent)> = Vec::new();

        // Evaluate all active SkeletonComp + optional AnimPlayerComp strictly IN-PLACE via `query_mut`
        // (ZERO cloning of SkeletonComp / AnimPlayerComp and ZERO `ecs.insert_one` churn!).
        for step_idx in 0..eval_steps {
            let notify_time = if step_dt > 0.0 {
                start_anim_t + ((step_idx + 1) as f32) * step_dt
            } else {
                sim_time
            };
            let step_notify_start = collected_notifies.len();
            for (_, (eid, ea, global_tr, sk, ap_opt)) in pw.ecs.query_mut::<(
                &EntityId,
                &EffectiveActive,
                &GlobalTransform,
                &mut SkeletonComp,
                Option<&mut AnimPlayerComp>,
            )>() {
                if !ea.0 {
                    continue;
                }
                if only_dirty_on_frame && !sk.pose_dirty {
                    continue;
                }
                let root_world = global_tr.0;
                if let Some(ap) = ap_opt {
                    let out = ap.evaluate_tick(sk, root_world, step_dt);
                    for n in out.fired_notifies {
                        collected_notifies.push((*eid, notify_time, n));
                    }
                } else {
                    // Unified procedural pose pipeline (RestPose -> PoseOverrides -> Squash -> IK -> Aim -> Spring -> Final FK)
                    sk.evaluate_procedural_pose(root_world, step_dt, step_dt > 0.0);
                }
                if sk.skinned && !sk.skin_matrices.is_empty() {
                    self.skinner.update_entity_bones_with_mode(
                        eid.0,
                        &sk.skin_matrices,
                        sk.skin_mode == engine_anim::SkinMode::Dqs,
                    );
                }
            }
            if collected_notifies.len() > step_notify_start + 1 {
                collected_notifies[step_notify_start..].sort_by_key(|(eid, _, _)| eid.0);
            }
        }

        // Synchronize articulated puppet limbs (`bound_entity_name`) & `BoneSocketComp` props -> HierarchyStage!
        let driven_ids = apply_skeleton_attachments(&mut pw, false);
        if !driven_ids.is_empty() {
            self.play_world_visuals_dirty = true;
            self.sync_play_world_instances_dirty(queue, &pw, &driven_ids);
        }

        // Synchronize moving kinematic SDF colliders into GPU MPM solver (with real linear velocity!)
        if self.mpm.particle_count() > 0 {
            let total_dt = (eval_steps as f32 * step_dt).max(1e-4);
            self.sync_mpm_kinematic_colliders(&pw, &driven_ids, if ticks > 0 { total_dt } else { 0.0 });
        }

        // Route fired AnimNotifyEvents into LuauRuntime (GameplayEvent & immediate GameplayCue!)
        // AND auto-inject interactive TerrainTrails contacts on Footstep / Slam notifies!
        let mut cue_merged_out = ScriptStepOutput::default();
        for (eid, notify_time, notify) in collected_notifies {
            let tag_lower = notify.tag.to_ascii_lowercase();
            if self.project.manifest.conventions.anim_notify_auto_terrain_trails
                && (tag_lower.contains("footstep") || tag_lower.contains("slam"))
            {
                if let Some(pos) = pw
                    .hecs_entity(eid)
                    .and_then(|e| pw.ecs.get::<&GlobalTransform>(e).ok().map(|g| g.0))
                    .map(|m| m.transform_point3(Vec3::ZERO))
                {
                    let is_slam = tag_lower.contains("slam");
                    let underwater = sample_first_terrain_underwater(&pw, pos.x, pos.z);
                    if underwater {
                        inject_terrain_trail_into_world(
                            &mut pw,
                            pos.x,
                            pos.z,
                            TrailChannel::Ripple,
                            if is_slam { 0.85 } else { 0.45 },
                            if is_slam { 1.25 } else { 1.0 },
                        );
                    } else if is_slam {
                        inject_terrain_trail_into_world(
                            &mut pw,
                            pos.x,
                            pos.z,
                            TrailChannel::Print,
                            0.85,
                            1.2,
                        );
                        inject_terrain_trail_into_world(
                            &mut pw,
                            pos.x,
                            pos.z,
                            TrailChannel::Press,
                            1.25,
                            1.1,
                        );
                    } else {
                        inject_terrain_trail_into_world(
                            &mut pw,
                            pos.x,
                            pos.z,
                            TrailChannel::Print,
                            0.35,
                            0.9,
                        );
                        inject_terrain_trail_into_world(
                            &mut pw,
                            pos.x,
                            pos.z,
                            TrailChannel::Press,
                            0.55,
                            0.85,
                        );
                    }
                }
            }
            match notify.kind {
                AnimNotifyKind::GameplayEvent | AnimNotifyKind::LuauCallback => {
                    self.scripts.send_gameplay_event(GameplayEvent {
                        tag: GameplayTag::new(&notify.tag),
                        instigator: eid.0,
                        target: eid.0,
                        magnitude: notify.magnitude,
                        payload: notify.payload,
                    });
                }
                AnimNotifyKind::GameplayCue => {
                    let position = pw
                        .hecs_entity(eid)
                        .and_then(|e| pw.ecs.get::<&GlobalTransform>(e).ok().map(|g| g.0))
                        .map(|m| m.transform_point3(Vec3::ZERO).to_array());
                    let cue = GameplayCueEvent {
                        cue_tag: GameplayTag::new(&notify.tag),
                        op: GameplayCueOp::Executed,
                        source_entity: eid.0,
                        target_entity: eid.0,
                        magnitude: notify.magnitude,
                        position,
                        payload: notify.payload,
                    };
                    let _cue_probe_guard = self.publish_probe_snapshot_for_world(&pw);
                    let out = self.scripts.dispatch_gameplay_cue(&mut pw, cue, notify_time);
                    drop(_cue_probe_guard);
                    self.scripts.clear_spring_arm_probe_provider();
                    if !out.contact_actions.is_empty() {
                        let cacts = out.contact_actions.clone();
                        let mut contact_cues = Vec::new();
                        self.apply_script_contact_actions_in_world(
                            &mut pw,
                            notify_time,
                            &cacts,
                            &mut contact_cues,
                        );
                        self.route_contact_gameplay_cues_in_world(
                            &mut pw,
                            notify_time,
                            contact_cues,
                            Some(&mut cue_merged_out.cues),
                        );
                    }
                    let mut rest_out = out;
                    rest_out.contact_actions.clear();
                    cue_merged_out.extend_from(rest_out);
                }
            }
        }

        let step_total_dt = (eval_steps as f32) * step_dt;
        self.step_play_terrain_trails_cpu(&mut pw, step_total_dt);
        self.step_play_living_world_cpu(device, queue, &mut pw, step_total_dt, sim_time);
        self.play_world = Some(pw);
        if !cue_merged_out.impulses.is_empty()
            || !cue_merged_out.cues.is_empty()
            || !cue_merged_out.audio_actions.is_empty()
            || !cue_merged_out.vfx_actions.is_empty()
            || !cue_merged_out.contact_actions.is_empty()
            || !cue_merged_out.dirty_instances.is_empty()
            || cue_merged_out.structure_changed
            || !cue_merged_out.terrain_craters.is_empty()
            || !cue_merged_out.terrain_trails.is_empty()
            || !cue_merged_out.chem_injects.is_empty()
            || !cue_merged_out.destruct_blasts.is_empty()
        {
            self.apply_play_world_script_output(device, queue, &cue_merged_out);
        }
        true
    }

    /// O(1) GPU instance sync from `pw` (zero CPU rebake, zero splat buffer re-upload)
    /// supporting both non-MPM instanced scenes and static/articulated/skinned entities inside MPM worlds.
    pub(crate) fn sync_play_world_instances_o1(&mut self, queue: &wgpu::Queue, pw: &GameWorld) {
        let is_mpm = self.mpm.particle_count() > 0;
        for (&eid, &inst_idx) in &self.entity_to_instance {
            Self::sync_single_play_world_instance_fields(
                queue,
                &self.state.world,
                &self.play_baked_materials,
                pw,
                self.mpm_meta.as_ref(),
                &self.entity_to_material,
                &mut self.pool,
                eid,
                inst_idx,
                is_mpm,
            );
        }
    }

    /// Fine-grained dirty-subtree Play-mode GPU instance sync: expands `dirty_ids` + descendants
    /// and updates ONLY those instance/material slots instead of scanning all 2,000+ entries!
    pub(crate) fn sync_play_world_instances_dirty(
        &mut self,
        queue: &wgpu::Queue,
        pw: &GameWorld,
        dirty_ids: &[EntityId],
    ) {
        if dirty_ids.is_empty() {
            return;
        }
        let is_mpm = self.mpm.particle_count() > 0;
        let expanded = expand_dirty_with_descendants(pw, dirty_ids.iter().copied());
        for eid in expanded {
            let Some(&inst_idx) = self.entity_to_instance.get(&eid) else {
                continue;
            };
            Self::sync_single_play_world_instance_fields(
                queue,
                &self.state.world,
                &self.play_baked_materials,
                pw,
                self.mpm_meta.as_ref(),
                &self.entity_to_material,
                &mut self.pool,
                eid,
                inst_idx,
                is_mpm,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_single_play_world_instance_fields(
        queue: &wgpu::Queue,
        edit_world: &GameWorld,
        play_baked_materials: &HashMap<EntityId, PixelMaterialComp>,
        pw: &GameWorld,
        mpm_meta: Option<&MpmSceneMeta>,
        entity_to_material: &HashMap<EntityId, u32>,
        pool: &mut GpuSplatPool,
        eid: EntityId,
        inst_idx: u32,
        is_mpm: bool,
    ) {
        if is_mpm {
            if mpm_meta.map(|m| m.is_mpm_entity(eid)).unwrap_or(false) {
                return;
            }
            let active = pw.is_effective_active(eid);
            let cur_model = pw
                .hecs_entity(eid)
                .and_then(|e| pw.ecs.get::<&GlobalTransform>(e).ok().map(|g| g.0))
                .unwrap_or(Mat4::IDENTITY);
            let mut new_inst = if mpm_meta.map(|m| m.is_skinned_entity(eid)).unwrap_or(false) {
                GpuInstance::from_transform(eid.0, cur_model, active)
            } else {
                let rest_model = mpm_meta
                    .and_then(|m| m.static_rest_model(eid))
                    .unwrap_or(cur_model);
                if !cur_model.abs_diff_eq(rest_model, 1e-4)
                    && rest_model.determinant().abs() > 1e-8
                {
                    let delta = cur_model * rest_model.inverse();
                    GpuInstance::from_transform(eid.0, delta, active)
                } else {
                    let mut inst = GpuInstance::identity_live(eid.0);
                    if !active {
                        inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                    }
                    inst
                }
            };
            if let Some(cur) = pool.instances_cpu.get(inst_idx as usize) {
                new_inst.entity_id_flags[3] = cur.entity_id_flags[3];
                new_inst.entity_id_flags[2] |=
                    cur.entity_id_flags[2] & PLAY_SYNC_PRESERVED_INSTANCE_FLAGS;
            }
            if let Some(m) = play_material_override(edit_world, play_baked_materials, pw, eid) {
                new_inst = new_inst.with_tint_override(m.color, m.opacity_mult, m.tint_override);
            }
            let changed = pool
                .instances_cpu
                .get(inst_idx as usize)
                .map(|cur| *cur != new_inst)
                .unwrap_or(true);
            if changed {
                pool.update_single_instance(queue, inst_idx, new_inst);
            }
        } else {
            let (mat_id, per_splat_mat) = pool
                .instances_cpu
                .get(inst_idx as usize)
                .map(|cur| {
                    (
                        cur.entity_id_flags[3],
                        (cur.entity_id_flags[2]
                            & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT)
                            != 0,
                    )
                })
                .unwrap_or((entity_to_material.get(&eid).copied().unwrap_or(0), false));
            if let Some(mut new_inst) =
                build_entity_gpu_instance_with_mat(pw, eid, mat_id, per_splat_mat)
            {
                if let Some(cur) = pool.instances_cpu.get(inst_idx as usize) {
                    new_inst.entity_id_flags[2] |=
                        cur.entity_id_flags[2] & ASSET_PRESERVED_INSTANCE_FLAGS;
                }
                let is_external = pw
                    .hecs_entity(eid)
                    .map(|e| pw.ecs.get::<&SplatAssetRefComp>(e).is_ok())
                    .unwrap_or(false);
                if !is_external {
                    if let Some(m) =
                        play_material_override(edit_world, play_baked_materials, pw, eid)
                    {
                        new_inst =
                            new_inst.with_tint_override(m.color, m.opacity_mult, m.tint_override);
                    }
                }
                let changed = pool
                    .instances_cpu
                    .get(inst_idx as usize)
                    .map(|cur| *cur != new_inst)
                    .unwrap_or(true);
                if changed {
                    pool.update_single_instance(queue, inst_idx, new_inst);
                }
            }
        }

        // O(1) GPU material table hot-sync (e.g. Sequencer / Luau live emissive pulses)
        if let Some(inst_cur) = pool.instances_cpu.get(inst_idx as usize) {
            let mat_slot = inst_cur.material_id();
            let is_per_splat =
                (inst_cur.entity_id_flags[2] & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT)
                    != 0;
            if mat_slot > 0 && !is_per_splat {
                if let Some(new_mat) = build_entity_material_gpu(pw, eid) {
                    if pool
                        .materials_cpu
                        .get(mat_slot as usize)
                        .map(|cur| *cur != new_mat)
                        .unwrap_or(false)
                    {
                        pool.update_material_slot(queue, mat_slot, new_mat);
                    }
                }
            }
        }
    }

    /// Push live animated non-MPM SDF entities (weapons, fists, limbs) into `MpmSolver` as moving
    /// kinematic colliders with finite-difference linear velocity so animations physically smash MPM!
    fn sync_mpm_kinematic_colliders(
        &mut self,
        pw: &GameWorld,
        driven_ids: &[EntityId],
        dt: f32,
    ) {
        let mut dyn_cols = Vec::new();
        for &eid in driven_ids {
            if !pw.is_effective_active(eid)
                || self
                    .mpm_meta
                    .as_ref()
                    .map(|m| m.is_mpm_entity(eid))
                    .unwrap_or(false)
            {
                continue;
            }
            let Some(e) = pw.hecs_entity(eid) else {
                continue;
            };
            let Ok(sdf) = pw.ecs.get::<&ProceduralSdfComp>(e) else {
                continue;
            };
            if matches!(sdf.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
                continue;
            }
            let global = pw
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            let pos = global.transform_point3(Vec3::ZERO);
            let vel = if dt > 1e-5 {
                self.prev_kinematic_collider_pos
                    .get(&eid)
                    .map(|&prev| ((pos - prev) / dt).clamp_length_max(12.0))
                    .unwrap_or(Vec3::ZERO)
            } else {
                Vec3::ZERO
            };
            self.prev_kinematic_collider_pos.insert(eid, pos);

            let local_ext = bounds_with_modifiers(&sdf.shape, &sdf.modifiers);
            let c0 = global.x_axis.truncate().abs();
            let c1 = global.y_axis.truncate().abs();
            let c2 = global.z_axis.truncate().abs();
            // World-space conservative rotated AABB half-extents: |col0|*hx + |col1|*hy + |col2|*hz
            let rot_ext = (c0 * local_ext.x + c1 * local_ext.y + c2 * local_ext.z)
                .max(Vec3::splat(0.05));
            let max_scale = global
                .x_axis
                .truncate()
                .length()
                .max(global.y_axis.truncate().length())
                .max(global.z_axis.truncate().length())
                .max(0.05);
            let (shape_id, ext_vec) = match sdf.shape {
                SdfShape::Sphere { radius } if sdf.modifiers.is_empty() => {
                    (1.0f32, [radius * max_scale, 0.0, 0.0])
                }
                _ => (2.0f32, rot_ext.to_array()),
            };
            dyn_cols.push(SdfColliderGpu {
                pos_shape: [pos.x, pos.y, pos.z, shape_id],
                ext_friction: [ext_vec[0], ext_vec[1], ext_vec[2], 0.55],
                vel_pad: [vel.x, vel.y, vel.z, 0.0],
            });
        }
        self.mpm.set_kinematic_colliders(&dyn_cols);
    }

    /// Deterministically scrub an entity's animation pose at exact timestamp `time` (supports both
    /// non-destructive Edit-mode Timeline / CLI `splax anim sample` AND live Play mode), refreshing
    /// bound limbs and GPU-skinned splats immediately without corrupting authoritative Edit state!
    pub fn scrub_entity_animation(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        clip_or_state: Option<&str>,
        time: f32,
    ) -> Result<(), String> {
        let is_playing = self.mode.is_playing();
        if is_playing {
            let mut pw = self
                .play_world
                .take()
                .ok_or_else(|| "No active Play world".to_string())?;
            let res: Result<(bool, Option<Vec<Mat4>>, bool, Vec<EntityId>), String> = (|| {
                let e = pw
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let root_world = pw
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                let mut sk = pw
                    .ecs
                    .get::<&SkeletonComp>(e)
                    .map(|s| (*s).clone())
                    .map_err(|_| format!("Entity {} has no SkeletonComp", entity.0))?;
                let mut ap = pw
                    .ecs
                    .get::<&AnimPlayerComp>(e)
                    .map(|p| (*p).clone())
                    .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
                ap.scrub_to(clip_or_state, time, &mut sk, root_world)?;
                let skin_mats = if sk.skinned && !sk.skin_matrices.is_empty() {
                    Some(sk.skin_matrices.clone())
                } else {
                    None
                };
                let prefer_dqs = sk.skin_mode == engine_anim::SkinMode::Dqs;
                let _ = pw.ecs.insert_one(e, sk);
                let _ = pw.ecs.insert_one(e, ap);
                let driven = apply_skeleton_attachments(&mut pw, false);
                Ok((skin_mats.is_some(), skin_mats, prefer_dqs, driven))
            })();
            match res {
                Ok((is_skinned, skin_mats, prefer_dqs, driven)) => {
                    if let Some(mats) = skin_mats {
                        self.skinner
                            .update_entity_bones_with_mode(entity.0, &mats, prefer_dqs);
                    }
                    if !driven.is_empty() {
                        self.play_world_visuals_dirty = true;
                        self.sync_play_world_instances_dirty(queue, &pw, &driven);
                    }
                    self.play_world = Some(pw);
                    if is_skinned {
                        self.pool.ensure_live_allocated(device, queue);
                        let mut enc =
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("play_scrub_skin_pass"),
                            });
                        if self.pending_rest_to_live_copy {
                            self.encode_rest_to_live_copy(&mut enc);
                            self.pending_rest_to_live_copy = false;
                            self.skinner.mark_dirty();
                        }
                        self.skinner
                            .encode_skin_pass(device, queue, &mut enc, &self.pool);
                        queue.submit(Some(enc.finish()));
                    }
                    Ok(())
                }
                Err(err) => {
                    // Always restore `play_world` on any error!
                    self.play_world = Some(pw);
                    Err(err)
                }
            }
        } else {
            // Non-destructive Edit-mode Timeline scrub preview: evaluate onto a transient clone so
            // authoritative `self.state.world` Transforms, SkeletonComp, and AnimPlayerComp are NEVER mutated!
            let mut preview_world = self.state.world.clone_snapshot();
            let e = preview_world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let root_world = preview_world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            let mut sk = preview_world
                .ecs
                .get::<&SkeletonComp>(e)
                .map(|s| (*s).clone())
                .map_err(|_| format!("Entity {} has no SkeletonComp", entity.0))?;
            let mut ap = preview_world
                .ecs
                .get::<&AnimPlayerComp>(e)
                .map(|p| (*p).clone())
                .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
            ap.scrub_to(clip_or_state, time, &mut sk, root_world)?;
            let is_skinned = sk.skinned && !sk.skin_matrices.is_empty();
            let had_edit_preview = self.edit_anim_preview_active;
            // Clear prior entity's Edit scrub preview state so switching between articulated puppets
            // and GPU-skinned sculptures never leaves stale bone gizmos or deformed live splats behind!
            self.edit_anim_preview_bones.clear();
            self.skinner.reset_bones_to_identity();
            if is_skinned {
                self.skinner.update_entity_bones_with_mode(
                    entity.0,
                    &sk.skin_matrices,
                    sk.skin_mode == engine_anim::SkinMode::Dqs,
                );
                self.pool.set_use_live(true);
            } else {
                self.pool.set_use_live(false);
            }
            let preview_world_bones = sk.world_bones.clone();
            let _ = preview_world.ecs.insert_one(e, sk);
            let _ = preview_world.ecs.insert_one(e, ap);
            let driven = apply_skeleton_attachments(&mut preview_world, false);
            self.edit_anim_preview_active = true;
            self.edit_anim_preview_bones
                .insert(entity, preview_world_bones);
            if !driven.is_empty() || had_edit_preview {
                self.sync_play_world_instances_o1(queue, &preview_world);
            }
            if is_skinned {
                self.pool.ensure_live_allocated(device, queue);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("edit_scrub_skin_pass"),
                });
                self.encode_rest_to_live_copy(&mut enc);
                self.pending_rest_to_live_copy = false;
                self.skinner.mark_dirty();
                self.skinner
                    .encode_skin_pass(device, queue, &mut enc, &self.pool);
                queue.submit(Some(enc.finish()));
            }
            Ok(())
        }
    }

    fn flush_pending_rest_to_live_copy(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.pending_rest_to_live_copy {
            self.pool.ensure_live_allocated(device, queue);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("flush_rest_to_live_copy"),
            });
            self.encode_rest_to_live_copy(&mut enc);
            queue.submit(Some(enc.finish()));
            self.pending_rest_to_live_copy = false;
            self.skinner.mark_dirty();
            self.terrain_trails.mark_dirty();
            self.chemistry_surface.mark_dirty();
            if self.mode.is_playing() && self.mpm.particle_count() > 0 {
                self.pending_mpm_live_sync = true;
            }
        }
    }

    pub fn flush_pending_gpu_state(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let eff_settings = self.effective_render_settings();
        self.sync_dir_cookie_texture(device, queue, &eff_settings);
        self.sync_external_cube_lut_from_settings(queue, &eff_settings);
        if !self.state.dirty.is_empty()
            || !self.state.pending_runtime_hooks.is_empty()
            || self.pending_mpm_rest_instance_restore
        {
            self.run_sync_stages_from_flush(device, queue);
        }
        self.promote_pending_step_ticks();

        let has_mpm = self.mode.is_playing() && self.mpm.particle_count() > 0;
        let lockstep_ticks = if self.mode.is_playing() {
            self.pending_script_ticks
                .max(self.pending_anim_ticks)
                .max(if has_mpm { self.pending_sim_ticks } else { 0 })
        } else {
            0
        };

        if self.pending_mpm_reset {
            self.mpm.reset_to_rest(queue);
            self.pending_mpm_reset = false;
        }
        self.flush_pending_rest_to_live_copy(device, queue);
        let mut live_copied_needs_mpm_sync = std::mem::take(&mut self.pending_mpm_live_sync) && has_mpm;

        if lockstep_ticks > 1 {
            // Deterministic tick-by-tick lockstep (`ScriptAndGas -> Animation -> Physics`) for multi-frame `step_sim`!
            let tick_dt = self.pending_sim_dt;
            let debug_mode = self.state.settings.debug_view as u32;
            let start_t_f64 =
                (self.clock.sim_time_f64 - (lockstep_ticks as f64) * (tick_dt as f64)).max(0.0);
            let start_t = start_t_f64 as f32;
            let mut rem_script = self.pending_script_ticks;
            let mut rem_anim = self.pending_anim_ticks;
            let mut rem_sim = self.pending_sim_ticks;
            self.pending_script_ticks = 0;
            self.pending_anim_ticks = 0;
            self.pending_sim_ticks = 0;
            self.pending_vfx_ticks = 0;
            self.pending_cinematics_ticks = 0;
            self.pending_manual_step_ticks = 0;
            self.pending_dropped_backlog = false;

            let mut any_script = false;
            let mut any_anim = false;
            let mut any_phys = false;

            for t in 0..lockstep_ticks {
                let step_end_f64 = start_t_f64 + ((t + 1) as f64) * (tick_dt as f64);
                let step_time = step_end_f64 as f32;
                if rem_script > 0 {
                    rem_script -= 1;
                    let eff_cam = self.play_camera();
                    if let Some((amp, mut rem, dur, freq)) = self.camera_shake {
                        rem -= tick_dt;
                        self.camera_shake = if rem > 1e-4 {
                            Some((amp, rem, dur, freq))
                        } else {
                            None
                        };
                    }
                    if let Some(mut pw) = self.play_world.take() {
                        let has_script_or_gas = pw
                            .ecs
                            .query::<&engine_ecs::components::ScriptComp>()
                            .iter()
                            .next()
                            .is_some()
                            || pw.ecs.query::<&AbilitySystemComp>().iter().next().is_some()
                            || !self.project.manifest.scripts.autoloads.is_empty()
                            || self.scripts.running_task_count() > 0
                            || !self.pending_clicked_ui_nodes.is_empty();
                        let has_ui_canvas = pw
                            .ecs
                            .query::<&engine_ui::UiCanvasComp>()
                            .iter()
                            .next()
                            .is_some();
                        let mut out = ScriptStepOutput::default();
                        if has_ui_canvas {
                            self.poll_ui_mouse_clicks_in_world(&mut pw, &eff_cam, step_time, &mut out);
                        }
                        let t_in = engine_core::time::Instant::now();
                        self.advance_enhanced_input_tick(tick_dt);
                        self.profiler
                            .record_scope_us("Input", "input", t_in.elapsed().as_micros() as u64);
                        let run_scripts = has_script_or_gas
                            || !self.pending_clicked_ui_nodes.is_empty()
                            || !self.contacts.pending_script_events.is_empty();
                        if run_scripts {
                            sync_luau_audio_telemetry(&self.audio, &mut self.scripts);
                            let _probe_guard = self.publish_probe_snapshot_for_world(&pw);
                            self.push_script_runtime_snapshot_for_phase(&eff_cam, false, None);
                            self.drain_pending_contact_script_events();
                            let t_sc = engine_core::time::Instant::now();
                            let tick_out = self.scripts.step_tick(
                                &mut pw,
                                tick_dt,
                                step_time,
                                &self.input.pressed,
                                &self.input.just_pressed,
                            );
                            drop(_probe_guard);
                            self.scripts.clear_spring_arm_probe_provider();
                            self.profiler
                                .record_scope_us("ScriptAndGas", "script", t_sc.elapsed().as_micros() as u64);
                            if tick_out.structure_changed || !tick_out.dirty_instances.is_empty() {
                                self.play_spatial_cache_dirty = true;
                            }
                            if !tick_out.chem_injects.is_empty()
                                || !tick_out.destruct_blasts.is_empty()
                                || !tick_out.terrain_craters.is_empty()
                            {
                                self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
                            }
                            out.extend_from(tick_out);
                        }
                        if !out.input_actions.is_empty() {
                            let iacts = std::mem::take(&mut out.input_actions);
                            self.apply_script_input_actions(&iacts);
                        }
                        if !out.debug_actions.is_empty() {
                            let dacts = std::mem::take(&mut out.debug_actions);
                            self.apply_script_debug_actions(&dacts);
                        }
                        if !out.vfx_actions.is_empty() {
                            let vacts = std::mem::take(&mut out.vfx_actions);
                            self.apply_script_vfx_actions_in_world(&mut pw, &vacts);
                        }
                        if !out.contact_actions.is_empty() {
                            let cacts = std::mem::take(&mut out.contact_actions);
                            let mut contact_cues = Vec::new();
                            self.apply_script_contact_actions_in_world(
                                &mut pw,
                                step_time,
                                &cacts,
                                &mut contact_cues,
                            );
                            self.route_contact_gameplay_cues_in_world(
                                &mut pw,
                                step_time,
                                contact_cues,
                                Some(&mut out.cues),
                            );
                        }
                        if !out.wind_actions.is_empty() {
                            let wacts = std::mem::take(&mut out.wind_actions);
                            self.apply_script_wind_actions(&wacts);
                        }
                        if !out.water_actions.is_empty() {
                            let wa = std::mem::take(&mut out.water_actions);
                            for act in wa {
                                match act {
                                    crate::script_shim::ScriptWaterAction::InjectWave {
                                        x,
                                        z,
                                        radius,
                                        amplitude,
                                        dir_xz,
                                    } => self.inject_water_wave(x, z, radius, amplitude, dir_xz),
                                }
                            }
                        }
                        if let Some(locked) = out.cursor_locked.take() {
                            self.input.cursor_lock_requested = locked;
                        }
                        if let Some(armed) = out.cursor_relock_on_next_click.take() {
                            self.input.cursor_relock_on_next_click = armed;
                        }
                        if !out.camera_actions.is_empty() || !out.sequence_actions.is_empty() {
                            let cacts = std::mem::take(&mut out.camera_actions);
                            let sacts = std::mem::take(&mut out.sequence_actions);
                            self.play_world = Some(pw);
                            self.apply_script_camera_actions(&cacts);
                            self.apply_script_cinematics_actions(&cacts, &sacts);
                            pw = self.play_world.take().expect("play_world restored");
                        }
                        let t_gp = engine_core::time::Instant::now();
                        let mut landing_contacts = Vec::new();
                        let (gp_moved, trigger_events) = step_play_gameplay_tick(
                            &mut pw,
                            &self.input,
                            &mut self.enhanced_input,
                            &self.project.manifest.input_actions,
                            &self.project.manifest.conventions,
                            &eff_cam,
                            self.move_basis_yaw_override,
                            &mut self.char_move_holds,
                            tick_dt,
                            &mut out,
                            &mut landing_contacts,
                        );
                        if gp_moved {
                            self.play_spatial_cache_dirty = true;
                        }
                        if !trigger_events.is_empty() {
                            let _trig_guard = self.publish_probe_snapshot_for_world(&pw);
                            let trig_out = self.scripts.dispatch_trigger_events(
                                &mut pw,
                                &trigger_events,
                                tick_dt,
                                step_time,
                                &self.input.pressed,
                                &self.input.just_pressed,
                            );
                            drop(_trig_guard);
                            self.scripts.clear_spring_arm_probe_provider();
                            if trig_out.structure_changed || !trig_out.dirty_instances.is_empty() {
                                self.play_spatial_cache_dirty = true;
                            }
                            if !trig_out.chem_injects.is_empty()
                                || !trig_out.destruct_blasts.is_empty()
                                || !trig_out.terrain_craters.is_empty()
                            {
                                self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
                            }
                            out.extend_from(trig_out);
                        }
                        self.profiler
                            .record_scope_us("Gameplay", "gameplay", t_gp.elapsed().as_micros() as u64);
                        self.step_play_water_ecosystem(&mut pw, &eff_cam, tick_dt, step_time);
                        engine_ecs::plugin::NativeExtensionHost::tick_all(
                            &mut self.native_plugins,
                            tick_dt,
                            true,
                        );
                        for (topic, payload) in
                            engine_ecs::plugin::NativeExtensionHost::drain_emitted_bus_events(
                                &mut self.native_plugins,
                            )
                        {
                            log::debug!("[native-plugin bus] {topic}: {payload}");
                        }
                        let mut lockstep_contact_cues = Vec::new();
                        for ev in landing_contacts {
                            let _ = self.dispatch_contact_event_in_world(
                                &mut pw,
                                step_time,
                                ev,
                                0,
                                &mut lockstep_contact_cues,
                            );
                        }
                        if !out.contact_actions.is_empty() {
                            let cacts = std::mem::take(&mut out.contact_actions);
                            self.apply_script_contact_actions_in_world(
                                &mut pw,
                                step_time,
                                &cacts,
                                &mut lockstep_contact_cues,
                            );
                        }
                        self.route_contact_gameplay_cues_in_world(
                            &mut pw,
                            step_time,
                            lockstep_contact_cues,
                            Some(&mut out.cues),
                        );
                        if !out.audio_actions.is_empty() {
                            let actions = std::mem::take(&mut out.audio_actions);
                            apply_script_audio_actions(
                                &pw,
                                &mut self.audio,
                                &actions,
                                &mut self.script_playing_id_map,
                            );
                        }
                        if !out.cues.is_empty() {
                            for cue in &out.cues {
                                dispatch_gameplay_cue_audio(
                                    &pw,
                                    &mut self.audio,
                                    cue,
                                    &self.project.manifest.audio.cue_routing,
                                );
                            }
                            out.cues.clear();
                        }
                        step_play_audio_tick(&mut pw, &mut self.audio, &eff_cam, tick_dt);
                        self.late_frame_mouse_delta[0] += self.input.mouse_delta[0];
                        self.late_frame_mouse_delta[1] += self.input.mouse_delta[1];
                        self.late_frame_mouse_wheel += self.input.mouse_wheel;
                        self.input.clear_edge_triggers();
                        self.enhanced_input.clear_edge_triggers();
                        self.play_world = Some(pw);
                        if !out.vfx_actions.is_empty() {
                            let vacts = std::mem::take(&mut out.vfx_actions);
                            self.apply_script_vfx_actions(&vacts);
                        }
                        if !out.wind_actions.is_empty() {
                            let wacts = std::mem::take(&mut out.wind_actions);
                            self.apply_script_wind_actions(&wacts);
                        }
                        if !out.water_actions.is_empty() {
                            let wa = std::mem::take(&mut out.water_actions);
                            for act in wa {
                                match act {
                                    crate::script_shim::ScriptWaterAction::InjectWave {
                                        x,
                                        z,
                                        radius,
                                        amplitude,
                                        dir_xz,
                                    } => self.inject_water_wave(x, z, radius, amplitude, dir_xz),
                                }
                            }
                        }
                        self.apply_play_world_script_output(device, queue, &out);
                        any_script = true;
                    }
                }
                if rem_anim > 0 {
                    rem_anim -= 1;
                    if self.step_animation_ticks_cpu(device, queue, 1, tick_dt, step_time) {
                        any_anim = true;
                    }
                }
                // Schedule order: Animation -> LateFrame (post-KCC/Anim cameras) -> Sequencer -> CameraBrain -> VfxRuntime -> Render!
                if self.mode.is_playing() {
                    self.run_late_frame_scripts(device, queue, tick_dt);
                    self.step_sequencers_and_camera_brain_for_tick(device, queue, tick_dt, step_end_f64);
                    self.step_vfx_and_upload_overlay(device, queue, tick_dt);
                }
                if rem_sim > 0 {
                    rem_sim -= 1;
                    if self.mode.is_playing() && self.mpm.particle_count() > 0 {
                        self.pool.ensure_live_allocated(device, queue);
                        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("mpm_lockstep_tick"),
                        });
                        if self.pending_rest_to_live_copy {
                            self.encode_rest_to_live_copy(&mut enc);
                            self.pending_rest_to_live_copy = false;
                            self.skinner.mark_dirty();
                            self.terrain_trails.mark_dirty();
                            self.chemistry_surface.mark_dirty();
                        }
                        self.encode_wind_gpu_step(device, queue, &mut enc, tick_dt);
                        self.mpm.encode_step(
                            device,
                            queue,
                            &mut enc,
                            &self.pool,
                            1,
                            tick_dt,
                            start_t + (t as f32) * tick_dt,
                            debug_mode,
                        );
                        queue.submit(Some(enc.finish()));
                        any_phys = true;
                        live_copied_needs_mpm_sync = false;
                    } else if self.mode.is_playing() && self.wind_state.config.enabled {
                        self.pool.ensure_live_allocated(device, queue);
                        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("wind_lockstep_tick"),
                        });
                        self.encode_wind_gpu_step(device, queue, &mut enc, tick_dt);
                        self.encode_wind_foliage_pass(device, queue, &mut enc, tick_dt);
                        queue.submit(Some(enc.finish()));
                        any_anim = true;
                    }
                }
            }
            if self.mode.is_playing() {
                self.reconcile_camera_subframe_tail();
            }
            let cur_has_mpm = self.mode.is_playing() && self.mpm.particle_count() > 0;
            let has_play_paint =
                self.contacts.play_paint_dirty || self.play_paint_gpu.has_patches();
            if self.pending_base_motion_delta_clear
                || self.pending_rest_to_live_copy
                || self.skinner.has_skinned_splats()
                || self.terrain_trails.has_terrain_splats()
                || self.chemistry_surface.needs_pass()
                || self.gpu_wind_foliage.needs_pass()
                || self.gpu_semantic_motion.needs_dispatch()
                || has_play_paint
                || live_copied_needs_mpm_sync
            {
                let was_live_alloc = self.pool.is_live_allocated();
                self.pool.ensure_live_allocated(device, queue);
                if !was_live_alloc && self.pool.is_live_allocated() {
                    self.pending_base_motion_delta_clear = true;
                }
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("skin_trails_lockstep_final"),
                });
                if self.pending_base_motion_delta_clear {
                    self.pool.encode_clear_base_motion_deltas(&mut enc);
                    self.pending_base_motion_delta_clear = false;
                }
                let mut rest_copied = false;
                if self.pending_rest_to_live_copy {
                    self.encode_rest_to_live_copy(&mut enc);
                    self.pending_rest_to_live_copy = false;
                    self.skinner.mark_dirty();
                    self.terrain_trails.mark_dirty();
                    self.chemistry_surface.mark_dirty();
                    live_copied_needs_mpm_sync = cur_has_mpm;
                    rest_copied = true;
                }
                if live_copied_needs_mpm_sync && cur_has_mpm {
                    // 0-tick MPM sync (`cs_sync_splats` only) preserves live MPM particle positions after rest->live copy!
                    self.mpm.encode_step(
                        device,
                        queue,
                        &mut enc,
                        &self.pool,
                        0,
                        tick_dt,
                        self.clock.sim_time,
                        debug_mode,
                    );
                }
                let skinned = self
                    .skinner
                    .encode_skin_pass(device, queue, &mut enc, &self.pool);
                if skinned {
                    any_anim = true;
                }
                let trails_ran = self
                    .terrain_trails
                    .encode_pass(device, queue, &mut enc, &self.pool);
                if trails_ran {
                    any_anim = true;
                }
                let mut chem_ran = false;
                if self.chemistry_surface.needs_pass() {
                    self.chemistry_surface.encode_pass(
                        device,
                        queue,
                        &mut enc,
                        &self.pool,
                        trails_ran,
                    );
                    chem_ran = true;
                    any_anim = true;
                }
                let foliage_ran = self.encode_wind_foliage_pass(device, queue, &mut enc, tick_dt);
                if foliage_ran {
                    any_anim = true;
                }
                let sem_ran = self.encode_semantic_motion_pass(
                    device,
                    queue,
                    &mut enc,
                    tick_dt,
                    self.clock.sim_time as f32,
                );
                if sem_ran {
                    any_anim = true;
                }
                let force_paint_replay =
                    rest_copied || skinned || trails_ran || chem_ran || foliage_ran || sem_ran;
                if self.encode_play_paint_pass(device, queue, &mut enc, force_paint_replay) {
                    any_anim = true;
                }
                queue.submit(Some(enc.finish()));
            }
            if any_script {
                self.schedule.metrics.script_gas_runs =
                    self.schedule.metrics.script_gas_runs.saturating_add(1);
            }
            if any_anim {
                self.schedule.metrics.animation_runs =
                    self.schedule.metrics.animation_runs.saturating_add(1);
            }
            if any_phys {
                self.schedule.metrics.physics_runs =
                    self.schedule.metrics.physics_runs.saturating_add(1);
            }
            if any_phys
                || self.skinner.has_skinned_splats()
                || self.terrain_trails.has_terrain_splats()
                || self.chemistry_surface.needs_pass()
                || self.gpu_wind_foliage.needs_pass()
            {
                #[cfg(not(target_arch = "wasm32"))]
                device.poll(wgpu::Maintain::Wait);
            }
            self.pending_late_frame_dt = None;
            return;
        }

        let single_tick_ran = self.run_script_and_gas_ticks(device, queue);
        if single_tick_ran {
            self.schedule.metrics.script_gas_runs =
                self.schedule.metrics.script_gas_runs.saturating_add(1);
        }
        // Stage 3a (CPU Animation) BEFORE Stage 3b (Cinematics/LateFrame/VFX/Overlay pool growth) BEFORE Stage 3c (GPU Deformation)!
        let anim_cpu_ran = self.step_animation_cpu_stage(device, queue);
        if self.mode.is_playing() && single_tick_ran && self.pending_vfx_ticks == 0 {
            self.pending_vfx_ticks = 1;
        }
        self.run_cinematics_and_vfx_stage(device, queue);
        {
            let had_rest_copy = self.pending_rest_to_live_copy;
            let mut anim_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("anim_flush_pass"),
            });
            let anim_gpu_ran = self.encode_gpu_deformation_stage(device, queue, &mut anim_enc);
            if anim_gpu_ran {
                queue.submit(Some(anim_enc.finish()));
            }
            if anim_cpu_ran || anim_gpu_ran {
                self.schedule.metrics.animation_runs =
                    self.schedule.metrics.animation_runs.saturating_add(1);
            }
            if had_rest_copy && !self.pending_rest_to_live_copy {
                live_copied_needs_mpm_sync |=
                    self.mode.is_playing() && self.mpm.particle_count() > 0;
            }
        }
        if self.pending_rest_to_live_copy {
            self.pool.ensure_live_allocated(device, queue);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("flush_rest_to_live_tail"),
            });
            self.encode_rest_to_live_copy(&mut enc);
            self.pending_rest_to_live_copy = false;
            self.skinner.mark_dirty();
            self.terrain_trails.mark_dirty();
            self.chemistry_surface.mark_dirty();
            self.skinner
                .encode_skin_pass(device, queue, &mut enc, &self.pool);
            let trails_ran = self
                .terrain_trails
                .encode_pass(device, queue, &mut enc, &self.pool);
            self.chemistry_surface
                .encode_pass(device, queue, &mut enc, &self.pool, trails_ran);
            self.encode_wind_foliage_pass(device, queue, &mut enc, self.pending_sim_dt);
            self.encode_semantic_motion_pass(
                device,
                queue,
                &mut enc,
                self.pending_sim_dt,
                self.clock.sim_time as f32,
            );
            queue.submit(Some(enc.finish()));
            live_copied_needs_mpm_sync = self.mode.is_playing() && self.mpm.particle_count() > 0;
        }
        let cur_has_mpm = self.mode.is_playing() && self.mpm.particle_count() > 0;
        if cur_has_mpm && (self.pending_sim_ticks > 0 || live_copied_needs_mpm_sync) {
            let ticks = self.pending_sim_ticks;
            self.pending_sim_ticks = 0;
            let tick_dt = self.pending_sim_dt;
            let debug_mode = self.state.settings.debug_view as u32;
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mpm_flush_step_tick"),
            });
            self.mpm.encode_step(
                device,
                queue,
                &mut enc,
                &self.pool,
                ticks,
                tick_dt,
                self.clock.sim_time,
                debug_mode,
            );
            queue.submit(Some(enc.finish()));
            self.pool.mark_dynamic_shadow_dirty();
            if ticks > 0 {
                self.schedule.metrics.physics_runs =
                    self.schedule.metrics.physics_runs.saturating_add(1);
            }
            #[cfg(not(target_arch = "wasm32"))]
            device.poll(wgpu::Maintain::Wait);
        } else {
            self.pending_sim_ticks = 0;
        }
    }

    fn run_sync_stages_from_flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let _ = self.run_sync_schedule(device, queue, None);
    }

    /// Stage 6 (`PhysicsStage`): encode rest->live copy & unified WGSL MPM substeps.
    pub(crate) fn encode_physics_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        self.promote_pending_step_ticks();
        if self.pending_mpm_reset {
            self.mpm.reset_to_rest(queue);
            self.pending_mpm_reset = false;
        }

        if self.mode.is_playing() && self.mpm.particle_count() > 0 {
            self.pool.ensure_live_allocated(device, queue);
            let ticks = self.pending_sim_ticks;
            self.pending_sim_ticks = 0;
            let tick_dt = self.pending_sim_dt;
            let debug_mode = self.state.settings.debug_view as u32;

            // Single-encoder multi-tick MPM: encode all `ticks` substeps directly into the shared
            // frame `encoder` (ZERO mid-frame `CommandEncoder` creation or extra `queue.submit()`!).
            if self.pending_rest_to_live_copy {
                self.encode_rest_to_live_copy(encoder);
                self.pending_rest_to_live_copy = false;
            }
            self.mpm.encode_step(
                device,
                queue,
                encoder,
                &self.pool,
                ticks,
                tick_dt,
                self.clock.sim_time,
                debug_mode,
            );
            if ticks > 0 {
                self.pool.mark_dynamic_shadow_dirty();
            }
            return ticks > 0;
        }

        self.pending_sim_ticks = 0;
        if self.pending_rest_to_live_copy {
            self.pool.ensure_live_allocated(device, queue);
            self.encode_rest_to_live_copy(encoder);
            self.pending_rest_to_live_copy = false;
        }
        false
    }

    /// Collect live Point/Spot/Rect/Sky/Directional lighting + scene AABB and upload into `SplatRenderer`.
    pub(crate) fn sync_scene_lighting(&mut self, eff_settings: &RenderSettings) {
        let _ = self.sync_scene_lighting_inner(eff_settings);
    }

    /// Shared scene lighting/volume sync returning the resolved directional light cookie URI so
    /// `encode_render_stage` avoids a redundant second `DirectionalLightComp` scan!
    fn sync_scene_lighting_inner(&mut self, eff_settings: &RenderSettings) -> String {
        let (bmin, bmax) = self.cached_scene_world_bounds();
        let mut input = collect_scene_lighting_input(self.active_world(), bmin, bmax, eff_settings);
        let dir_cookie_uri = input.dir_cookie_uri.clone();
        let elapsed = if self.mode.is_playing() {
            self.clock.sim_time as f32
        } else {
            self.elapsed_anim
        };
        input.sim_time = elapsed;
        if self.mode.is_playing() {
            self.living_fx.append_lights(&mut input, elapsed);
        }
        self.renderer.set_scene_lighting(input);
        let mut vol_input = if let Some(ref pw) = self.play_world {
            crate::volume_sync::collect_scene_volumes(
                pw,
                &mut self.state.assets,
                elapsed,
                eff_settings.volume.use_mip1,
            )
        } else {
            crate::volume_sync::collect_scene_volumes(
                &self.state.world,
                &mut self.state.assets,
                elapsed,
                eff_settings.volume.use_mip1,
            )
        };
        if self.mode.is_playing() {
            self.living_fx.append_volumes(&mut vol_input);
        }
        self.renderer.set_scene_volumes(vol_input);
        dir_cookie_uri
    }

    /// Synchronize the configured Fab/UE5 `.exr`/`.hdr`/`.png` FFT Convolution Bloom kernel asset
    /// into `self.renderer` whenever `settings.post.bloom_kernel_asset` changes.
    pub fn sync_bloom_kernel(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: &RenderSettings,
    ) {
        let raw_uri = settings.post.bloom_kernel_asset.trim();
        let target_uri = if raw_uri.is_empty() {
            engine_render_config::render_settings::DEFAULT_BLOOM_KERNEL_ASSET
        } else {
            raw_uri
        };
        if target_uri == self.loaded_bloom_kernel_uri {
            return;
        }

        let decoded = self
            .project
            .vfs
            .read_res_bytes(target_uri)
            .and_then(|bytes| {
                engine_render::bloom_kernel::decode_bloom_kernel_bytes(&bytes, target_uri)
            })
            .or_else(|vfs_err| {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let p = Path::new(target_uri);
                    if p.is_file() {
                        return engine_render::bloom_kernel::load_bloom_kernel_from_path(p);
                    }
                    if let Some(rel) = target_uri.strip_prefix("res://") {
                        let rel_path = Path::new(rel);
                        if rel_path.is_file() {
                            return engine_render::bloom_kernel::load_bloom_kernel_from_path(
                                rel_path,
                            );
                        }
                    }
                }
                if let Some(kind) =
                    engine_render::bloom_kernel::BuiltinKernelKind::from_uri(target_uri)
                {
                    return Ok(engine_render::bloom_kernel::resolve_builtin_kernel(kind));
                }
                Err(vfs_err)
            });

        let kernel = match decoded {
            Ok(k) => k,
            Err(err) => {
                log::warn!(
                    "Failed to load bloom kernel '{target_uri}': {err}; falling back to default optical_airy.exr"
                );
                engine_render::bloom_kernel::default_embedded_kernel()
            }
        };
        self.renderer.set_bloom_kernel(device, queue, &kernel);
        self.loaded_bloom_kernel_uri = target_uri.to_string();
    }

    /// Resolve the configured Directional Light Cookie URI (`dyn://<slot>`, `res://...`, or path)
    /// into `DynamicTexturePool` and inform `SplatRenderer`.
    pub fn sync_dir_cookie_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: &RenderSettings,
    ) {
        let override_uri = engine_scene::scene_doc::resolve_active_directional_light_with_id(
            self.active_world(),
        )
        .map(|(_, _, dl)| dl.cookie_uri.trim().to_string())
        .filter(|s| !s.is_empty());
        let raw_uri = override_uri
            .unwrap_or_else(|| settings.lighting.dir_cookie_uri.trim().to_string());
        self.sync_dir_cookie_uri(device, queue, &raw_uri);
    }

    fn sync_dir_cookie_uri(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw_uri: &str,
    ) {
        let raw_uri = raw_uri.trim();
        if raw_uri == self.loaded_dir_cookie_uri {
            return;
        }
        if raw_uri.is_empty() {
            self.renderer.set_dir_cookie_slot(None);
            self.loaded_dir_cookie_uri.clear();
            return;
        }
        if let Some(dyn_slot) = raw_uri.strip_prefix("dyn://") {
            self.renderer
                .set_dir_cookie_slot(Some(dyn_slot.trim().to_string()));
            self.loaded_dir_cookie_uri = raw_uri.to_string();
            return;
        }
        if !raw_uri.contains('/') && !raw_uri.contains('\\') && !raw_uri.contains('.') {
            self.renderer.set_dir_cookie_slot(Some(raw_uri.to_string()));
            self.loaded_dir_cookie_uri = raw_uri.to_string();
            return;
        }
        let slot_name = "__dir_cookie";
        match self.state.assets.read_raw_uri_bytes(raw_uri).and_then(|bytes| {
            self.renderer
                .dynamic_textures_mut()
                .load_image_bytes(device, queue, slot_name, &bytes, false)
        }) {
            Ok(_) => {
                self.renderer
                    .set_dir_cookie_slot(Some(slot_name.to_string()));
                self.loaded_dir_cookie_uri = raw_uri.to_string();
            }
            Err(err) => {
                log::warn!("Failed to load directional light cookie '{raw_uri}': {err}");
                self.renderer.set_dir_cookie_slot(None);
                self.loaded_dir_cookie_uri = raw_uri.to_string();
            }
        }
    }

    /// Sync `VideoSourceComp` and offscreen RTT `UiCanvasComp` batches to `SplatRenderer`.
    pub fn sync_dynamic_surfaces_and_videos(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
        advance_time: bool,
    ) {
        if let Some(ref mut pw) = self.play_world {
            crate::video_bridge::sync_dynamic_textures_and_videos(
                pw,
                &self.state.assets,
                device,
                queue,
                &mut self.renderer,
                &mut self.video_cache,
                dt,
                advance_time,
            );
        } else {
            crate::video_bridge::sync_dynamic_textures_and_videos(
                &mut self.state.world,
                &self.state.assets,
                device,
                queue,
                &mut self.renderer,
                &mut self.video_cache,
                dt,
                advance_time,
            );
        }
    }

    pub fn flush_dynamic_surfaces_and_videos(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let dt = std::mem::take(&mut self.pending_video_dt);
        self.sync_dynamic_surfaces_and_videos(device, queue, dt, dt > 0.0);
    }

    pub fn active_web_video_targets(&self) -> Vec<(String, String)> {
        use engine_render_config::render_ext::VideoSourceKind;
        use engine_ecs::components::VideoSourceComp;
        let world = self.active_world();
        let mut out = Vec::new();
        for (_, (ea, vs)) in world
            .ecs
            .query::<(&EffectiveActive, &VideoSourceComp)>()
            .iter()
        {
            if !ea.0 {
                continue;
            }
            if let VideoSourceKind::WebVideoElement { ref element_id } = vs.source {
                let slot = vs.target_slot.trim();
                if !slot.is_empty() && !element_id.trim().is_empty() {
                    out.push((slot.to_string(), element_id.trim().to_string()));
                }
            }
        }
        out
    }

    pub fn load_custom_render_graph_uri(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uri: &str,
    ) -> Result<String, String> {
        let trimmed = uri.trim();
        let bytes = self.state.assets.read_raw_uri_bytes(trimmed)?;
        let ron_text = String::from_utf8(bytes)
            .map_err(|e| format!("Custom RenderGraph '{trimmed}' is not valid UTF-8: {e}"))?;
        let spec: engine_render_config::render_ext::CustomRenderGraphSpec = ron::from_str(&ron_text)
            .map_err(|e| {
                format!(
                    "Failed to parse Custom RenderGraph '{trimmed}': {}",
                    engine_render_config::render_ext::explain_custom_render_graph_ron_error(&ron_text, e)
                )
            })?;
        let name = spec.name.clone();
        self.register_custom_render_graph_spec(device, queue, spec)?;
        self.loaded_custom_graph_uris
            .insert(trimmed.to_string(), Some(name.clone()));
        Ok(name)
    }

    pub fn register_custom_render_graph_spec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        spec: engine_render_config::render_ext::CustomRenderGraphSpec,
    ) -> Result<(), String> {
        let mut shaders = HashMap::new();
        for pass in &spec.passes {
            if pass.inline_wgsl.is_none() {
                let s_uri = pass.shader_uri.trim();
                if !s_uri.is_empty() && !shaders.contains_key(s_uri) {
                    let s_bytes = self.state.assets.read_raw_uri_bytes(s_uri)?;
                    let wgsl = String::from_utf8(s_bytes).map_err(|e| {
                        format!("Shader '{s_uri}' is not valid UTF-8: {e}")
                    })?;
                    shaders.insert(s_uri.to_string(), wgsl);
                }
            }
        }
        self.renderer
            .register_custom_render_graph(device, queue, spec, &shaders)
    }

    pub fn sync_custom_render_passes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        use engine_ecs::components::CustomRenderPassComp;

        let mut comps: Vec<(String, bool, Vec<(String, Vec<f32>)>)> = Vec::new();
        let world = self.active_world();
        for (_, (ea, cr)) in world
            .ecs
            .query::<(&EffectiveActive, &CustomRenderPassComp)>()
            .iter()
        {
            if !ea.0 {
                continue;
            }
            let uri = cr.graph_uri.trim();
            if !uri.is_empty() {
                let params = cr
                    .params
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                comps.push((uri.to_string(), cr.enabled, params));
            }
        }

        for (uri, enabled, params) in comps {
            let graph_name = if let Some(cached) = self.loaded_custom_graph_uris.get(&uri) {
                cached.clone()
            } else {
                match self.load_custom_render_graph_uri(device, queue, &uri) {
                    Ok(name) => Some(name),
                    Err(e) => {
                        log::warn!("CustomRenderPassComp load '{uri}' failed: {e}");
                        self.loaded_custom_graph_uris.insert(uri.clone(), None);
                        None
                    }
                }
            };
            if let Some(graph_name) = graph_name {
                self.renderer.set_custom_graph_enabled(&graph_name, enabled);
                for (buf, vals) in params {
                    let _ = self
                        .renderer
                        .set_custom_graph_param(queue, &graph_name, &buf, &vals);
                }
            }
        }

        self.drain_native_render_ext_cmds(device, queue);
    }

    fn drain_native_render_ext_cmds(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        use crate::native_plugins::NativeRenderExtCmd;
        use engine_splat::types::SplatGpu;

        for cmd in crate::native_plugins::drain_render_ext_cmds() {
            match cmd {
                NativeRenderExtCmd::RegisterRenderGraph { ron_spec } => {
                    match ron::from_str::<engine_render_config::render_ext::CustomRenderGraphSpec>(&ron_spec)
                        .map_err(|e| {
                            engine_render_config::render_ext::explain_custom_render_graph_ron_error(
                                &ron_spec, e,
                            )
                        }) {
                        Ok(spec) => {
                            if let Err(e) = self.register_custom_render_graph_spec(device, queue, spec) {
                                log::warn!("[native-plugin] register_render_graph failed: {e}");
                            }
                        }
                        Err(e) => {
                            log::warn!("[native-plugin] invalid CustomRenderGraphSpec RON: {e}");
                        }
                    }
                }
                NativeRenderExtCmd::SetRenderParam {
                    graph,
                    buffer,
                    values,
                } => {
                    let _ = self
                        .renderer
                        .set_custom_graph_param(queue, &graph, &buffer, &values);
                }
                NativeRenderExtCmd::UploadTextureRgba8 {
                    slot,
                    width,
                    height,
                    rgba,
                } => {
                    let _ = self.renderer.dynamic_textures_mut().upload_rgba8(
                        device,
                        queue,
                        &slot,
                        width,
                        height,
                        true,
                        &rgba,
                    );
                }
                NativeRenderExtCmd::PatchSplatSlice {
                    entity_id,
                    offset,
                    raw_splat_bytes,
                } => {
                    let splats: &[SplatGpu] = bytemuck::cast_slice(&raw_splat_bytes);
                    let abs_off = if entity_id == 0 {
                        offset
                    } else if let Some(&(base, cap)) =
                        self.dynamic_splat_ranges.get(&EntityId(entity_id))
                    {
                        if offset >= cap {
                            continue;
                        }
                        base + offset
                    } else {
                        continue;
                    };
                    let _ = self.pool.patch_splat_slice(queue, abs_off, splats);
                }
            }
        }
    }

    /// Upload the 8-channel chemistry diagnostic heatmap to `renderer` when
    /// `DebugView::ChemistryField` is active (works live in Play mode and seeded on-the-fly in Edit mode).
    pub(crate) fn sync_chemistry_debug_heatmap(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        eff_settings: &RenderSettings,
    ) {
        if eff_settings.debug_view != engine_render_config::render_settings::DebugView::ChemistryField {
            return;
        }
        let world = self.active_world();
        let Some(cid) = find_active_chemistry_entity(world) else {
            self.renderer
                .sync_chemistry_heatmap(device, queue, [0.0, 0.0], 0.25, 1, 1, None);
            return;
        };
        let Some(e) = world.hecs_entity(cid) else {
            self.renderer
                .sync_chemistry_heatmap(device, queue, [0.0, 0.0], 0.25, 1, 1, None);
            return;
        };
        let payload = world.ecs.get::<&EnvironmentFieldComp>(e).ok().map(|ef| {
            if let Some(ref grid) = ef.runtime_grid {
                let (w, h, rgba) = render_heatmap_rgba8(grid);
                ([grid.origin_x(), grid.origin_z()], grid.cell_size(), w, h, rgba)
            } else {
                let mut cloned = (*ef).clone();
                seed_env_field_from_world_terrain(world, &mut cloned);
                let grid = cloned.ensure_grid();
                let (w, h, rgba) = render_heatmap_rgba8(grid);
                ([grid.origin_x(), grid.origin_z()], grid.cell_size(), w, h, rgba)
            }
        });
        if let Some((origin_xz, cell_size, w, h, rgba)) = payload {
            self.renderer.sync_chemistry_heatmap(
                device,
                queue,
                origin_xz,
                cell_size,
                w,
                h,
                Some(&rgba),
            );
        } else {
            self.renderer
                .sync_chemistry_heatmap(device, queue, [0.0, 0.0], 0.25, 1, 1, None);
        }
    }

    /// Returns `true` if the active world contains any active RTT `CameraComp` rendering into a dynamic texture slot.
    pub(crate) fn active_world_has_rtt_cameras(&self) -> bool {
        !engine_scene::scene_doc::resolve_rtt_cameras(self.active_world(), &self.state.camera)
            .is_empty()
    }

    /// Run world-level lighting, LUT, terrain, water, chemistry, custom graph, BVH, and 1x fluid
    /// producers into `world_enc`, submit `world_enc`, render any RTT sub-cameras in strict
    /// producer-before-consumer order, and refresh dependent light textures.
    fn run_world_producers_and_rtt_passes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut world_enc: wgpu::CommandEncoder,
        anchor_cam: &OrbitCamera,
        eff_settings: &RenderSettings,
    ) -> engine_render::WorldFrameSnapshot {
        let dir_cookie_uri = self.sync_scene_lighting_inner(eff_settings);
        self.sync_dir_cookie_uri(device, queue, &dir_cookie_uri);
        self.sync_bloom_kernel(device, queue, eff_settings);
        self.sync_external_cube_lut_from_settings(queue, eff_settings);
        self.flush_dynamic_surfaces_and_videos(device, queue);
        self.sync_and_dispatch_gpu_terrain(device, queue, &mut world_enc, anchor_cam.eye_position());
        self.sync_and_dispatch_gpu_water(device, queue, &mut world_enc, anchor_cam, eff_settings);
        self.sync_chemistry_debug_heatmap(device, queue, eff_settings);
        self.sync_custom_render_passes(device, queue);

        let advance_fluid_sim = !matches!(self.mode, EngineMode::Play { paused: true });
        let mut world_snap = self.renderer.prepare_world_producers(
            device,
            queue,
            &mut world_enc,
            &self.pool,
            eff_settings,
            self.elapsed_anim,
            advance_fluid_sim,
        );
        // Submit ALL world producers (skinning, physics, terrain, water, BVH, 1x fluid sim) BEFORE
        // any RTT sub-camera or viewport reads them!
        queue.submit(Some(world_enc.finish()));

        let rtt_cams =
            engine_scene::scene_doc::resolve_rtt_cameras(self.active_world(), anchor_cam);
        let had_rtt = !rtt_cams.is_empty();
        for (slot, sub_cam) in rtt_cams {
            self.sync_water_view_camera(queue, &sub_cam, eff_settings);
            let mut rtt_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rtt_sub_camera_encoder"),
            });
            self.renderer.render_sub_camera_to_slot_with_world(
                device,
                queue,
                &mut rtt_enc,
                &slot,
                &mut world_snap,
                &self.pool,
                &self.pool_splats_cpu,
                &sub_cam,
                eff_settings,
                self.elapsed_anim,
            );
            queue.submit(Some(rtt_enc.finish()));
        }
        if had_rtt {
            let mut refresh_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rtt_refresh_light_textures_encoder"),
            });
            self.renderer
                .refresh_dirty_light_textures(device, &mut refresh_enc);
            queue.submit(Some(refresh_enc.finish()));
        }
        world_snap
    }

    /// Begin a multi-viewport frame: runs dirty sync, Stage 2 scripts, Stage 3 animation,
    /// Stage 3b cinematics/VFX, Stage 7 physics, world terrain/water/BVH/1x fluid producers,
    /// submits them, and renders any RTT sub-cameras before returning `WorldRenderFrame`.
    pub fn begin_render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        anchor_policy: AnchorViewportPolicy,
    ) -> WorldRenderFrame {
        let start_instant = engine_core::time::Instant::now();
        let mut sched = std::mem::take(&mut self.schedule);
        sched.run_pre_render_script_stage(self, device, queue);
        let mut world_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("multi_viewport_world_producers_encoder"),
        });
        sched.run_pre_render_world_stages(self, device, queue, &mut world_enc);
        self.schedule = sched;

        // Resolve anchor camera AFTER scripts, animation, cinematics/CameraBrain, and physics!
        let (anchor_id, anchor_camera) = match anchor_policy {
            AnchorViewportPolicy::Primary => {
                (engine_render::ViewportId::Primary, self.editor_camera())
            }
            AnchorViewportPolicy::Runtime => {
                (engine_render::ViewportId::Runtime, self.play_camera())
            }
        };
        let eff_settings = self.effective_render_settings();
        let world_snap = self.run_world_producers_and_rtt_passes(
            device,
            queue,
            world_enc,
            &anchor_camera,
            &eff_settings,
        );
        WorldRenderFrame {
            eff_settings,
            world_snap,
            anchor_camera,
            anchor_id,
            start_instant,
        }
    }

    /// Encode ONE viewport within an active `WorldRenderFrame` into `encoder`.
    /// Callers MUST submit `encoder` via `queue.submit` before encoding the next viewport so
    /// per-viewport uniform writes (`cam_buf`, `lighting_buf`, etc.) stay cleanly ordered.
    pub fn encode_viewport_render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &mut WorldRenderFrame,
        req: &ViewportRenderRequest<'_>,
    ) {
        if req.id == engine_render::ViewportId::Primary {
            self.primary_render_size = (req.output_w.max(64), req.output_h.max(64));
        }
        self.sync_water_view_camera(queue, &req.camera, &frame.eff_settings);
        if req.render_ui_overlay {
            self.sync_ui_overlay_to_renderer_for(
                device,
                req.id,
                &req.camera,
                req.output_w.max(64),
                req.output_h.max(64),
            );
        } else {
            self.renderer
                .set_ui_overlay_batch_for(req.id, Vec::new(), Vec::new());
        }
        let desc = engine_render::ViewportRenderDesc {
            id: req.id,
            output_view: req.output_view,
            output_w: req.output_w,
            output_h: req.output_h,
            output_format: req.output_format,
            target_generation: req.target_generation,
            is_gi_anchor: req.is_gi_anchor,
            allow_cluster_cull: req.allow_cluster_cull,
            allow_custom_hooks: req.allow_custom_hooks,
            extract_policy: req.extract_policy,
            render_ui_overlay: req.render_ui_overlay,
            use_export_pipeline: req.use_export_pipeline,
            profile_gpu: req.profile_gpu,
            scene_epoch: self.scene_epoch,
        };
        self.renderer.encode_viewport_frame(
            device,
            queue,
            encoder,
            &desc,
            Some(&mut frame.world_snap),
            &self.pool,
            &self.pool_splats_cpu,
            &req.camera,
            &frame.eff_settings,
            self.elapsed_anim,
        );
    }

    /// Finalize a multi-viewport frame: snapshots `prev_instances_buf` once, runs idle viewport
    /// eviction, updates `render_runs`, and closes `self.profiler` once.
    pub fn end_render_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: WorldRenderFrame,
    ) {
        self.renderer.end_world_frame(encoder, &self.pool);
        self.skinner.commit_rendered_pose();
        self.schedule.metrics.render_runs = self.schedule.metrics.render_runs.saturating_add(1);
        self.profiler.record_scope_us(
            "Render",
            "gpu",
            frame.start_instant.elapsed().as_micros() as u64,
        );
        self.profiler.end_frame();
    }

    /// Zero-visible-viewport frame step (e.g. minimized window or both Scene & RunTime closed):
    /// drains script/anim/physics ticks, runs & submits world simulation producers (draining or
    /// discarding fluid impulses so the 16-force cap never overflows), snapshots `prev_instances_buf`,
    /// preserves `render_runs`, and closes `self.profiler` cleanly once.
    pub fn step_frame_without_viewports(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let start_instant = engine_core::time::Instant::now();
        let mut sched = std::mem::take(&mut self.schedule);
        sched.run_pre_render_script_stage(self, device, queue);
        let mut world_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hidden_frame_world_producers_encoder"),
        });
        sched.run_pre_render_world_stages(self, device, queue, &mut world_enc);
        self.schedule = sched;

        let eff_settings = self.effective_render_settings();
        let dir_cookie_uri = self.sync_scene_lighting_inner(&eff_settings);
        self.sync_dir_cookie_uri(device, queue, &dir_cookie_uri);
        self.flush_dynamic_surfaces_and_videos(device, queue);
        let advance_fluid_sim = !matches!(self.mode, EngineMode::Play { paused: true });
        let _ = self.renderer.prepare_world_producers(
            device,
            queue,
            &mut world_enc,
            &self.pool,
            &eff_settings,
            self.elapsed_anim,
            advance_fluid_sim,
        );
        self.renderer.end_world_frame(&mut world_enc, &self.pool);
        self.skinner.commit_rendered_pose();
        queue.submit(Some(world_enc.finish()));
        self.schedule.metrics.render_runs = self.schedule.metrics.render_runs.saturating_add(1);
        self.profiler
            .record_scope_us("Render", "gpu", start_instant.elapsed().as_micros() as u64);
        self.profiler.end_frame();
    }

    /// Ordered single-view + RTT path called by `EngineSchedule::run_gpu_frame_stages` when RTT
    /// cameras exist, preserving caller-owned `encoder` semantics for `splax-player*` & `splax` CLI.
    pub(crate) fn encode_single_view_with_rtt_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pre_enc: wgpu::CommandEncoder,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        let eff_cam = self.effective_camera();
        let eff_settings = self.effective_render_settings();
        let (vw, vh) = self.last_viewport_size;
        let out_w = vw.max(64);
        let out_h = vh.max(64);
        self.primary_render_size = (out_w, out_h);
        self.renderer.ensure_virtual_size_for(
            device,
            engine_render::ViewportId::Primary,
            out_w,
            out_h,
            eff_settings.effective_pixel_scale(),
        );
        let mut world_snap = self.run_world_producers_and_rtt_passes(
            device,
            queue,
            pre_enc,
            &eff_cam,
            &eff_settings,
        );
        self.sync_water_view_camera(queue, &eff_cam, &eff_settings);
        self.sync_ui_overlay_to_renderer_for(
            device,
            engine_render::ViewportId::Primary,
            &eff_cam,
            out_w,
            out_h,
        );
        let desc = engine_render::ViewportRenderDesc {
            id: engine_render::ViewportId::Primary,
            output_view,
            output_w: out_w,
            output_h: out_h,
            output_format: self.renderer.output_format(),
            target_generation: 0,
            is_gi_anchor: true,
            allow_cluster_cull: true,
            allow_custom_hooks: true,
            extract_policy: engine_render::ExtractPolicy::FullDebugAndCapture,
            render_ui_overlay: true,
            use_export_pipeline: false,
            profile_gpu: true,
            scene_epoch: self.scene_epoch,
        };
        self.renderer.encode_viewport_frame(
            device,
            queue,
            encoder,
            &desc,
            Some(&mut world_snap),
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            self.elapsed_anim,
        );
        self.renderer.end_world_frame(encoder, &self.pool);
        self.skinner.commit_rendered_pose();
    }

    /// Stage 6 (`RenderStage`): encode full RenderGraph WebGPU Pixel Gaussian Splat + UE5.9 PBR + GI pipeline.
    pub(crate) fn encode_render_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        let eff_cam = self.effective_camera();
        let eff_settings = self.effective_render_settings();
        let (vw, vh) = self.last_viewport_size;
        let out_w = vw.max(64);
        let out_h = vh.max(64);
        self.primary_render_size = (out_w, out_h);
        self.renderer.ensure_virtual_size_for(
            device,
            engine_render::ViewportId::Primary,
            out_w,
            out_h,
            eff_settings.effective_pixel_scale(),
        );
        let dir_cookie_uri = self.sync_scene_lighting_inner(&eff_settings);
        self.sync_dir_cookie_uri(device, queue, &dir_cookie_uri);
        self.sync_bloom_kernel(device, queue, &eff_settings);
        self.sync_external_cube_lut_from_settings(queue, &eff_settings);
        self.flush_dynamic_surfaces_and_videos(device, queue);
        self.sync_and_dispatch_gpu_terrain(device, queue, encoder, eff_cam.eye_position());
        self.sync_and_dispatch_gpu_water(device, queue, encoder, &eff_cam, &eff_settings);
        self.sync_chemistry_debug_heatmap(device, queue, &eff_settings);
        self.sync_custom_render_passes(device, queue);
        self.sync_ui_overlay_to_renderer(&eff_cam, out_w, out_h);
        self.renderer.encode_frame(
            device,
            queue,
            encoder,
            output_view,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            self.elapsed_anim,
        );
        self.skinner.commit_rendered_pose();
    }

    /// Execute `EngineSchedule` Stages 5..6 (`PhysicsStage -> RenderStage`) into the shared CommandEncoder.
    pub fn encode_render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        let t_r = engine_core::time::Instant::now();
        let mut sched = std::mem::take(&mut self.schedule);
        sched.run_gpu_frame_stages(self, device, queue, encoder, output_view);
        self.schedule = sched;
        self.profiler
            .record_scope_us("Render", "gpu", t_r.elapsed().as_micros() as u64);
        self.profiler.end_frame();
    }

    /// Drain incoming JSON-RPC 2.0 requests from `IpcServer` on the main loop (zero locks!).
    pub fn drain_rpc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rx: &crossbeam_channel::Receiver<PendingRpc>,
        max_per_frame: usize,
    ) -> usize {
        let mut processed = 0;
        while processed < max_per_frame {
            let Ok(req) = rx.try_recv() else {
                break;
            };
            let res = self.handle_rpc(device, queue, &req.method, req.params);
            let _ = req.reply.send(res);
            processed += 1;
        }
        processed
    }

    pub fn handle_rpc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, (i32, String)> {
        let corr_id = format!("rpc-{}", self.next_rpc_corr_id);
        self.next_rpc_corr_id = self.next_rpc_corr_id.saturating_add(1);
        let _corr_guard = engine_debug::CorrIdGuard::enter(corr_id.clone());

        let started = web_time::Instant::now();
        let access_mode = engine_command::classify_rpc_access_mode(method);
        let dry_run = params
            .get("dry_run")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let (eff_scope, wf_gate_hint) = self.effective_agent_scope();
        let req_scope = params
            .get("_scope")
            .and_then(|v| v.as_str())
            .and_then(engine_command::CapabilityScope::parse_str)
            .map(|s| eff_scope.intersect(s))
            .unwrap_or(eff_scope);
        let call_source = match params.get("_source").and_then(|v| v.as_str()) {
            Some("mcp") => engine_pipeline::AgentCallSource::Mcp,
            Some("cli") => engine_pipeline::AgentCallSource::Cli,
            Some("ptc") => engine_pipeline::AgentCallSource::Ptc,
            Some("studio") => engine_pipeline::AgentCallSource::Studio,
            _ if method == "engine.ptc_run" => engine_pipeline::AgentCallSource::Ptc,
            _ => engine_pipeline::AgentCallSource::Rpc,
        };
        let args_summary = engine_pipeline::summarize_json_compact(&params, 160);

        // Harness control-plane RPCs bypass Agent scope freeze so external `splax-harness`
        // can always inspect telemetry, unfreeze ReadOnly, focus entities, and manage workflows.
        let is_harness_control_plane = matches!(
            method,
            "engine.harness_monitor"
                | "engine.harness_set_scope"
                | "engine.harness_focus_entity"
                | "engine.harness_workflow"
        );

        // CapabilityScope + strict Workflow stage fence BEFORE execution.
        // Note: `engine.ptc_run` is permitted under `LightingAuthor` and `GradingAuthor` so Agents
        // can run batched Luau scripts; `EngineStatePtcHost` enforces strict per-department protection
        // inside the sandboxed transaction!
        let allowed_by_scope = req_scope.allows(access_mode)
            || (matches!(
                req_scope,
                engine_command::CapabilityScope::LightingAuthor
                    | engine_command::CapabilityScope::GradingAuthor
            ) && method == "engine.ptc_run");
        let res = if !is_harness_control_plane && !allowed_by_scope {
            let is_wf_blocked = self.active_scope.allows(access_mode) && wf_gate_hint.is_some();
            let diag = if is_wf_blocked {
                engine_ecs::validation::AgentDiagnostic::new(
                    "WORKFLOW_STAGE_GATE_BLOCKED",
                    method,
                    format!(
                        "RPC method '{method}' ({:?}) blocked by strict workflow stage gate. {}",
                        access_mode,
                        wf_gate_hint.as_deref().unwrap_or("")
                    ),
                    Vec::new(),
                    "Call `splax_workflow_status` to inspect missing Design/Reference artifacts or Human approval, then advance the workflow via `splax_workflow_advance`.",
                )
            } else {
                engine_ecs::validation::AgentDiagnostic::new(
                    "SCOPE_DENIED",
                    method,
                    format!(
                        "RPC method '{method}' requires {:?}, which is denied by active CapabilityScope {:?}.",
                        access_mode, req_scope
                    ),
                    Vec::new(),
                    "Raise active scope in external `splax-harness` (Live Monitor) or call read-only inspection methods.",
                )
            };
            Err((-32003, diag.to_tagged_string()))
        } else {
            self.handle_rpc_inner(device, queue, method, params)
        };

        // Record into live HarnessMonitor + persistent Event-Sourced trajectory.jsonl
        if method != "engine.harness_monitor" {
            let duration_ms = started.elapsed().as_millis() as u64;
            let (status, result_summary, affected_entities, diagnostic) = match &res {
                Ok(val) => {
                    let mut ents = Vec::new();
                    if let Some(id) = val.get("affected_entity").and_then(|v| v.as_u64()) {
                        ents.push(id);
                    }
                    if let Some(id) = val.get("entity_id").and_then(|v| v.as_u64()) {
                        if !ents.contains(&id) {
                            ents.push(id);
                        }
                    }
                    for arr_key in ["spawned_ids", "patched_ids", "deleted_ids"] {
                        if let Some(arr) = val.get(arr_key).and_then(|v| v.as_array()) {
                            for item in arr {
                                if let Some(id) = item.as_u64() {
                                    if !ents.contains(&id) {
                                        ents.push(id);
                                    }
                                }
                            }
                        }
                    }
                    let st = if dry_run {
                        engine_pipeline::CallStatus::DryRunOk
                    } else {
                        engine_pipeline::CallStatus::Ok
                    };
                    (
                        st,
                        engine_pipeline::summarize_json_compact(val, 200),
                        ents,
                        None,
                    )
                }
                Err((_, msg)) => {
                    let (st, diag) = engine_pipeline::classify_error_status(msg);
                    let summary = diag
                        .as_ref()
                        .map(|d| d.to_string())
                        .unwrap_or_else(|| msg.clone());
                    (st, summary, Vec::new(), diag)
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            #[cfg(target_arch = "wasm32")]
            let ts = 0u64;

            let _ev = self.harness_monitor.record(engine_pipeline::AgentCallEvent {
                seq: 0,
                timestamp_secs: ts,
                corr_id,
                source: call_source,
                tool_name: method.to_string(),
                access_mode,
                scope: req_scope,
                dry_run,
                duration_ms,
                status,
                args_summary,
                result_summary,
                affected_entities,
                diagnostic,
            });
            #[cfg(not(target_arch = "wasm32"))]
            {
                let ws = self.harness_workspace_root();
                if let Ok(Some(sess)) = engine_pipeline::HarnessSession::load_active(&ws) {
                    let _ = engine_pipeline::append_trajectory_event(&ws, &sess.spec.run_id, &_ev);
                }
            }
        }

        res
    }

    pub(crate) fn handle_rpc_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, (i32, String)> {
        match method {
            "rpc.discover" => {
                let mut methods = vec![
                    "rpc.discover",
                    "engine.exec",
                    "engine.batch",
                    "engine.query",
                    "engine.render_shot",
                    "engine.render_turn",
                    "engine.render_passes",
                    "engine.render_record_start",
                    "engine.render_record_stop",
                    "engine.render_record_status",
                    "engine.render_record_clip",
                    "engine.physics_stats",
                    "engine.terrain_export_heightmap",
                    "engine.chem_export_heatmap",
                    "engine.asset_export",
                    "engine.asset_import",
                    "engine.paint_stroke",
                    "engine.paint_decal",
                    "engine.paint_clear",
                    "engine.sprite_extrude",
                    "engine.nav_bake",
                    "engine.nav_find_path",
                    "engine.nav_set_goal",
                    "engine.char_move",
                    "engine.char_state",
                    "engine.trigger_inspect",
                    "engine.audio_inspect",
                    "engine.audio_post_event",
                    "engine.audio_stop_all",
                    "engine.audio_set_rtpc",
                    "engine.audio_set_switch",
                    "engine.audio_set_state",
                    "engine.audio_bus_set",
                    "engine.audio_bounce_wav",
                ];
                methods.extend_from_slice(crate::rpc::PHASE3_RPC_METHODS);
                let orpc = crate::rpc::openrpc_document();
                Ok(serde_json::json!({
                    "protocol": "splax-jsonrpc-2.0",
                    "version": 1,
                    "openrpc": orpc["openrpc"],
                    "info": orpc["info"],
                    "methods": methods,
                    "openrpc_methods": orpc["methods"],
                }))
            }
            "engine.physics_stats" => {
                self.flush_pending_gpu_state(device, queue);
                let stats = self.mpm.readback_stats(device, queue);
                serde_json::to_value(stats).map_err(|e| (-32603, e.to_string()))
            }
            "engine.exec" => {
                let dry_run = params
                    .get("dry_run")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let force_unlock = params
                    .get("force")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let cmd_val = params.get("command").cloned().unwrap_or(params);
                let cmd: EngineCommand = serde_json::from_value(cmd_val)
                    .map_err(|e| (-32602, format!("Invalid EngineCommand: {e}")))?;
                let policy = self.active_execution_policy(dry_run, force_unlock);
                let receipt = self
                    .execute_command_with_policy(
                        device,
                        queue,
                        CommandSource::Rpc,
                        cmd,
                        None,
                        &policy,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.batch" => {
                #[derive(serde::Deserialize)]
                struct BatchReq {
                    #[serde(default = "default_batch_label")]
                    label: String,
                    commands: Vec<EngineCommand>,
                    #[serde(default)]
                    dry_run: bool,
                    #[serde(default)]
                    force: bool,
                }
                fn default_batch_label() -> String {
                    "Agent Batch".to_string()
                }
                let batch: BatchReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid batch params: {e}")))?;
                let policy = self.active_execution_policy(batch.dry_run, batch.force);
                let receipt = self
                    .execute_batch_with_policy(
                        device,
                        queue,
                        CommandSource::Rpc,
                        batch.label,
                        batch.commands,
                        &policy,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.query" => {
                let q: EngineQuery = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid EngineQuery: {e}")))?;
                match q {
                    EngineQuery::Raycast {
                        origin,
                        dir,
                        max_dist,
                    } => {
                        self.flush_pending_gpu_state(device, queue);
                        let hit = if let Some(ref pw) = self.play_world {
                            raycast_world_with_assets(
                                pw,
                                &mut self.state.assets,
                                Vec3::from(origin),
                                Vec3::from(dir),
                                max_dist,
                            )
                        } else {
                            raycast_world_with_assets(
                                &self.state.world,
                                &mut self.state.assets,
                                Vec3::from(origin),
                                Vec3::from(dir),
                                max_dist,
                            )
                        };
                        serde_json::to_value(hit).map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::PickPixel { px } => {
                        let sc = self.state.settings.pixel_scale.max(1);
                        let pick =
                            self.renderer
                                .pick_virtual_pixel(device, queue, px[0] / sc, px[1] / sc);
                        let matched = if pick.hit {
                            resolve_picked_entity(self.active_world(), pick.entity_id, pick.kind_id)
                        } else {
                            None
                        };
                        Ok(serde_json::json!({
                            "pick": pick,
                            "matched_entity": matched,
                        }))
                    }
                    EngineQuery::AabbQuery { min, max } => {
                        self.flush_pending_gpu_state(device, queue);
                        let res = query_splats_aabb_instanced(
                            &self.pool_splats_cpu,
                            &self.pool.instances_cpu,
                            &self.pool.splat_instance_ids_cpu,
                            &self.pool.materials_cpu,
                            Vec3::from(min),
                            Vec3::from(max),
                        );
                        serde_json::to_value(res).map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::RuntimeMetrics => {
                        self.flush_pending_gpu_state(device, queue);
                        Ok(serde_json::json!({
                            "mode": self.mode.label(),
                            "fps": self.fps_smooth,
                            "frame_ms": self.frame_ms,
                            "sim_ticks": self.clock.tick_count,
                            "sim_time": self.clock.sim_time,
                            "splats": self.pool.splat_count,
                            "mpm_particles": self.mpm.particle_count(),
                            "mpm_rigid_bodies": self.mpm.rigid_body_count(),
                            "mpm_cloth_sheets": self.mpm.cloth_sheet_count(),
                            "entities": self.active_world().entity_count(),
                            "virtual_size": self.renderer.virtual_size(),
                            "pixel_scale": self.state.settings.pixel_scale,
                            "schedule": self.schedule.metrics,
                            "skinned_splats": self.skinner.total_skinned_splats(),
                            "skin_dispatches": self.skinner.dispatch_count(),
                            "script_tasks": self.scripts.running_task_count(),
                            "script_logs": self.scripts.logs.len(),
                        }))
                    }
                    EngineQuery::GasInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let e = world
                            .hecs_entity(entity)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", entity.0)))?;
                        let asc = world.ecs.get::<&AbilitySystemComp>(e).map_err(|_| {
                            (
                                -32000,
                                format!("Entity {} has no AbilitySystemComp", entity.0),
                            )
                        })?;
                        serde_json::to_value(asc.inspect_snapshot())
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::AnimInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let e = world
                            .hecs_entity(entity)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", entity.0)))?;
                        let ap = world.ecs.get::<&AnimPlayerComp>(e).map_err(|_| {
                            (
                                -32000,
                                format!("Entity {} has no AnimPlayerComp", entity.0),
                            )
                        })?;
                        let sk = world.ecs.get::<&SkeletonComp>(e).ok().map(|s| (*s).clone());
                        serde_json::to_value(ap.inspect_snapshot(sk.as_ref()))
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::TerrainInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let e = world
                            .hecs_entity(entity)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", entity.0)))?;
                        let tc = world.ecs.get::<&TerrainComp>(e).map_err(|_| {
                            (-32000, format!("Entity {} has no TerrainComp", entity.0))
                        })?;
                        serde_json::to_value(tc.inspect_snapshot())
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::TerrainSample { entity, x, z } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let tid = match entity {
                            Some(id) => id,
                            None => find_terrain_at_world_xz(world, x, z).ok_or_else(|| {
                                (-32000, "No active TerrainComp entity in scene".to_string())
                            })?,
                        };
                        let e = world
                            .hecs_entity(tid)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", tid.0)))?;
                        let tc = world.ecs.get::<&TerrainComp>(e).map_err(|_| {
                            (-32000, format!("Entity {} has no TerrainComp", tid.0))
                        })?;
                        let global = world
                            .ecs
                            .get::<&GlobalTransform>(e)
                            .map(|g| g.0)
                            .unwrap_or(Mat4::IDENTITY);
                        serde_json::to_value(tc.sample_world(global, x, z))
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::PcgInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let pid = match entity {
                            Some(id) => id,
                            None => world
                                .entity_ids()
                                .iter()
                                .copied()
                                .find(|&id| {
                                    world.is_effective_active(id)
                                        && world
                                            .hecs_entity(id)
                                            .map(|e| world.ecs.get::<&PcgWorldComp>(e).is_ok())
                                            .unwrap_or(false)
                                })
                                .ok_or_else(|| {
                                    (-32000, "No active PcgWorldComp entity in scene".to_string())
                                })?,
                        };
                        let e = world
                            .hecs_entity(pid)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", pid.0)))?;
                        let pcg = world.ecs.get::<&PcgWorldComp>(e).map_err(|_| {
                            (-32000, format!("Entity {} has no PcgWorldComp", pid.0))
                        })?;
                        let plan = engine_pcg::compile_world_recipe(&pcg.recipe);
                        serde_json::to_value(engine_pcg::inspect_compiled_plan(&plan))
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::ChemistryInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let cid = match entity {
                            Some(id) => id,
                            None => find_active_chemistry_entity(world).ok_or_else(|| {
                                (
                                    -32000,
                                    "No active EnvironmentFieldComp entity in scene".to_string(),
                                )
                            })?,
                        };
                        let e = world
                            .hecs_entity(cid)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", cid.0)))?;
                        let ef = world.ecs.get::<&EnvironmentFieldComp>(e).map_err(|_| {
                            (
                                -32000,
                                format!("Entity {} has no EnvironmentFieldComp", cid.0),
                            )
                        })?;
                        serde_json::to_value(ef.inspect_snapshot())
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::ChemistrySample { entity, x, z } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let cid = match entity {
                            Some(id) => id,
                            None => find_active_chemistry_entity(world).ok_or_else(|| {
                                (
                                    -32000,
                                    "No active EnvironmentFieldComp entity in scene".to_string(),
                                )
                            })?,
                        };
                        let e = world
                            .hecs_entity(cid)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", cid.0)))?;
                        let ef = world.ecs.get::<&EnvironmentFieldComp>(e).map_err(|_| {
                            (
                                -32000,
                                format!("Entity {} has no EnvironmentFieldComp", cid.0),
                            )
                        })?;
                        let sample = if let Some(ref grid) = ef.runtime_grid {
                            grid.sample_world(x, z)
                        } else {
                            let mut cloned = (*ef).clone();
                            seed_env_field_from_world_terrain(world, &mut cloned);
                            cloned.ensure_grid().sample_world(x, z)
                        };
                        serde_json::to_value(sample).map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::DestructInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let e = world
                            .hecs_entity(entity)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", entity.0)))?;
                        let dv = world.ecs.get::<&DestructibleVoxelComp>(e).map_err(|_| {
                            (
                                -32000,
                                format!("Entity {} has no DestructibleVoxelComp", entity.0),
                            )
                        })?;
                        serde_json::to_value(dv.inspect_snapshot())
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::NavInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let nid = match entity {
                            Some(id) => id,
                            None => find_active_nav_grid_entity(world).ok_or_else(|| {
                                (-32000, "No active NavGridComp entity in scene".to_string())
                            })?,
                        };
                        let e = world
                            .hecs_entity(nid)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", nid.0)))?;
                        if let Ok(ng) = world.ecs.get::<&NavGridComp>(e) {
                            let mut snap = ng.inspect_snapshot();
                            if snap.width == 0 || snap.depth == 0 {
                                let cw = build_gameplay_collision_world(world);
                                let mut tmp = (*ng).clone();
                                tmp.bake_full(&cw);
                                snap = tmp.inspect_snapshot();
                            }
                            return Ok(serde_json::json!({
                                "entity": nid.0,
                                "kind": "nav_grid",
                                "snapshot": snap,
                            }));
                        }
                        if let Ok(na) = world.ecs.get::<&NavAgentComp>(e) {
                            return Ok(serde_json::json!({
                                "entity": nid.0,
                                "kind": "nav_agent",
                                "goal": na.goal,
                                "snapshot": na.inspect_snapshot(),
                            }));
                        }
                        Err((
                            -32000,
                            format!("Entity {} has neither NavGridComp nor NavAgentComp", nid.0),
                        ))
                    }
                    EngineQuery::NavFindPath {
                        entity,
                        from,
                        to,
                        avoid_hazards,
                    } => {
                        if !from.iter().all(|v| v.is_finite()) || !to.iter().all(|v| v.is_finite()) {
                            return Err((
                                -32602,
                                "NavFindPath from/to coordinates must be finite".to_string(),
                            ));
                        }
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let nid = match entity {
                            Some(id) => id,
                            None => find_active_nav_grid_entity(world).ok_or_else(|| {
                                (-32000, "No active NavGridComp entity in scene".to_string())
                            })?,
                        };
                        let e = world
                            .hecs_entity(nid)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", nid.0)))?;
                        let ng = world.ecs.get::<&NavGridComp>(e).map_err(|_| {
                            (-32000, format!("Entity {} has no NavGridComp", nid.0))
                        })?;
                        let cw = build_gameplay_collision_world(world);
                        let res = if ng.runtime.width > 0 && ng.runtime.depth > 0 {
                            ng.find_path(&cw, Vec3::from(from), Vec3::from(to), avoid_hazards)
                        } else {
                            let mut tmp = (*ng).clone();
                            tmp.bake_full(&cw);
                            tmp.find_path(&cw, Vec3::from(from), Vec3::from(to), avoid_hazards)
                        };
                        serde_json::to_value(res).map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::CharInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let e = world
                            .hecs_entity(entity)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", entity.0)))?;
                        let cc = world.ecs.get::<&CharacterControllerComp>(e).map_err(|_| {
                            (
                                -32000,
                                format!("Entity {} has no CharacterControllerComp", entity.0),
                            )
                        })?;
                        let pos = world
                            .ecs
                            .get::<&GlobalTransform>(e)
                            .map(|g| g.0.transform_point3(Vec3::ZERO).to_array())
                            .unwrap_or([0.0; 3]);
                        Ok(serde_json::json!({
                            "entity": entity.0,
                            "pos": pos,
                            "enabled": cc.enabled,
                            "control_mode": cc.control_mode,
                            "snapshot": cc.inspect_snapshot(),
                        }))
                    }
                    EngineQuery::TriggerInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        if let Some(tid) = entity {
                            let e = world
                                .hecs_entity(tid)
                                .ok_or_else(|| (-32000, format!("Entity {} not found", tid.0)))?;
                            let tv = world.ecs.get::<&TriggerVolumeComp>(e).map_err(|_| {
                                (
                                    -32000,
                                    format!("Entity {} has no TriggerVolumeComp", tid.0),
                                )
                            })?;
                            Ok(serde_json::json!({
                                "entity": tid.0,
                                "enabled": tv.enabled,
                                "shape": tv.shape,
                                "filter_tags": tv.filter_tags,
                                "snapshot": tv.inspect_snapshot(),
                            }))
                        } else {
                            let mut list = Vec::new();
                            for &id in world.entity_ids() {
                                if let Some(e) = world.hecs_entity(id) {
                                    if let Ok(tv) = world.ecs.get::<&TriggerVolumeComp>(e) {
                                        let name = world
                                            .entity_summary(id)
                                            .map(|s| s.name)
                                            .unwrap_or_default();
                                        list.push(serde_json::json!({
                                            "entity": id.0,
                                            "name": name,
                                            "enabled": tv.enabled,
                                            "shape": tv.shape,
                                            "filter_tags": tv.filter_tags,
                                            "snapshot": tv.inspect_snapshot(),
                                        }));
                                    }
                                }
                            }
                            Ok(serde_json::Value::Array(list))
                        }
                    }
                    EngineQuery::AudioInspect => {
                        self.flush_pending_gpu_state(device, queue);
                        let snap = self.audio.inspect_snapshot();
                        serde_json::to_value(snap).map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::AudioParseWwiseManifest { path } => {
                        let m = engine_audio::WwiseManifest::load_from_path(Path::new(&path))
                            .map_err(|e| (-32000, e))?;
                        serde_json::to_value(m).map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::ScriptLogs { limit } => {
                        self.flush_pending_gpu_state(device, queue);
                        let max = limit.unwrap_or(64).min(256);
                        let start = self.scripts.logs.len().saturating_sub(max);
                        serde_json::to_value(&self.scripts.logs[start..])
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    other => self
                        .bus
                        .query_cpu(&self.state, other)
                        .map_err(|e| (-32000, e)),
                }
            }
            "engine.render_shot" => {
                #[derive(serde::Deserialize)]
                struct ShotReq {
                    out: PathBuf,
                    #[serde(default)]
                    scale: Option<u32>,
                    #[serde(default)]
                    pass: Option<DebugView>,
                }
                let req: ShotReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_shot params: {e}")))?;
                let old_view = self.state.settings.debug_view;
                if let Some(dv) = req.pass {
                    self.state.settings.debug_view = dv;
                }
                self.flush_pending_gpu_state(device, queue);
                let sc = req.scale.unwrap_or(self.state.settings.pixel_scale).clamp(1, 8);
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let (v_w, v_h) = self.renderer.virtual_size();
                self.sync_ui_overlay_to_renderer(&eff_cam, v_w * sc, v_h * sc);
                let export_res = self.renderer.export_frame_png(
                    device,
                    queue,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    self.elapsed_anim,
                    sc,
                    &req.out,
                );
                self.schedule.metrics.render_runs =
                    self.schedule.metrics.render_runs.saturating_add(1);
                self.state.settings.debug_view = old_view;
                let (ew, eh) = export_res.map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "width": ew,
                    "height": eh,
                }))
            }
            "engine.render_turn" => {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct TurnReq {
                    out: PathBuf,
                    #[serde(default = "def_8")]
                    angles: u32,
                    #[serde(default = "def_4")]
                    cols: u32,
                    #[serde(default = "def_360")]
                    tile_width: u32,
                    #[serde(default = "def_270")]
                    tile_height: u32,
                }
                fn def_8() -> u32 { 8 }
                fn def_4() -> u32 { 4 }
                fn def_360() -> u32 { 360 }
                fn def_270() -> u32 { 270 }
                let req: TurnReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_turn params: {e}")))?;
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let (sw, sh) = render_turnaround_contact_sheet(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    req.angles,
                    req.cols,
                    req.tile_width,
                    req.tile_height,
                    self.elapsed_anim,
                    &req.out,
                )
                .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "angles": req.angles,
                    "width": sw,
                    "height": sh,
                }))
            }
            "engine.render_passes" => {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct PassesReq {
                    out_dir: PathBuf,
                    #[serde(default = "def_640")]
                    width: u32,
                    #[serde(default = "def_400")]
                    height: u32,
                }
                fn def_640() -> u32 { 640 }
                fn def_400() -> u32 { 400 }
                let req: PassesReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_passes params: {e}")))?;
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let files = render_diagnostic_passes(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    req.width,
                    req.height,
                    self.elapsed_anim,
                    &req.out_dir,
                )
                .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({ "files": files }))
            }
            "engine.render_record_start" => {
                let req: crate::recorder::LiveRecordStartOptions = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_record_start params: {e}")))?;
                let status = self
                    .start_screen_recording(req)
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(status).map_err(|e| (-32603, e.to_string()))
            }
            "engine.render_record_stop" => {
                let manifest = self.stop_screen_recording().map_err(|e| (-32000, e))?;
                serde_json::to_value(manifest).map_err(|e| (-32603, e.to_string()))
            }
            "engine.render_record_status" => {
                let status = self.screen_recording_status();
                serde_json::to_value(status).map_err(|e| (-32603, e.to_string()))
            }
            "engine.render_record_clip" => {
                let req: crate::recorder::ClipRecordOptions = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_record_clip params: {e}")))?;
                let manifest = self
                    .record_clip_deterministic(device, queue, &req)
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(manifest).map_err(|e| (-32603, e.to_string()))
            }
            "engine.terrain_export_heightmap" => {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct HmReq {
                    entity: EntityId,
                    out: PathBuf,
                }
                let req: HmReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid terrain_export_heightmap params: {e}")))?;
                let world = self.active_world();
                let e = world
                    .hecs_entity(req.entity)
                    .ok_or_else(|| (-32000, format!("Entity {} not found", req.entity.0)))?;
                let tc = world.ecs.get::<&TerrainComp>(e).map_err(|_| {
                    (-32000, format!("Entity {} has no TerrainComp", req.entity.0))
                })?;
                let grid = tc.materialize_grid();
                let (w, h, rgba, min_h, max_h) = grid.export_heightmap_rgba8();
                if let Some(parent) = req.out.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| (-32000, format!("Failed to create output dir: {e}")))?;
                    }
                }
                engine_render::observability::save_rgba8_png(&req.out, w, h, &rgba)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "width": w,
                    "height": h,
                    "min_height": min_h,
                    "max_height": max_h,
                }))
            }
            "engine.chem_export_heatmap" => {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct ChemHeatReq {
                    #[serde(default)]
                    entity: Option<EntityId>,
                    out: PathBuf,
                }
                let req: ChemHeatReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid chem_export_heatmap params: {e}")))?;
                let world = self.active_world();
                let cid = match req.entity {
                    Some(id) => id,
                    None => find_active_chemistry_entity(world).ok_or_else(|| {
                        (
                            -32000,
                            "No active EnvironmentFieldComp entity in scene".to_string(),
                        )
                    })?,
                };
                let e = world
                    .hecs_entity(cid)
                    .ok_or_else(|| (-32000, format!("Entity {} not found", cid.0)))?;
                let ef = world.ecs.get::<&EnvironmentFieldComp>(e).map_err(|_| {
                    (
                        -32000,
                        format!("Entity {} has no EnvironmentFieldComp", cid.0),
                    )
                })?;
                let (w, h, rgba, snap) = if let Some(ref grid) = ef.runtime_grid {
                    let (w, h, rgba) = render_heatmap_rgba8(grid);
                    (w, h, rgba, ef.inspect_snapshot())
                } else {
                    let mut cloned = (*ef).clone();
                    seed_env_field_from_world_terrain(world, &mut cloned);
                    let snap = cloned.inspect_snapshot();
                    let (w, h, rgba) = render_heatmap_rgba8(cloned.ensure_grid());
                    (w, h, rgba, snap)
                };
                if let Some(parent) = req.out.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| (-32000, format!("Failed to create output dir: {e}")))?;
                    }
                }
                engine_render::observability::save_rgba8_png(&req.out, w, h, &rgba)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "width": w,
                    "height": h,
                    "active_burn_cells": snap.active_burn_cells,
                    "charred_cells": snap.charred_cells,
                    "wet_cells": snap.wet_cells,
                    "frozen_cells": snap.frozen_cells,
                    "charged_cells": snap.charged_cells,
                }))
            }
            "engine.asset_export" => {
                #[derive(serde::Deserialize)]
                struct ExportReq {
                    out: PathBuf,
                    #[serde(default)]
                    entity: Option<EntityId>,
                    #[serde(default)]
                    format: Option<String>,
                    #[serde(default)]
                    gltf_mode: Option<String>,
                    #[serde(default)]
                    spz_version: Option<u32>,
                    #[serde(default)]
                    morton_sort: Option<bool>,
                    #[serde(default)]
                    vox_voxel_size: Option<f32>,
                    #[serde(default)]
                    res: Option<f32>,
                }
                let req: ExportReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid asset_export params: {e}")))?;
                let fmt = if let Some(ref f) = req.format {
                    AssetFormat::from_str_name(f)
                        .ok_or_else(|| (-32602, format!("Unknown asset export format '{f}'")))?
                } else {
                    AssetFormat::from_path(&req.out).ok_or_else(|| {
                        (
                            -32602,
                            format!(
                                "Cannot infer export format from '{}'; pass `format` explicitly",
                                req.out.display()
                            ),
                        )
                    })?
                };
                let gltf_mode = match req
                    .gltf_mode
                    .as_deref()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .as_deref()
                {
                    None | Some("mesh") | Some("triangle_mesh") | Some("triangles") => {
                        GltfExportMode::TriangleMesh
                    }
                    Some("gaussian") | Some("gaussian_splat") | Some("khr") => {
                        GltfExportMode::GaussianSplat
                    }
                    Some("gaussian-spz")
                    | Some("gaussian_splat_spz")
                    | Some("spz")
                    | Some("khr_spz") => GltfExportMode::GaussianSplatSpz,
                    Some(other) => {
                        return Err((
                            -32602,
                            format!(
                                "Unknown gltf_mode '{other}' (expected mesh, gaussian, or gaussian-spz)"
                            ),
                        ));
                    }
                };
                let mut export_opts = AssetExportOptions {
                    format: fmt,
                    gltf_mode,
                    ..AssetExportOptions::default()
                };
                if let Some(v) = req.spz_version {
                    export_opts.spz_version = v;
                }
                if let Some(m) = req.morton_sort {
                    export_opts.morton_sort = m;
                }
                if let Some(vs) = req.vox_voxel_size {
                    export_opts.vox_voxel_size = Some(vs);
                }
                let stats = self
                    .export_asset_from_scene(
                        device,
                        queue,
                        &req.out,
                        req.entity,
                        &export_opts,
                        req.res,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(stats).map_err(|e| (-32603, e.to_string()))
            }
            "engine.asset_import" => {
                #[derive(serde::Deserialize)]
                struct ImportReq {
                    path: PathBuf,
                    #[serde(default)]
                    name: Option<String>,
                    #[serde(default)]
                    as_destructible: bool,
                    #[serde(default)]
                    vox_preserve_palette: Option<bool>,
                    #[serde(default)]
                    vox_link_asset: Option<bool>,
                    #[serde(default)]
                    res: Option<f32>,
                    #[serde(default)]
                    max_splats: Option<u32>,
                    #[serde(default)]
                    stylize_pixel: Option<bool>,
                    #[serde(default)]
                    pos: Option<[f32; 3]>,
                    #[serde(default)]
                    rot_deg: Option<[f32; 3]>,
                    #[serde(default)]
                    scale: Option<[f32; 3]>,
                }
                let req: ImportReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid asset_import params: {e}")))?;
                let mut import_opts = AssetImportOptions::default();
                import_opts.res = req.res;
                if let Some(ms) = req.max_splats {
                    import_opts.max_splats = ms;
                }
                if let Some(sp) = req.stylize_pixel {
                    import_opts.stylize_pixel = sp;
                }
                if let Some(pp) = req.vox_preserve_palette {
                    import_opts.vox_preserve_palette = pp;
                }
                if let Some(la) = req.vox_link_asset {
                    import_opts.vox_link_asset = la;
                }
                let tr = Transform {
                    pos: req.pos.unwrap_or([0.0, 0.0, 0.0]),
                    rot_deg: req.rot_deg.unwrap_or([0.0, 0.0, 0.0]),
                    scale: req.scale.unwrap_or([1.0, 1.0, 1.0]),
                };
                let (eid, name, count, fmt) = self
                    .import_asset_into_scene(
                        device,
                        queue,
                        CommandSource::Rpc,
                        &req.path,
                        req.name,
                        req.as_destructible,
                        &import_opts,
                        tr,
                    )
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "entity_id": eid,
                    "name": name,
                    "splat_count": count,
                    "as_destructible": req.as_destructible,
                    "format": fmt,
                    "format_label": fmt.label(),
                    "path": req.path.display().to_string(),
                }))
            }
            "engine.paint_stroke" => {
                #[derive(serde::Deserialize)]
                struct PaintStrokeReq {
                    entity: EntityId,
                    #[serde(default)]
                    op: Option<PaintOp>,
                    #[serde(default)]
                    dabs: Vec<PaintDab>,
                    #[serde(default)]
                    style: Option<PaintStrokeStyle>,
                }
                let req: PaintStrokeReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid paint_stroke params: {e}")))?;
                let op = if let Some(op) = req.op {
                    op
                } else {
                    PaintOp::Stroke {
                        dabs: req.dabs,
                        style: req.style.unwrap_or_default(),
                    }
                };
                let target = self.resolve_paint_target_entity(req.entity);
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::SplatPaintStroke { entity: target, op },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                self.flush_pending_gpu_state(device, queue);
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.paint_decal" => {
                #[derive(serde::Deserialize)]
                struct PaintDecalReq {
                    entity: EntityId,
                    origin: [f32; 3],
                    #[serde(default = "def_axis_x")]
                    right: [f32; 3],
                    #[serde(default = "def_axis_y")]
                    up: [f32; 3],
                    #[serde(default = "def_axis_neg_z")]
                    forward: [f32; 3],
                    #[serde(default = "def_decal_ext")]
                    half_extents: [f32; 3],
                    #[serde(default = "def_normal_fade")]
                    normal_fade_cos: f32,
                    #[serde(default)]
                    source_uri: Option<String>,
                    #[serde(default)]
                    builtin_stamp: Option<BuiltInStamp>,
                    #[serde(default = "def_white_rgb")]
                    tint: [u8; 3],
                    #[serde(default = "def_one")]
                    opacity: f32,
                    #[serde(default)]
                    blend: PaintBlendMode,
                    #[serde(default = "def_true")]
                    pixel_nearest: bool,
                    #[serde(default)]
                    ramp_id: Option<u8>,
                    #[serde(default)]
                    footprint: Option<FootprintShape>,
                    #[serde(default)]
                    material_slot: Option<u8>,
                }
                fn def_axis_x() -> [f32; 3] { [1.0, 0.0, 0.0] }
                fn def_axis_y() -> [f32; 3] { [0.0, 1.0, 0.0] }
                fn def_axis_neg_z() -> [f32; 3] { [0.0, 0.0, -1.0] }
                fn def_decal_ext() -> [f32; 3] { [0.35, 0.35, 0.35] }
                fn def_normal_fade() -> f32 { 0.25 }
                fn def_white_rgb() -> [u8; 3] { [255, 255, 255] }
                fn def_one() -> f32 { 1.0 }
                fn def_true() -> bool { true }

                let req: PaintDecalReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid paint_decal params: {e}")))?;
                let target = self.resolve_paint_target_entity(req.entity);
                let op = PaintOp::ProjectionDecal {
                    origin: req.origin,
                    right: req.right,
                    up: req.up,
                    forward: req.forward,
                    half_extents: req.half_extents,
                    normal_fade_cos: req.normal_fade_cos,
                    source_uri: req.source_uri,
                    builtin_stamp: req.builtin_stamp,
                    tint: req.tint,
                    opacity: req.opacity,
                    blend: req.blend,
                    pixel_nearest: req.pixel_nearest,
                    ramp_id: req.ramp_id,
                    footprint: req.footprint,
                    material_slot: req.material_slot,
                };
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::SplatPaintStroke { entity: target, op },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                self.flush_pending_gpu_state(device, queue);
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.paint_clear" => {
                #[derive(serde::Deserialize)]
                struct PaintClearReq {
                    entity: EntityId,
                }
                let req: PaintClearReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid paint_clear params: {e}")))?;
                let target = self.resolve_paint_target_entity(req.entity);
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::SplatPaintClear { entity: target },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                self.flush_pending_gpu_state(device, queue);
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.sprite_extrude" => {
                #[derive(serde::Deserialize)]
                struct SpriteExtrudeReq {
                    #[serde(default)]
                    name: Option<String>,
                    #[serde(default)]
                    source_uri: Option<String>,
                    #[serde(default)]
                    builtin_sprite: Option<BuiltInSprite>,
                    #[serde(default)]
                    profile: Option<SpriteExtrudeProfile>,
                    #[serde(default)]
                    pixel_size: Option<f32>,
                    #[serde(default)]
                    alpha_threshold: Option<u8>,
                    #[serde(default)]
                    side_darken: Option<f32>,
                    #[serde(default)]
                    outline_darken: Option<f32>,
                    #[serde(default)]
                    footprint: Option<FootprintShape>,
                    #[serde(default)]
                    outline_group_id: Option<u16>,
                    #[serde(default)]
                    ramp_id: Option<u8>,
                    #[serde(default)]
                    pos: Option<[f32; 3]>,
                    #[serde(default)]
                    rot_deg: Option<[f32; 3]>,
                    #[serde(default)]
                    scale: Option<[f32; 3]>,
                    #[serde(default)]
                    as_destructible: bool,
                }
                let req: SpriteExtrudeReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid sprite_extrude params: {e}")))?;
                let mut comp = SpriteExtrudeComp::default();
                comp.source_uri = req.source_uri.clone();
                if let Some(b) = req.builtin_sprite {
                    comp.builtin_sprite = b;
                }
                if let Some(p) = req.profile {
                    comp.profile = p;
                }
                if let Some(ps) = req.pixel_size {
                    if !ps.is_finite() || ps <= 0.0 {
                        return Err((-32602, "pixel_size must be finite and > 0".to_string()));
                    }
                    comp.pixel_size = ps.clamp(0.01, 1.0);
                }
                if let Some(a) = req.alpha_threshold {
                    comp.alpha_threshold = a;
                }
                if let Some(sd) = req.side_darken {
                    if !sd.is_finite() {
                        return Err((-32602, "side_darken must be finite".to_string()));
                    }
                    comp.side_darken = sd.clamp(0.3, 1.0);
                }
                if let Some(od) = req.outline_darken {
                    if !od.is_finite() {
                        return Err((-32602, "outline_darken must be finite".to_string()));
                    }
                    comp.outline_darken = od.clamp(0.0, 0.6);
                }
                if let Some(fp) = req.footprint {
                    comp.footprint = fp;
                }
                if let Some(og) = req.outline_group_id {
                    comp.outline_group_id = og;
                }
                if let Some(rm) = req.ramp_id {
                    comp.ramp_id = rm;
                }
                // Validate source image / bake before spawning!
                let preview_splats =
                    engine_assets::sprite_extrude::bake_sprite_extrude_comp(&comp, None)
                        .map_err(|e| (-32000, e))?;
                let splat_count = preview_splats.len();
                let entity_name = req.name.unwrap_or_else(|| {
                    if let Some(ref uri) = comp.source_uri {
                        Path::new(uri)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(|s| format!("Sprite_{s}"))
                            .unwrap_or_else(|| "ExtrudedSprite".to_string())
                    } else {
                        format!("Sprite_{:?}", comp.builtin_sprite)
                    }
                });
                let tr = Transform {
                    pos: req.pos.unwrap_or([0.0, 0.7, 0.0]),
                    rot_deg: req.rot_deg.unwrap_or([0.0, 0.0, 0.0]),
                    scale: req.scale.unwrap_or([1.0, 1.0, 1.0]),
                };
                let bp = if req.as_destructible {
                    let dv =
                        engine_assets::sprite_extrude::sprite_extrude_to_destructible(&comp, None)
                            .map_err(|e| (-32000, e))?;
                    EntityBlueprint {
                        name: entity_name.clone(),
                        tags: vec!["sprite".into(), "destructible".into()],
                        transform: tr,
                        ..Default::default()
                    }
                    .with_comp("destructible_voxel", &dv)
                } else {
                    EntityBlueprint {
                        name: entity_name.clone(),
                        tags: vec!["sprite".into(), "extrude".into()],
                        transform: tr,
                        ..Default::default()
                    }
                    .with_comp("sprite_extrude", &comp)
                    .with_comp(
                        "material",
                        &PixelMaterialComp {
                            color: [255, 255, 255],
                            outline_group_id: req.outline_group_id.unwrap_or(1),
                            ..Default::default()
                        },
                    )
                };
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::SpawnEntity { blueprint: bp },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                self.flush_pending_gpu_state(device, queue);
                Ok(serde_json::json!({
                    "entity_id": receipt.affected_entity,
                    "name": entity_name,
                    "splat_count": splat_count,
                    "as_destructible": req.as_destructible,
                }))
            }
            "engine.nav_bake" => {
                #[derive(serde::Deserialize, Default)]
                struct NavBakeReq {
                    #[serde(default)]
                    entity: Option<EntityId>,
                    #[serde(default)]
                    edit_persistent: bool,
                }
                let req: NavBakeReq = if params.is_null() {
                    NavBakeReq::default()
                } else {
                    serde_json::from_value(params)
                        .map_err(|e| (-32602, format!("Invalid nav_bake params: {e}")))?
                };
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::NavBake {
                            entity: req.entity,
                            edit_persistent: req.edit_persistent,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.nav_find_path" => {
                #[derive(serde::Deserialize)]
                struct NavPathReq {
                    #[serde(default)]
                    entity: Option<EntityId>,
                    from: [f32; 3],
                    to: [f32; 3],
                    #[serde(default = "def_true_rpc")]
                    avoid_hazards: bool,
                }
                fn def_true_rpc() -> bool {
                    true
                }
                let req: NavPathReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid nav_find_path params: {e}")))?;
                let q = EngineQuery::NavFindPath {
                    entity: req.entity,
                    from: req.from,
                    to: req.to,
                    avoid_hazards: req.avoid_hazards,
                };
                self.handle_rpc(
                    device,
                    queue,
                    "engine.query",
                    serde_json::to_value(q).map_err(|e| (-32603, e.to_string()))?,
                )
            }
            "engine.nav_set_goal" => {
                #[derive(serde::Deserialize)]
                struct NavGoalReq {
                    entity: EntityId,
                    goal: NavGoal,
                    #[serde(default)]
                    edit_persistent: bool,
                }
                let req: NavGoalReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid nav_set_goal params: {e}")))?;
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::NavSetGoal {
                            entity: req.entity,
                            goal: req.goal,
                            edit_persistent: req.edit_persistent,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.char_move" => {
                #[derive(serde::Deserialize)]
                struct CharMoveReq {
                    entity: EntityId,
                    wish_xz: [f32; 2],
                    #[serde(default)]
                    jump: bool,
                    #[serde(default)]
                    sprint: bool,
                    #[serde(default)]
                    duration: Option<f32>,
                }
                let req: CharMoveReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid char_move params: {e}")))?;
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::CharMove {
                            entity: req.entity,
                            wish_xz: req.wish_xz,
                            jump: req.jump,
                            sprint: req.sprint,
                            duration: req.duration,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.char_state" => {
                #[derive(serde::Deserialize)]
                struct CharStateReq {
                    entity: EntityId,
                }
                let req: CharStateReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid char_state params: {e}")))?;
                let q = EngineQuery::CharInspect { entity: req.entity };
                self.handle_rpc(
                    device,
                    queue,
                    "engine.query",
                    serde_json::to_value(q).map_err(|e| (-32603, e.to_string()))?,
                )
            }
            "engine.trigger_inspect" => {
                #[derive(serde::Deserialize, Default)]
                struct TriggerInspectReq {
                    #[serde(default)]
                    entity: Option<EntityId>,
                }
                let req: TriggerInspectReq = if params.is_null() {
                    TriggerInspectReq::default()
                } else {
                    serde_json::from_value(params)
                        .map_err(|e| (-32602, format!("Invalid trigger_inspect params: {e}")))?
                };
                let q = EngineQuery::TriggerInspect { entity: req.entity };
                self.handle_rpc(
                    device,
                    queue,
                    "engine.query",
                    serde_json::to_value(q).map_err(|e| (-32603, e.to_string()))?,
                )
            }
            "engine.audio_inspect" => {
                self.flush_pending_gpu_state(device, queue);
                let snap = self.audio.inspect_snapshot();
                serde_json::to_value(snap).map_err(|e| (-32603, e.to_string()))
            }
            "engine.audio_post_event" => {
                #[derive(serde::Deserialize)]
                struct PostEvReq {
                    event: String,
                    #[serde(default)]
                    entity: Option<EntityId>,
                    #[serde(default)]
                    pos: Option<[f32; 3]>,
                }
                let req: PostEvReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid audio_post_event params: {e}")))?;
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::AudioPostEvent {
                            event: req.event,
                            entity: req.entity,
                            pos: req.pos,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.audio_stop_all" => {
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::AudioStopAll,
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.audio_set_rtpc" => {
                #[derive(serde::Deserialize)]
                struct RtpcReq {
                    name: String,
                    value: f32,
                    #[serde(default)]
                    entity: Option<EntityId>,
                }
                let req: RtpcReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid audio_set_rtpc params: {e}")))?;
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::AudioSetRtpc {
                            name: req.name,
                            value: req.value,
                            entity: req.entity,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.audio_set_switch" => {
                #[derive(serde::Deserialize)]
                struct SwitchReq {
                    group: String,
                    state: String,
                    entity: EntityId,
                }
                let req: SwitchReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid audio_set_switch params: {e}")))?;
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::AudioSetSwitch {
                            group: req.group,
                            state: req.state,
                            entity: req.entity,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.audio_set_state" => {
                #[derive(serde::Deserialize)]
                struct StateReq {
                    group: String,
                    state: String,
                }
                let req: StateReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid audio_set_state params: {e}")))?;
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::AudioSetState {
                            group: req.group,
                            state: req.state,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.audio_bus_set" => {
                #[derive(serde::Deserialize)]
                struct BusSetReq {
                    bus: String,
                    #[serde(default)]
                    volume_db: Option<f32>,
                    #[serde(default)]
                    mute: Option<bool>,
                    #[serde(default)]
                    solo: Option<bool>,
                    #[serde(default)]
                    bypass_fx: Option<bool>,
                }
                let req: BusSetReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid audio_bus_set params: {e}")))?;
                let receipt = self
                    .execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::AudioBusSet {
                            bus: req.bus,
                            volume_db: req.volume_db,
                            mute: req.mute,
                            solo: req.solo,
                            bypass_fx: req.bypass_fx,
                        },
                        None,
                    )
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.audio_bounce_wav" => {
                #[derive(serde::Deserialize)]
                struct BounceReq {
                    out: String,
                    #[serde(default)]
                    viz_png: Option<String>,
                    #[serde(default = "default_bounce_frames")]
                    frames: u32,
                    #[serde(default)]
                    event: Option<String>,
                }
                fn default_bounce_frames() -> u32 {
                    60
                }
                let req: BounceReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid audio_bounce_wav params: {e}")))?;
                if req.out.trim().is_empty() {
                    return Err((-32602, "out path cannot be empty".to_string()));
                }
                if req.frames == 0 || req.frames > 3600 {
                    return Err((
                        -32602,
                        format!("Invalid bounce frames {} (expected 1..=3600)", req.frames),
                    ));
                }
                if req.viz_png.as_deref().is_some_and(|p| p.trim().is_empty()) {
                    return Err((-32602, "viz_png path cannot be empty".to_string()));
                }
                if req.event.as_deref().is_some_and(|e| e.trim().is_empty()) {
                    return Err((-32602, "event name cannot be empty".to_string()));
                }
                self.bounce_audio_wav(
                    device,
                    queue,
                    Path::new(&req.out),
                    req.viz_png.as_deref().map(Path::new),
                    req.frames,
                    req.event.as_deref(),
                )
                .map_err(|e| (-32000, e))
            }
            _ => self
                .handle_rpc_extension(device, queue, method, params)
                .unwrap_or_else(|| Err((-32601, format!("Method '{method}' not found")))),
        }
    }
}

/// Shear/reflection/singular-safe decomposition of a local 4x4 affine matrix into ECS `Transform`.
fn decompose_local_mat4_safe(m: Mat4) -> Transform {
    if !m.is_finite() {
        return Transform::default();
    }
    let pos = m.w_axis.truncate();
    let q = extract_world_quat(m);
    let sx = m.x_axis.truncate().length();
    let sy = m.y_axis.truncate().length();
    let sz = m.z_axis.truncate().length();
    Transform {
        pos: pos.to_array(),
        rot_deg: quat_to_euler_deg(q),
        scale: [
            if sx.is_finite() && sx > 1e-5 { sx } else { 1.0 },
            if sy.is_finite() && sy > 1e-5 { sy } else { 1.0 },
            if sz.is_finite() && sz > 1e-5 { sz } else { 1.0 },
        ],
    }
}

/// Expand a seed set of dirty `EntityId`s to include all of their descendant subtrees
/// (via `children_of` DFS) so parent transforms / visibility cascades propagate in O(dirty_subtree).
fn expand_dirty_with_descendants(
    world: &GameWorld,
    seeds: impl IntoIterator<Item = EntityId>,
) -> Vec<EntityId> {
    let mut stack: Vec<EntityId> = seeds.into_iter().collect();
    let mut seen: HashSet<EntityId> = HashSet::with_capacity(stack.len());
    let mut out: Vec<EntityId> = Vec::with_capacity(stack.len());
    while let Some(eid) = stack.pop() {
        if !seen.insert(eid) {
            continue;
        }
        out.push(eid);
        for child in world.children_of(eid) {
            stack.push(child);
        }
    }
    out
}

/// Synchronize all articulated puppet limbs (`BoneDef.bound_entity_name`) and `BoneSocketComp`
/// attachments in `world` to match their skeleton's evaluated `world_bones`, then rebuild `GlobalTransform`.
/// - Scopes `bound_entity_name` resolution to each skeleton's descendant subtree first (multi-puppet safe!).
/// - Walks arbitrary ancestor `Parent` chains when `BoneSocketComp.skeleton_entity` is `None`.
/// - Recursively memoizes effective parent world transforms so non-driven intermediate holders never lag.
fn apply_skeleton_attachments(world: &mut GameWorld, use_rest_pose: bool) -> Vec<EntityId> {
    let mut active_rigs: HashSet<EntityId> = HashSet::new();
    let mut any_bound_entity_name = false;

    for (_, (id, ea, global, sk)) in world
        .ecs
        .query_mut::<(&EntityId, &EffectiveActive, &GlobalTransform, &mut SkeletonComp)>()
    {
        if !ea.0 {
            continue;
        }
        let root_world = global.0;
        if use_rest_pose {
            sk.refresh_rest_world_bones(root_world);
        } else if !sk.runtime_initialized || sk.world_bones.len() != sk.rig.bones.len() {
            sk.refresh_world_bones(root_world);
        }
        if !sk.world_bones.is_empty() {
            if !any_bound_entity_name
                && sk
                    .rig
                    .bones
                    .iter()
                    .any(|b| b.bound_entity_name.as_deref().is_some_and(|s| !s.is_empty()))
            {
                any_bound_entity_name = true;
            }
            active_rigs.insert(*id);
        }
    }

    if active_rigs.is_empty() {
        return Vec::new();
    }

    let mut desired_world: HashMap<EntityId, Mat4> = HashMap::new();

    // 1. Bound child entities (`BoneDef.bound_entity_name`) — ZERO `SkeletonRig` or `world_bones` cloning!
    //    First resolves within each rig's descendant subtree; falls back to world name index only if needed.
    if any_bound_entity_name {
        let mut world_name_index: Option<HashMap<String, Vec<EntityId>>> = None;
        for &rig_id in &active_rigs {
            let Some(rig_he) = world.hecs_entity(rig_id) else {
                continue;
            };
            let Ok(sk) = world.ecs.get::<&SkeletonComp>(rig_he) else {
                continue;
            };
            let has_bound = sk
                .rig
                .bones
                .iter()
                .any(|b| b.bound_entity_name.as_deref().is_some_and(|s| !s.is_empty()));
            if !has_bound {
                continue;
            }

            // Collect descendant subtree names lazily for this rig (multi-puppet safe, avoids world scan!)
            let mut subtree_names: HashMap<String, EntityId> = HashMap::new();
            let mut stack: Vec<EntityId> = world
                .ecs
                .get::<&engine_ecs::components::Children>(rig_he)
                .map(|c| c.0.clone())
                .unwrap_or_default();
            let mut visited = 0usize;
            while let Some(cid) = stack.pop() {
                if visited >= 4096 {
                    break;
                }
                visited += 1;
                if !world.is_effective_active(cid) {
                    continue;
                }
                if let Some(che) = world.hecs_entity(cid) {
                    if let Ok(n) = world.ecs.get::<&Name>(che) {
                        subtree_names
                            .entry(n.0.to_ascii_lowercase())
                            .or_insert(cid);
                    }
                    if let Ok(ch) = world.ecs.get::<&engine_ecs::components::Children>(che) {
                        stack.extend(ch.0.iter().copied());
                    }
                }
            }

            for (idx, bone) in sk.rig.bones.iter().enumerate() {
                let Some(ref target_name) = bone.bound_entity_name else {
                    continue;
                };
                if target_name.is_empty() {
                    continue;
                }
                let lower = target_name.to_ascii_lowercase();
                let target_id = subtree_names.get(&lower).copied().or_else(|| {
                    let idx_map = world_name_index.get_or_insert_with(|| {
                        let mut m: HashMap<String, Vec<EntityId>> = HashMap::new();
                        for &id in world.entity_ids() {
                            if !world.is_effective_active(id) {
                                continue;
                            }
                            if let Some(e) = world.hecs_entity(id) {
                                if let Ok(n) = world.ecs.get::<&Name>(e) {
                                    m.entry(n.0.to_ascii_lowercase()).or_default().push(id);
                                }
                            }
                        }
                        m
                    });
                    idx_map
                        .get(&lower)
                        .and_then(|cands| cands.iter().copied().find(|&cid| cid != rig_id))
                });
                let Some(target_id) = target_id else {
                    continue;
                };
                if let Some(&bm) = sk.world_bones.get(idx) {
                    if bm.is_finite() {
                        desired_world.insert(target_id, bm);
                    }
                }
            }
        }
    }

    // 2. Explicit `BoneSocketComp` attachments (sparse hecs query; borrows `&SkeletonComp` directly, ZERO clones!)
    for (_, (id, ea, bs, parent_opt)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &BoneSocketComp, Option<&Parent>)>()
        .iter()
    {
        if !ea.0 || bs.socket_name.is_empty() {
            continue;
        }
        let rig_id = if let Some(explicit) = bs.skeleton_entity {
            Some(EntityId(explicit))
        } else {
            let mut cur = parent_opt.map(|p| p.0);
            let mut found = None;
            let mut hops = 0usize;
            while let Some(pid) = cur {
                if hops >= 64 {
                    break;
                }
                hops += 1;
                if active_rigs.contains(&pid) {
                    found = Some(pid);
                    break;
                }
                cur = world
                    .hecs_entity(pid)
                    .and_then(|pe| world.ecs.get::<&Parent>(pe).ok().map(|p| p.0));
            }
            found
        };
        let Some(rid) = rig_id else {
            continue;
        };
        if !active_rigs.contains(&rid) {
            continue;
        }
        let Some(rig_he) = world.hecs_entity(rid) else {
            continue;
        };
        let Ok(sk) = world.ecs.get::<&SkeletonComp>(rig_he) else {
            continue;
        };
        if let Some(socket_world) = sk
            .rig
            .resolve_bone_or_socket_world(&bs.socket_name, &sk.world_bones)
        {
            let target_w = socket_world * bs.local_offset_mat4();
            if target_w.is_finite() {
                desired_world.insert(*id, target_w);
            }
        }
    }

    if desired_world.is_empty() {
        return Vec::new();
    }

    // 3. Memoized effective world-transform lookup so non-driven intermediate parents compute
    //    their exact post-update world matrix before deriving each driven child's local `Transform`!
    let mut eff_cache: HashMap<EntityId, Mat4> = HashMap::new();
    fn resolve_effective_world(
        world: &GameWorld,
        desired: &HashMap<EntityId, Mat4>,
        cache: &mut HashMap<EntityId, Mat4>,
        id: EntityId,
        depth: usize,
    ) -> Mat4 {
        if let Some(&m) = cache.get(&id) {
            return m;
        }
        if let Some(&m) = desired.get(&id) {
            cache.insert(id, m);
            return m;
        }
        let Some(e) = world.hecs_entity(id) else {
            return Mat4::IDENTITY;
        };
        let local = world
            .ecs
            .get::<&Transform>(e)
            .map(|t| t.to_mat4())
            .unwrap_or(Mat4::IDENTITY);
        let parent_m = if depth < 64 {
            world
                .ecs
                .get::<&Parent>(e)
                .ok()
                .map(|p| resolve_effective_world(world, desired, cache, p.0, depth + 1))
                .unwrap_or(Mat4::IDENTITY)
        } else {
            Mat4::IDENTITY
        };
        let out = parent_m * local;
        cache.insert(id, out);
        out
    }

    let mut updated_ids = Vec::with_capacity(desired_world.len());
    let mut new_locals: Vec<(EntityId, Transform)> = Vec::with_capacity(desired_world.len());
    for (&tid, &target_world) in &desired_world {
        let Some(e) = world.hecs_entity(tid) else {
            continue;
        };
        let parent_world = world
            .ecs
            .get::<&Parent>(e)
            .ok()
            .map(|p| resolve_effective_world(world, &desired_world, &mut eff_cache, p.0, 0))
            .unwrap_or(Mat4::IDENTITY);
        let local_mat = if parent_world.determinant().abs() > 1e-8 && parent_world.is_finite() {
            parent_world.inverse() * target_world
        } else {
            target_world
        };
        new_locals.push((tid, decompose_local_mat4_safe(local_mat)));
        updated_ids.push(tid);
    }

    for (tid, tr) in new_locals {
        if let Some(e) = world.hecs_entity(tid) {
            let _ = world.ecs.insert_one(e, tr);
        }
    }

    world.rebuild_children_and_transforms();
    updated_ids
}

fn load_scene_into_state(
    path: &Path,
    reloader: &mut SceneHotReloader,
) -> Result<EngineState, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "ron" || ext == "json" {
        let doc = SceneDoc::load_from_path(path)?;
        reloader.watch(path.to_path_buf());
        Ok(EngineState::from_world(doc.to_world()))
    } else {
        let mut assets = AssetServer::new();
        let world = world_from_external_splat_file(path, &mut assets)?;
        reloader.clear();
        Ok(EngineState::from_world_and_assets(world, assets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::IpcServer;
    use engine_gpu::context::GpuContext;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn spxg_v2_startup_streaming_loads_coarse_then_subdivides_to_full_lod0() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let tmp = std::env::temp_dir().join(format!(
            "splax_spxg_v2_stream_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Build two SPXG v2 assets (8,192 + 4,096 leaf splats) to exercise multi-entity streaming!
        let make_world = |n: usize, x_off: f32| {
            let mut splats = Vec::with_capacity(n);
            for i in 0..n {
                let x = x_off + (i % 32) as f32 * 0.25;
                let y = ((i / 32) % 16) as f32 * 0.25;
                let z = (i / 512) as f32 * 0.25;
                splats.push(SplatGpu::new(
                    Vec3::new(x, y, z),
                    0.95,
                    [0.015, 0.0, 0.0, 0.015, 0.0, 0.015],
                    [210, 175, 130],
                    0,
                    1,
                    FootprintShape::HardDisc,
                    0,
                    Vec3::Y,
                    engine_splat::types::AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
            let mut wb = engine_splat::types::WorldBuffer::from_splats("stream_mesh", splats);
            wb.materials = vec![engine_splat::types::MaterialGpu::default(); 2];
            wb
        };

        let p1 = tmp.join("part_a.spxg2");
        let p2 = tmp.join("part_b.spxg2");
        let s1 = engine_assets::spxg_v2::save_spxg_v2(
            &p1,
            &make_world(8192, -4.0),
            engine_splat::chunk_lod::ChunkLodConfig::default(),
        )
        .unwrap();
        let s2 = engine_assets::spxg_v2::save_spxg_v2(
            &p2,
            &make_world(4096, 4.0),
            engine_splat::chunk_lod::ChunkLodConfig::default(),
        )
        .unwrap();

        let scene_path = tmp.join("stream_scene.ron");
        let mut world = GameWorld::new(engine_ecs::world::SceneMeta::default());
        let e1 = world.spawn_blueprint(EntityBlueprint {
            name: "PartA".into(),
            ..Default::default()
        });
        let he1 = world.hecs_entity(e1).unwrap();
        let _ = world.ecs.insert_one(
            he1,
            SplatAssetRefComp {
                source_uri: Some(p1.to_string_lossy().replace('\\', "/")),
                stylize_pixel: true,
                ..Default::default()
            },
        );
        // Include fallback ProceduralSdfComp just like bistro_showcase.ron / sponza_showcase.ron!
        let _ = world.ecs.insert_one(
            he1,
            ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 1.0 },
                op: CsgOp::Union,
                ..Default::default()
            },
        );
        let e2 = world.spawn_blueprint(EntityBlueprint {
            name: "PartB".into(),
            ..Default::default()
        });
        let he2 = world.hecs_entity(e2).unwrap();
        let _ = world.ecs.insert_one(
            he2,
            SplatAssetRefComp {
                source_uri: Some(p2.to_string_lossy().replace('\\', "/")),
                stylize_pixel: true,
                ..Default::default()
            },
        );
        let doc = SceneDoc::from_world(&world);
        doc.save_ron(&scene_path).unwrap();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            180,
            Some(&scene_path),
        );

        let st0 = host.spxg_stream_stats().clone();
        assert!(st0.active, "SPXG v2 streaming must activate on pure .spxg2 scenes (even with fallback sdf)");
        assert_eq!(st0.stream_count, 2);
        assert_eq!(st0.coarse_splats, s1.coarse_splat_count + s2.coarse_splat_count);
        assert_eq!(st0.leaf_splats, 8192 + 4096);
        assert!(st0.coarse_splats < st0.leaf_splats, "initial frame must upload ONLY coarse root splats");
        let gen_after_coarse = host.pool.generation;

        // Pump via tick_frame until all fine LOD pages finish streaming!
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !host.spxg_stream_stats().complete && std::time::Instant::now() < deadline {
            host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
            if !host.spxg_stream_stats().complete {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let st1 = host.spxg_stream_stats().clone();
        assert!(st1.complete, "streaming must reach 100% completion: {st1:?}");
        assert_eq!(st1.resident_chunks, s1.total_chunks + s2.total_chunks);
        assert_eq!(st1.resident_splats, s1.total_splats_all_lods + s2.total_splats_all_lods);
        assert_eq!(
            host.pool.generation, gen_after_coarse,
            "streaming must NEVER reallocate GPU pool buffers during fine LOD upload"
        );
        // Every parent cluster must now carry CLUSTER_FLAG_SUBDIVIDED!
        let subdivided_on_gpu = host
            .pool
            .clusters_cpu
            .iter()
            .filter(|c| (c.flags() & engine_gpu::splat_pool::CLUSTER_FLAG_SUBDIVIDED) != 0)
            .count();
        assert_eq!(
            subdivided_on_gpu as u32, st1.subdivided_parents,
            "GPU cluster flags must match subdivided parent count"
        );
        assert!(subdivided_on_gpu > 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn instanced_spxg_v2_streaming_shares_geometry_blas_and_renders_all_instances() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::types::{FootprintShape, SplatGpu, WorldBuffer};

        let tmp = std::env::temp_dir().join(format!(
            "splax_instanced_spxg_v2_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let make_tower = |n: usize| -> WorldBuffer {
            let mut splats = Vec::with_capacity(n);
            for i in 0..n {
                let fx = ((i % 16) as f32) * 0.18 - 1.35;
                let fy = (((i / 16) % 16) as f32) * 0.18;
                let fz = (((i / 256) % 16) as f32) * 0.18 - 1.35;
                splats.push(SplatGpu::new(
                    Vec3::new(fx, fy, fz),
                    0.96,
                    [0.04, 0.0, 0.0, 0.04, 0.0, 0.04],
                    [235, 130, 50],
                    0,
                    1,
                    FootprintShape::HardDisc,
                    0,
                    Vec3::Y,
                    engine_splat::types::AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
            WorldBuffer::from_splats("tower_mesh", splats)
        };

        let asset_path = tmp.join("tower.spxg2");
        let scene_path = tmp.join("instanced_grid.ron");
        let stats_single = engine_assets::spxg_v2::save_spxg_v2(
            &asset_path,
            &make_tower(4096),
            engine_splat::chunk_lod::ChunkLodConfig::default(),
        )
        .unwrap();

        let mut world = GameWorld::new(SceneMeta {
            name: "InstancedGridTest".into(),
            ..Default::default()
        });
        let uri_str = asset_path.to_string_lossy().replace('\\', "/");
        let mut first_eid = EntityId(0);
        for gx in 0..4 {
            for gz in 0..4 {
                let eid = world.spawn_blueprint(EntityBlueprint {
                    name: format!("Tower_{gx}_{gz}"),
                    transform: Transform {
                        pos: [(gx as f32 - 1.5) * 8.0, 0.0, (gz as f32 - 1.5) * 8.0],
                        ..Default::default()
                    },
                    ..Default::default()
                });
                if first_eid.0 == 0 {
                    first_eid = eid;
                }
                let he = world.hecs_entity(eid).unwrap();
                let _ = world.ecs.insert_one(
                    he,
                    SplatAssetRefComp {
                        source_uri: Some(uri_str.clone()),
                        stylize_pixel: false,
                        ..Default::default()
                    },
                );
            }
        }
        SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            180,
            Some(&scene_path),
        );

        let st0 = host.spxg_stream_stats().clone();
        assert!(st0.active && st0.instanced_geometry, "Instanced SPXG v2 streaming must activate");
        assert_eq!(st0.stream_count, 1, "16 references to 1 asset must open only 1 unique source stream");
        assert_eq!(st0.logical_stream_references, 16);
        assert_eq!(st0.coarse_splats, stats_single.coarse_splat_count);
        assert_eq!(st0.leaf_splats, 4096 * 16);
        assert_eq!(st0.physical_leaf_splats, 4096);
        assert!(host.pool.is_instanced_geometry());
        assert_eq!(host.pool.unique_source_count(), 1);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !host.spxg_stream_stats().complete && std::time::Instant::now() < deadline {
            host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
            if !host.spxg_stream_stats().complete {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let st1 = host.spxg_stream_stats().clone();
        assert!(st1.complete, "Instanced streaming must finish cleanly: {st1:?}");
        assert_eq!(
            host.pool.splat_count, stats_single.total_splats_all_lods,
            "Physical rest_splats_buf must hold ONLY 1 copy of unique source geometry"
        );
        assert_eq!(
            host.pool.logical_splat_count,
            stats_single.total_splats_all_lods * 16,
            "Logical splat count must track all 16 instances"
        );
        assert_eq!(
            host.pool.unique_blas_clusters(),
            stats_single.total_chunks,
            "Shadow BVH BLAS sub-clusters must be deduplicated 16x across identical instances"
        );

        // Moving 1 instanced building must do O(1) 96B instance write with ZERO geometry re-upload!
        let uploads_before = host.pool.splat_upload_count();
        let writes_before = host.pool.instance_write_count();
        let _ = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: first_eid,
                patch: engine_ecs::world::EntityPatch {
                    transform: Some(Transform {
                        pos: [-12.0, 2.0, -12.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        );
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        assert_eq!(host.pool.splat_upload_count(), uploads_before);
        assert!(host.pool.instance_write_count() > writes_before);

        // Render via headless shot and verify multiple separated instances actually render on screen!
        host.state.camera.target = glam::Vec3::new(0.0, 1.0, 0.0);
        host.state.camera.distance = 36.0;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.75;
        host.renderer.ensure_virtual_size(&gpu.device, 320, 180, 1);
        let eff_cam = host.effective_camera();
        let eff_settings = host.effective_render_settings();
        let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            0.0,
            1,
        );
        assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        let half_w = (w as usize) / 2;
        let mut left_orange = 0usize;
        let mut right_orange = 0usize;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 4;
                if rgba[i] > 120 && rgba[i] > rgba[i + 2].saturating_add(20) {
                    if x < half_w {
                        left_orange += 1;
                    } else {
                        right_orange += 1;
                    }
                }
            }
        }
        assert!(
            left_orange > 100 && right_orange > 100,
            "Instanced render must draw towers across both halves of the viewport (w={w}, h={h}, left={left_orange}, right={right_orange})"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn two_level_cull_and_deferred_small_modular_scene_render_cleanly() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::types::{FootprintShape, SplatGpu, WorldBuffer};

        let tmp = std::env::temp_dir().join(format!(
            "splax_phase3_modular_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let make_box = |name: &str, n: usize, rgb: [u8; 3]| -> WorldBuffer {
            let mut splats = Vec::with_capacity(n);
            for i in 0..n {
                let fx = ((i % 16) as f32) * 0.16 - 1.2;
                let fy = (((i / 16) % 16) as f32) * 0.16;
                let fz = (((i / 256) % 16) as f32) * 0.16 - 1.2;
                splats.push(SplatGpu::new(
                    Vec3::new(fx, fy, fz),
                    0.96,
                    [0.04, 0.0, 0.0, 0.04, 0.0, 0.04],
                    rgb,
                    0,
                    1,
                    FootprintShape::HardDisc,
                    0,
                    Vec3::Y,
                    engine_splat::types::AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
            WorldBuffer::from_splats(name, splats)
        };

        // 10 unique SPXG v2 sources: 8 small props (<= 1,536 splats) + 2 larger towers (4,096 splats),
        // instanced across 20 entities -> triggers DeferredSmallLeaf + Parallel Open + Two-Level Culling!
        let mut uris = Vec::new();
        for s in 0..8 {
            let p = tmp.join(format!("prop_{s}.spxg2"));
            let n = 512 + (s % 4) * 256; // 512..1280 splats
            engine_assets::spxg_v2::save_spxg_v2(
                &p,
                &make_box(&format!("prop_{s}"), n, [60, 210, 90]),
                engine_splat::chunk_lod::ChunkLodConfig::default(),
            )
            .unwrap();
            uris.push(p.to_string_lossy().replace('\\', "/"));
        }
        for b in 0..2 {
            let p = tmp.join(format!("tower_{b}.spxg2"));
            engine_assets::spxg_v2::save_spxg_v2(
                &p,
                &make_box(&format!("tower_{b}"), 4096, [235, 130, 50]),
                engine_splat::chunk_lod::ChunkLodConfig::default(),
            )
            .unwrap();
            uris.push(p.to_string_lossy().replace('\\', "/"));
        }

        let scene_path = tmp.join("modular_city.ron");
        let mut world = GameWorld::new(SceneMeta::default());
        for i in 0..20usize {
            let uri = &uris[i % uris.len()];
            let gx = (i % 5) as f32 * 6.0 - 12.0;
            let gz = (i / 5) as f32 * 6.0 - 9.0;
            let eid = world.spawn_blueprint(EntityBlueprint {
                name: format!("Mod_{i}"),
                transform: Transform {
                    pos: [gx, 0.0, gz],
                    ..Default::default()
                },
                ..Default::default()
            });
            let he = world.hecs_entity(eid).unwrap();
            let _ = world.ecs.insert_one(
                he,
                SplatAssetRefComp {
                    source_uri: Some(uri.clone()),
                    stylize_pixel: false,
                    ..Default::default()
                },
            );
        }
        SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            180,
            Some(&scene_path),
        );

        let st0 = host.spxg_stream_stats().clone();
        assert!(st0.active && st0.instanced_geometry);
        assert_eq!(st0.stream_count, 10);
        assert_eq!(st0.logical_stream_references, 20);
        assert_eq!(
            st0.deferred_small_sources, 8,
            "All 8 small SPXG sources in >=8-source scene must use DeferredSmallLeaf"
        );
        let coarse_ratio = st0.logical_coarse_splats as f32 / st0.leaf_splats.max(1) as f32;
        assert!(
            coarse_ratio < 0.10,
            "DeferredSmallLeaf must keep Frame-0 coarse/leaf < 10% (got {:.1}%)",
            coarse_ratio * 100.0
        );
        assert!(host.pool.is_instance_cull_ready());
        assert_eq!(host.pool.instance_cull_count(), 20);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !host.spxg_stream_stats().complete && std::time::Instant::now() < deadline {
            host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 180);
            if !host.spxg_stream_stats().complete {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let st1 = host.spxg_stream_stats().clone();
        assert!(st1.complete, "Modular streaming must complete cleanly: {st1:?}");

        // Render front-facing frame with Two-Level Instance -> Cluster culling active and verify
        // both green small props AND orange towers appear on screen!
        host.state.camera.target = glam::Vec3::new(0.0, 1.0, 0.0);
        host.state.camera.distance = 34.0;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.72;
        host.renderer.ensure_virtual_size(&gpu.device, 320, 180, 1);
        let eff_cam = host.effective_camera();
        let eff_settings = host.effective_render_settings();
        let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            0.0,
            1,
        );
        let mut orange_px = 0usize;
        let mut green_px = 0usize;
        for px in rgba.chunks_exact(4) {
            if px[0] > 120 && px[0] > px[2].saturating_add(20) && px[0] > px[1] {
                orange_px += 1;
            }
            if px[1] > 120 && px[1] > px[0].saturating_add(20) && px[1] > px[2].saturating_add(20) {
                green_px += 1;
            }
        }
        assert!(
            orange_px > 50 && green_px > 50,
            "Two-level culled render must show both deferred small green props and orange towers (w={w}, h={h}, orange={orange_px}, green={green_px})"
        );

        // Offscreen camera must render cleanly with 0 geometry pixels and no GPU validation errors.
        host.state.camera.target = glam::Vec3::new(5000.0, 1.0, 0.0);
        let off_cam = host.effective_camera();
        let (_ow, _oh, off_rgba) = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &off_cam,
            &eff_settings,
            0.0,
            1,
        );
        let off_geo = off_rgba
            .chunks_exact(4)
            .filter(|px| {
                (px[0] > 120 && px[0] > px[2].saturating_add(20) && px[0] > px[1])
                    || (px[1] > 120 && px[1] > px[0].saturating_add(20) && px[1] > px[2].saturating_add(20))
            })
            .count();
        assert_eq!(off_geo, 0, "Offscreen camera must cull all instances cleanly");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn edit_play_rollback_and_rpc_dispatch_in_process() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            None,
        );
        host.install_test_samples();

        let disc = host
            .handle_rpc(&gpu.device, &gpu.queue, "rpc.discover", serde_json::Value::Null)
            .unwrap();
        assert_eq!(disc["version"], 1);

        // Enter Play mode via RPC
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "set_sim_control", "control": "play" }),
        )
        .unwrap();
        assert_eq!(host.mode, EngineMode::Play { paused: false });
        assert!(host.pool.use_live);

        // Step deterministic frames while paused
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "set_sim_control", "control": "pause" }),
        )
        .unwrap();
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "step_sim", "frames": 5, "dt": null }),
        )
        .unwrap();
        let ticks = host.tick_frame(&gpu.device, &gpu.queue, 0.016, 480, 300);
        assert_eq!(ticks, 5);
        assert_eq!(host.clock.tick_count, 5);

        // Stop -> O(1) rollback back to Edit mode & rest buffer
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "set_sim_control", "control": "stop" }),
        )
        .unwrap();
        assert_eq!(host.mode, EngineMode::Edit);
        assert!(!host.pool.use_live);
        assert!(host.play_world.is_none());
        assert_eq!(host.clock.tick_count, 0);
    }

    #[test]
    fn live_ipc_jsonrpc_roundtrip_and_edit_play_rollback() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            None,
        );
        host.install_test_samples();

        let server = match IpcServer::start("test-studio", "Floating Island", Arc::new(|| {}), false) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Skipping loopback TCP test (bind restricted): {e}");
                return;
            }
        };
        let endpoint = server.descriptor.endpoint.clone();
        let token = server.descriptor.token.clone();

        let client_handle = thread::spawn(move || -> Result<(), String> {
            let call = |method: &str, params: serde_json::Value| -> Result<serde_json::Value, String> {
                let body = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": method,
                    "params": params,
                });
                let resp = ureq::post(&endpoint)
                    .set("Authorization", &format!("Bearer {token}"))
                    .send_json(body)
                    .map_err(|e| format!("{e}"))?;
                resp.into_json().map_err(|e| format!("{e}"))
            };

            let disc = match call("rpc.discover", serde_json::Value::Null) {
                Ok(v) => v,
                Err(e) if e.contains("10013") || e.contains("PermissionDenied") => {
                    return Err("SANDBOX_LOOPBACK_DENIED".to_string());
                }
                Err(e) => return Err(e),
            };
            assert_eq!(disc["result"]["version"], 1);

            let play_resp = call(
                "engine.exec",
                serde_json::json!({ "type": "set_sim_control", "control": "play" }),
            )?;
            assert!(play_resp["result"]["command_id"].as_u64().is_some());

            let metrics = call(
                "engine.query",
                serde_json::json!({ "type": "runtime_metrics" }),
            )?;
            assert_eq!(metrics["result"]["mode"], "PLAY");

            let stop_resp = call(
                "engine.exec",
                serde_json::json!({ "type": "set_sim_control", "control": "stop" }),
            )?;
            assert!(stop_resp["result"]["command_id"].as_u64().is_some());

            let metrics2 = call(
                "engine.query",
                serde_json::json!({ "type": "runtime_metrics" }),
            )?;
            assert_eq!(metrics2["result"]["mode"], "EDIT");
            Ok(())
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !client_handle.is_finished() && std::time::Instant::now() < deadline {
            host.drain_rpc(&gpu.device, &gpu.queue, &server.rx, 8);
            thread::sleep(Duration::from_millis(5));
        }
        match client_handle.join().expect("client thread panic") {
            Ok(()) => {
                assert_eq!(host.mode, EngineMode::Edit);
                assert!(!host.pool.use_live);
            }
            Err(e) if e == "SANDBOX_LOOPBACK_DENIED" => {
                eprintln!("Loopback HTTP connect blocked by sandbox; re-run unsandboxed to verify TCP wire.");
            }
            Err(e) => panic!("Live IPC client failed: {e}"),
        }
    }

    #[test]
    fn mpm_playground_play_step_stats_and_rollback() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();

        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "load_preset", "name": "mpm_playground" }),
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 1500);
        assert_eq!(host.mpm.rigid_body_count(), 2);
        assert_eq!(host.mpm.cloth_sheet_count(), 1);

        // Enter play & step 8 frames through host encoder
        host.enter_play();
        host.pause_play();
        host.step_sim(8, Some(1.0 / 60.0));
        let ticks = host.tick_frame(&gpu.device, &gpu.queue, 0.016, 320, 200);
        assert_eq!(ticks, 8);

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mpm_rt_dummy"),
            size: wgpu::Extent3d {
                width: 320,
                height: 200,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = dummy.create_view(&Default::default());
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);

        let stats = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.physics_stats",
                serde_json::Value::Null,
            )
            .unwrap();
        assert_eq!(stats["nan_count"], 0);
        assert!(stats["avg_speed"].as_f64().unwrap() > 0.05);

        host.stop_play();
        assert_eq!(host.mode, EngineMode::Edit);
        assert!(!host.pool.use_live);

        // Regression test: back-to-back RPCs starting from Edit mode (ApplyImpulse -> StepSim -> physics_stats)
        // must preserve the impulse across deferred reset_to_rest and step synchronously without tick_frame().
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({
                "type": "apply_impulse",
                "pos": [0.0, 0.8, 0.0],
                "impulse": [0.0, 8.0, 0.0],
                "radius": 3.0
            }),
        )
        .unwrap();
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "step_sim", "frames": 4, "dt": null }),
        )
        .unwrap();
        let post_stats = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.physics_stats",
                serde_json::Value::Null,
            )
            .unwrap();
        assert_eq!(host.clock.tick_count, 4);
        assert_eq!(post_stats["nan_count"], 0);
        assert!(
            post_stats["max_speed"].as_f64().unwrap() > 2.5,
            "expected queued impulse to impart velocity across Edit->StepSim transition, got {:?}",
            post_stats
        );
    }

    #[test]
    fn gpu_instancing_exact_entity_pick_and_zero_rebake_transform_active() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};
        use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
        use engine_splat::sdf::{CsgOp, SdfShape};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();

        // Build a scene with 2 standalone spheres sharing the EXACT SAME procedural SDF & outline_group_id=1
        // so only exact 64-bit GPU EntityId picking can distinguish them!
        let mut world = GameWorld::new(SceneMeta {
            name: "InstancingTest".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let sdf = ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.65 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 1.0,
            anisotropy: 0.25,
            jitter: 0.0,
        };
        let mat = PixelMaterialComp {
            color: [230, 80, 70],
            outline_group_id: 1, // Deliberately identical kind_id!
            ..Default::default()
        };
        let id_left = world.spawn_blueprint(EntityBlueprint { name: "LeftSphere".into(),
transform: Transform {
                pos: [-1.4, 0.0, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(sdf.clone())).with_comp("material", &(mat.clone())));
        let id_right = world.spawn_blueprint(EntityBlueprint { name: "RightSphere".into(),
transform: Transform {
                pos: [1.4, 0.0, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(sdf)).with_comp("material", &(mat)));
        let doc = SceneDoc::from_world(&world);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc,
                reframe: false,
            },
            None,
        )
        .unwrap();

        // Point camera straight along -Z at origin (front view)
        host.state.camera.target = glam::Vec3::ZERO;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.0;
        host.state.camera.distance = 6.5;
        host.state.settings.pixel_scale = 2;
        host.tick_frame(&gpu.device, &gpu.queue, 0.016, 320, 240);

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inst_test_rt"),
            size: wgpu::Extent3d {
                width: 320,
                height: 240,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = dummy.create_view(&Default::default());
        let render_once = |h: &mut EngineHost| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            h.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
            gpu.queue.submit(Some(enc.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        };

        render_once(&mut host);
        let (vw, vh) = host.renderer.virtual_size();
        // Project world positions of LeftSphere and RightSphere to virtual pixel coordinates
        let (uv_left, _) = host
            .state
            .camera
            .world_to_screen_uv(glam::Vec3::new(-1.4, 0.0, 0.0), vw, vh)
            .unwrap();
        let (uv_right, _) = host
            .state
            .camera
            .world_to_screen_uv(glam::Vec3::new(1.4, 0.0, 0.0), vw, vh)
            .unwrap();
        let pick_l = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_left.x * vw as f32) as u32,
            (uv_left.y * vh as f32) as u32,
        );
        let pick_r = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_right.x * vw as f32) as u32,
            (uv_right.y * vh as f32) as u32,
        );
        assert!(pick_l.hit, "LeftSphere should be hit");
        assert!(pick_r.hit, "RightSphere should be hit");
        assert_eq!(pick_l.entity_id, id_left.0, "exact EntityId pick for LeftSphere");
        assert_eq!(pick_r.entity_id, id_right.0, "exact EntityId pick for RightSphere");
        assert_ne!(pick_l.entity_id, pick_r.entity_id);

        // Now verify ZERO re-bake AND ZERO rest_splats_buf re-upload on Transform move + Active toggle!
        let bakes_before = host.state.assets.bake_count();
        let uploads_before = host.pool.splat_upload_count();
        let inst_writes_before = host.pool.instance_write_count();

        // 1. Move RightSphere to origin (0, 0, 0)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: id_right,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [0.0, 0.0, 0.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        // 2. Hide LeftSphere via Active = false
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: id_left,
                patch: EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();

        assert_eq!(
            host.state.assets.bake_count(),
            bakes_before,
            "Transform + Active edits must incur ZERO CPU SDF bakes"
        );
        assert_eq!(
            host.pool.splat_upload_count(),
            uploads_before,
            "Transform + Active edits must incur ZERO rest_splats_buf uploads"
        );
        assert!(
            host.pool.instance_write_count() >= inst_writes_before + 2,
            "Expected O(1) 96B GPU instance updates"
        );

        render_once(&mut host);
        // LeftSphere's old pixel must now be empty (culled on GPU!)
        let pick_l_after = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_left.x * vw as f32) as u32,
            (uv_left.y * vh as f32) as u32,
        );
        assert!(!pick_l_after.hit, "Inactive LeftSphere must be culled on GPU");

        // Center pixel must now hit RightSphere!
        let pick_center = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(pick_center.hit, "Moved RightSphere must be hit at center");
        assert_eq!(pick_center.entity_id, id_right.0);

        // 3. Re-enable LeftSphere (false -> true) — STILL zero rebakes and zero splat uploads!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: id_left,
                patch: EntityPatch {
                    active: Some(true),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), bakes_before);
        assert_eq!(host.pool.splat_upload_count(), uploads_before);
        render_once(&mut host);
        let pick_l_restored = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_left.x * vw as f32) as u32,
            (uv_left.y * vh as f32) as u32,
        );
        assert!(pick_l_restored.hit, "Re-enabled LeftSphere must render again");
        assert_eq!(pick_l_restored.entity_id, id_left.0);
    }

    #[test]
    fn gpu_instancing_edge_cases_inactive_csg_small_scale_normals_and_batch_rollback() {
        use engine_render_config::render_settings::{AnimMode, FootprintShape};
        use engine_ecs::components::{CsgGroupComp, SplatAssetRefComp, Transform};
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};
        use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
        use engine_splat::sdf::{CsgOp, SdfShape};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();
        host.state.camera.target = Vec3::ZERO;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.0;
        host.state.camera.distance = 5.0;
        host.state.settings.pixel_scale = 2;
        host.tick_frame(&gpu.device, &gpu.queue, 0.016, 320, 240);

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inst_edge_rt"),
            size: wgpu::Extent3d {
                width: 320,
                height: 240,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = dummy.create_view(&Default::default());
        let render_once = |h: &mut EngineHost| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            h.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
            gpu.queue.submit(Some(enc.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        };

        // 1. Inactive CsgGroupComp loaded inactive -> must survive full sync & appear on active=true with 0 rebakes!
        let mut world = GameWorld::new(SceneMeta {
            name: "EdgeCases".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let group_id = world.spawn_blueprint(EntityBlueprint { name: "HiddenGroup".into(),
active: false,
..Default::default() }.with_comp("csg_group", &(CsgGroupComp { resolution: None })));
        let _child_id = world.spawn_blueprint(EntityBlueprint { name: "GroupBall".into(),
parent: Some(group_id),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.7 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 1.0,
                anisotropy: 0.25,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp {
                color: [90, 210, 140],
                outline_group_id: 3,
                ..Default::default()
            })));
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: false,
            },
            None,
        )
        .unwrap();
        let (vw, vh) = host.renderer.virtual_size();
        render_once(&mut host);
        let p_hidden = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(!p_hidden.hit, "Initially inactive CsgGroupComp must be culled");

        let bakes = host.state.assets.bake_count();
        let uploads = host.pool.splat_upload_count();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: group_id,
                patch: EntityPatch {
                    active: Some(true),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), bakes);
        assert_eq!(host.pool.splat_upload_count(), uploads);
        render_once(&mut host);
        let p_shown = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(p_shown.hit, "Re-activated CsgGroupComp must appear!");
        assert_eq!(p_shown.entity_id, group_id.0);
        assert_eq!(p_shown.kind_id, 3);

        // 2. Stale bounds fix + Failed execute_batch rollback must NOT corrupt pool_splats_cpu / AabbQuery!
        host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            "MoveAndFrame",
            vec![
                EngineCommand::PatchEntity {
                    id: group_id,
                    patch: EntityPatch {
                        transform: Some(Transform {
                            pos: [3.0, 0.0, 0.0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                },
                EngineCommand::FrameCamera,
            ],
        )
        .unwrap();
        assert!(
            (host.state.baked_world.center().x - 3.0).abs() < 0.25,
            "bounds_min/max must refresh on SYNC_INSTANCES"
        );
        assert!(
            (host.state.camera.target.x - 3.0).abs() < 0.25,
            "FrameCamera after SYNC_INSTANCES move must frame new location"
        );

        let fail_res = host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            "WillRollback",
            vec![
                EngineCommand::PatchEntity {
                    id: group_id,
                    patch: EntityPatch {
                        transform: Some(Transform {
                            pos: [-5.0, 0.0, 0.0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                },
                EngineCommand::DeleteEntity {
                    id: EntityId(999_999),
                },
            ],
        );
        assert!(fail_res.is_err());
        let aabb = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::json!({
                    "type": "aabb_query",
                    "min": [2.0, -1.5, -1.5],
                    "max": [4.0, 1.5, 1.5]
                }),
            )
            .unwrap();
        assert!(
            aabb["splat_count"].as_u64().unwrap() > 10,
            "Failed execute_batch must not double-transform or corrupt pool_splats_cpu: {aabb:?}"
        );

        // 3. Small-scale (0.02) + reflection (-0.02 on X) GPU normal accuracy & external material override zero-rebake!
        let big_local = SplatGpu::new(
            Vec3::ZERO,
            1.0,
            [900.0, 0.0, 0.0, 900.0, 0.0, 900.0], // scaled by 0.02 -> radius ~0.6 in world space
            [200, 120, 80],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            Vec3::new(0.0, 0.0, 1.0), // Facing +Z (toward camera), NOT +Y!
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let aid = host.state.assets.insert_raw(
            "tiny_scale_asset",
            Some("virtual://tiny_scale.splat".into()),
            vec![big_local],
        );
        let mut w2 = GameWorld::new(SceneMeta::default());
        let ext_id = w2.spawn_blueprint(EntityBlueprint { name: "TinyScaledExt".into(),
transform: Transform {
                pos: [0.0, 0.0, 0.0],
                rot_deg: [0.0; 3],
                scale: [-0.02, 0.02, 0.02], // Tiny uniform scale + X reflection
            },
..Default::default() }.with_comp("splat_asset", &(SplatAssetRefComp {
                asset: aid,
                source_uri: Some("virtual://tiny_scale.splat".into()),
                ..Default::default()
            })));
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&w2),
                reframe: false,
            },
            None,
        )
        .unwrap();
        host.state.camera.target = Vec3::ZERO;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.0;
        host.state.camera.distance = 4.0;
        render_once(&mut host);
        let p_tiny = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(p_tiny.hit, "Tiny scaled external splat must render");
        assert_eq!(p_tiny.entity_id, ext_id.0);
        assert!(
            p_tiny.world_normal[2] > 0.9 && p_tiny.world_normal[1].abs() < 0.2,
            "Small-scale normal must remain +Z instead of flattening to +Y: {:?}",
            p_tiny.world_normal
        );

        // Add/edit/remove PixelMaterialComp on external SplatAssetRefComp -> 0 rebakes & 0 splat uploads!
        let b2 = host.state.assets.bake_count();
        let u2 = host.pool.splat_upload_count();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: ext_id,
                patch: EntityPatch::default().with_set("material", &(PixelMaterialComp {
                        color: [10, 240, 20],
                        outline_group_id: 9,
                        tint_override: true,
                        ..Default::default()
                    })),
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), b2);
        assert_eq!(host.pool.splat_upload_count(), u2);
        render_once(&mut host);
        let p_mat = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert_eq!(p_mat.kind_id, 9, "GPU material override must update outline_group_id");
        let aabb_mat = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::json!({
                    "type": "aabb_query",
                    "min": [-1.0, -1.0, -1.0],
                    "max": [1.0, 1.0, 1.0]
                }),
            )
            .unwrap();
        assert_eq!(aabb_mat["kind_counts"]["9"], 1);
    }

    #[test]
    fn stage_c_schedule_zero_double_bake_and_mpm_asset_cache() {
        use engine_ecs::components::{MpmBodyComp, MpmMaterialKind, Transform};
        use engine_ecs::world::EntityPatch;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();
        // Initial construction runs AssetSyncStage ONCE (zero double-bake!)
        assert_eq!(host.schedule.metrics.asset_sync_runs, 1);
        assert_eq!(host.schedule.metrics.instance_sync_runs, 0);

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "floating_island".into(),
            },
            None,
        )
        .unwrap();

        // Standalone entity Transform + Active edits run InstanceSyncStage ONLY (0 AssetSyncStage runs, 0 CPU bakes!)
        let root_id = host.state.world.entity_ids()[0];
        let bakes_0 = host.state.assets.bake_count();
        let asset_runs_0 = host.schedule.metrics.asset_sync_runs;
        let inst_runs_0 = host.schedule.metrics.instance_sync_runs;

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: root_id,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [0.5, 0.2, 0.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: root_id,
                patch: EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), bakes_0);
        assert_eq!(host.schedule.metrics.asset_sync_runs, asset_runs_0);
        assert_eq!(host.schedule.metrics.instance_sync_runs, inst_runs_0 + 2);

        // Load MPM playground -> builds MPM ONCE via AssetServer (caching both surface & interior fill!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "mpm_playground".into(),
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 1500);
        let bakes_after_mpm = host.state.assets.bake_count();

        // Find the Elastic jelly sphere and move it -> MPM rebuilds via AssetServer cache with ZERO new SDF bakes!
        let elastic_id = host
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                host.state
                    .world
                    .hecs_entity(id)
                    .and_then(|e| host.state.world.ecs.get::<&MpmBodyComp>(e).ok())
                    .map(|m| m.material == MpmMaterialKind::Elastic)
                    .unwrap_or(false)
            })
            .expect("elastic body in mpm_playground");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: elastic_id,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [-1.1, 1.8, 0.2],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(
            host.state.assets.bake_count(),
            bakes_after_mpm,
            "Moving MPM body must hit AssetServer cache for BOTH surface and interior particles (0 new bakes)!"
        );
    }

    #[test]
    fn stage_c_external_ply_splat_asset_with_mpm_elastic_falls_30_frames() {
        use engine_render_config::render_settings::{AnimMode, FootprintShape};
        use engine_ecs::components::{MpmBodyComp, MpmMaterialKind, SplatAssetRefComp, Transform};
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::PixelMaterialComp;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();

        // Construct a synthetic external .ply-style 3x3x3 Gaussian cluster (27 splats)
        let mut cluster = Vec::new();
        for iz in -1..=1 {
            for iy in -1..=1 {
                for ix in -1..=1 {
                    cluster.push(SplatGpu::new(
                        Vec3::new(ix as f32 * 0.14, iy as f32 * 0.14, iz as f32 * 0.14),
                        1.0,
                        [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
                        [240, 90, 130],
                        0,
                        4,
                        FootprintShape::HardDisc,
                        0,
                        Vec3::Y,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                }
            }
        }
        let aid = host.state.assets.insert_raw(
            "imported_jelly_prop",
            Some("virtual://imported_jelly.ply".into()),
            cluster,
        );

        let mut world = GameWorld::new(SceneMeta {
            name: "ExternalPlyMpmTest".into(),
            default_res: 0.12,
            ..Default::default()
        });
        world.spawn_blueprint(EntityBlueprint { name: "ImportedPlyElastic".into(),
transform: Transform {
                pos: [0.0, 2.2, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("splat_asset", &(SplatAssetRefComp {
                asset: aid,
                source_uri: Some("virtual://imported_jelly.ply".into()),
                ..Default::default()
            })).with_comp("material", &(PixelMaterialComp {
                color: [240, 90, 130],
                outline_group_id: 4,
                ..Default::default()
            })).with_comp("mpm_body", &(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                youngs_modulus: 600.0,
                ..Default::default()
            })));

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();
        assert_eq!(host.mpm.particle_count(), 27);

        let initial_stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        let y_start = initial_stats.max_y;

        // Step 30 deterministic GPU MPM frames via EngineSchedule
        host.step_sim(30, Some(1.0 / 60.0));
        let stats_json = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.physics_stats",
                serde_json::Value::Null,
            )
            .unwrap();
        assert_eq!(stats_json["nan_count"], 0, "External .ply MPM must have 0 NaNs");
        let y_end = stats_json["max_y"].as_f64().unwrap() as f32;
        assert!(
            y_end < y_start - 0.35,
            "External .ply Elastic cluster must fall under gravity over 30 frames: y_start={y_start}, y_end={y_end}"
        );
        assert!(
            host.schedule.metrics.physics_runs >= 1,
            "RPC physics_stats flush must increment schedule.metrics.physics_runs"
        );
    }

    #[test]
    fn stage_c_standalone_frame_camera_and_failed_batch_preserve_exact_bounds() {
        use engine_render_config::render_settings::{AnimMode, FootprintShape};
        use engine_ecs::components::{SplatAssetRefComp, Transform};
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();

        // Large off-origin external splat asset spanning local [-5, 5]^3, placed at [4, 3, 0]
        let make_pt = |p: Vec3| {
            SplatGpu::new(
                p,
                1.0,
                [0.05, 0.0, 0.0, 0.05, 0.0, 0.05],
                [200, 180, 120],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )
        };
        let aid = host.state.assets.insert_raw(
            "large_ext_prop",
            Some("virtual://large_ext_prop.ply".into()),
            vec![make_pt(Vec3::splat(-5.0)), make_pt(Vec3::splat(5.0))],
        );

        let mut world = GameWorld::new(SceneMeta {
            name: "ExactBoundsTest".into(),
            ..Default::default()
        });
        let ext_id = world.spawn_blueprint(EntityBlueprint { name: "LargeProp".into(),
transform: Transform {
                pos: [4.0, 3.0, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("splat_asset", &(SplatAssetRefComp {
                asset: aid,
                source_uri: Some("virtual://large_ext_prop.ply".into()),
                ..Default::default()
            })));

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();
        let exact_bmin = host.state.bounds_min;
        let exact_bmax = host.state.bounds_max;
        assert!((exact_bmin - Vec3::new(-1.0, -2.0, -5.0)).length() < 1e-3);
        assert!((exact_bmax - Vec3::new(9.0, 8.0, 5.0)).length() < 1e-3);

        // 1. Standalone FrameCamera (e.g. pressing R) must preserve exact GPU bounds & frame [4, 3, 0]!
        host.state.camera.target = Vec3::new(-99.0, 0.0, 0.0);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::FrameCamera,
            None,
        )
        .unwrap();
        assert_eq!(host.state.bounds_min, exact_bmin);
        assert_eq!(host.state.bounds_max, exact_bmax);
        assert!(
            (host.state.camera.target - Vec3::new(4.0, 3.0, 0.0)).length() < 1e-3,
            "FrameCamera must frame exact external asset center, got {:?}",
            host.state.camera.target
        );

        // 2. Failing execute_batch must roll back without clobbering bounds_min/max or baked_world_stale!
        let stale_before = host.state.baked_world_stale;
        let err = host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            "FailingBatch",
            vec![
                EngineCommand::PatchEntity {
                    id: ext_id,
                    patch: EntityPatch {
                        transform: Some(Transform {
                            pos: [50.0, 0.0, 0.0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                },
                EngineCommand::DeleteEntity {
                    id: EntityId(999_999),
                },
            ],
        );
        assert!(err.is_err());
        assert_eq!(host.state.bounds_min, exact_bmin);
        assert_eq!(host.state.bounds_max, exact_bmax);
        assert_eq!(host.state.baked_world_stale, stale_before);
    }

    #[test]
    fn stage_d_directional_light_and_primary_camera_zero_rebake_live_sync() {
        use engine_ecs::components::{CameraComp, DirectionalLightComp, Transform};
        use engine_ecs::world::EntityPatch;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "mpm_playground".into(),
            },
            None,
        )
        .unwrap();

        // Preset includes first-class SunLight & MainCamera entities
        let light_id = host
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                host.state
                    .world
                    .hecs_entity(id)
                    .map(|e| host.state.world.ecs.get::<&DirectionalLightComp>(e).is_ok())
                    .unwrap_or(false)
            })
            .expect("SunLight entity in mpm_playground");
        let cam_id = host
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                host.state
                    .world
                    .hecs_entity(id)
                    .map(|e| host.state.world.ecs.get::<&CameraComp>(e).is_ok())
                    .unwrap_or(false)
            })
            .expect("MainCamera entity in mpm_playground");

        let sun_before = host.effective_render_settings().sun_direction();
        let bakes_before = host.state.assets.bake_count();
        let asset_runs_before = host.schedule.metrics.asset_sync_runs;
        let inst_runs_before = host.schedule.metrics.instance_sync_runs;
        let uploads_before = host.pool.splat_upload_count();

        // Rotate SunLight in an MPM scene -> ZERO bakes, ZERO AssetSync, ZERO InstanceSync, ZERO splat uploads!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: light_id,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [2.8, 3.6, 2.2],
                        rot_deg: [-20.0, 120.0, 0.0],
                        scale: [1.0; 3],
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();

        let sun_after = host.effective_render_settings().sun_direction();
        assert!(
            (sun_before - sun_after).length() > 0.2,
            "Rotating DirectionalLightComp entity must steer effective sun_direction"
        );
        assert_eq!(host.state.assets.bake_count(), bakes_before);
        assert_eq!(host.schedule.metrics.asset_sync_runs, asset_runs_before);
        assert_eq!(host.schedule.metrics.instance_sync_runs, inst_runs_before);
        assert_eq!(host.pool.splat_upload_count(), uploads_before);

        // Primary CameraComp adoption & preview_game_camera toggle
        let (primary_cam, found_id) = host.active_primary_camera().expect("primary camera");
        assert_eq!(found_id, cam_id);
        let eye = primary_cam.eye_position();
        assert!(
            (eye - Vec3::new(6.4, 5.8, 6.4)).length() < 0.05,
            "CameraComp eye must match entity world position, got {eye:?}"
        );
        host.preview_game_camera = true;
        assert!((host.effective_camera().eye_position() - eye).length() < 1e-4);
        assert!(host.adopt_primary_camera());
        assert!((host.state.camera.eye_position() - eye).length() < 1e-4);

        // Play-mode live SunLight edits (rotation + tint + Active=false) must update effective_render_settings()
        // WITHOUT triggering CPU bakes or MPM resets!
        host.enter_play();
        host.pending_mpm_reset = false;
        host.pending_rest_to_live_copy = false;
        let sun_play_before = host.effective_render_settings().sun_direction();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: light_id,
                patch: EntityPatch { transform: Some(Transform {
                        pos: [2.8, 3.6, 2.2],
                        rot_deg: [-60.0, -30.0, 0.0],
                        scale: [1.0; 3],
                    }),
..Default::default() }.with_set("directional_light", &(DirectionalLightComp {
                        color: [1.0, 0.72, 0.45],
                        intensity: 1.15,
                        ambient: 0.25,
                        enabled: true,
                        ..Default::default()
                    })),
            },
            None,
        )
        .unwrap();
        let eff_play = host.effective_render_settings();
        assert!((eff_play.sun_direction() - sun_play_before).length() > 0.2);
        assert!((eff_play.sun_color_srgb[2] - 0.45).abs() < 1e-4);
        assert!(eff_play.to_uniform(1, 1).sun_color[2] < 0.25);
        assert!(!host.pending_mpm_reset, "Play-mode light edit must NOT reset MPM");
        assert_eq!(host.state.assets.bake_count(), bakes_before);

        // Disabling SunLight in Play mode falls back to base RenderSettings live
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: light_id,
                patch: EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert!(host.active_directional_light().is_none());
        assert_eq!(host.effective_render_settings().sun_color_srgb, [1.0, 1.0, 1.0]);
        assert!(!host.pending_mpm_reset);
        host.stop_play();

        // Top-down steep pitch (-90 deg) CameraComp -> OrbitCamera preserves exact eye_position & 45 deg yaw!
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        let mut w_cam = GameWorld::new(SceneMeta::default());
        let rig = w_cam.spawn_blueprint(EntityBlueprint {
            name: "Rig".into(),
            transform: Transform {
                pos: [1.0, 5.0, -2.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [2.0, 2.0, 2.0],
            },
            ..Default::default()
        });
        let _top_cam = w_cam.spawn_blueprint(EntityBlueprint { name: "TopDownCam".into(),
parent: Some(rig),
transform: Transform {
                pos: [0.5, 1.0, 0.0],
                rot_deg: [-90.0, 45.0, 0.0],
                scale: [1.0; 3],
            },
..Default::default() }.with_comp("camera", &(CameraComp {
                focus_distance: 10.0,
                is_primary: true,
                ..Default::default()
            })));
        let expected_eye = Vec3::new(2.0, 7.0, -2.0);
        let (resolved_cam, _) = resolve_primary_camera(&w_cam, &host.state.camera).unwrap();
        assert!(
            (resolved_cam.eye_position() - expected_eye).length() < 1e-3,
            "Top-down clamped CameraComp must keep exact eye_position: got {:?}, expected {:?}",
            resolved_cam.eye_position(),
            expected_eye
        );
        assert!(
            (resolved_cam.yaw - std::f32::consts::FRAC_PI_4).abs() < 1e-3,
            "Top-down CameraComp must preserve 45 deg yaw, got {} rad",
            resolved_cam.yaw
        );

        // Non-uniformly scaled parent rig must never produce NaN or eye drift!
        let mut w_nu = GameWorld::new(SceneMeta::default());
        let nu_rig = w_nu.spawn_blueprint(EntityBlueprint {
            name: "NonUniformRig".into(),
            transform: Transform {
                pos: [1.0, 5.0, -2.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [2.0, 0.5, 3.0],
            },
            ..Default::default()
        });
        let _nu_cam = w_nu.spawn_blueprint(EntityBlueprint { name: "ChildCam".into(),
parent: Some(nu_rig),
transform: Transform {
                pos: [0.5, 2.0, 0.0],
                rot_deg: [-90.0, 45.0, 0.0],
                scale: [1.0; 3],
            },
..Default::default() }.with_comp("camera", &(CameraComp {
                focus_distance: 8.0,
                is_primary: true,
                ..Default::default()
            })));
        let expected_nu_eye = Vec3::new(2.0, 6.0, -2.0);
        let (resolved_nu, _) = resolve_primary_camera(&w_nu, &host.state.camera).unwrap();
        assert!(resolved_nu.yaw.is_finite() && resolved_nu.pitch.is_finite());
        assert!((resolved_nu.eye_position() - expected_nu_eye).length() < 1e-3);
    }

    #[test]
    fn phase3_luau_gas_ability_mpm_impulse_schedule_and_stop_rollback() {
        use engine_ecs::components::{MpmBodyComp, MpmMaterialKind, Transform};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_gas::{
            AbilityDef, AbilitySystemComp, DurationPolicy, GameplayEffectDef,
            GameplayEffectModifier, GameplayTag, ModifierMagnitude, ModifierOp,
        };
        use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
        use engine_splat::sdf::SdfShape;

        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();

        // Register a Luau coroutine GAS ability that waits 0.1s, commits cost+CD, fires an MPM shockwave, and damages nearby targets
        host.scripts.register_inline_module(
            "abilities/p3_slam",
            r#"
            local A = {}
            function A.on_activate(ctx)
                ctx.task.wait_delay(0.10)
                if not ctx.commit_ability() then return end
                local p = ctx.world.get_pos(ctx.owner)
                ctx.physics.apply_impulse(p, { 0, 8.0, 0 }, 3.5)
                local hits = ctx.world.query_radius(p, 3.5, ctx.owner)
                for _, tid in ipairs(hits) do
                    ctx.gas.apply_effect(tid, {
                        id = "GE.P3Damage",
                        policy = "Instant",
                        modifiers = { { attr = "Health", op = "Add", value = -30.0 } },
                    })
                    ctx.gas.apply_effect(tid, {
                        id = "GE.P3Stun",
                        duration = 2.0,
                        granted_tags = { "State.Debuff.Stun" },
                    })
                end
            end
            return A
            "#,
        );

        let mut w = GameWorld::new(SceneMeta {
            name: "Phase3GasMpmTest".into(),
            default_res: 0.15,
            ..Default::default()
        });
        let mut hero_asc = AbilitySystemComp::combat_starter(100.0, 60.0, 20.0);
        hero_asc.grant_ability(AbilityDef {
            id: "Ability.P3Slam".into(),
            script_module: Some("abilities/p3_slam".into()),
            input_key: Some("1".into()),
            activation_blocked_tags: vec![GameplayTag::new("Cooldown.P3Slam")],
            cost_effect: Some(GameplayEffectDef {
                id: "GE.Cost".into(),
                duration_policy: DurationPolicy::Instant,
                modifiers: vec![GameplayEffectModifier {
                    attribute: "Mana".into(),
                    op: ModifierOp::Add,
                    magnitude: ModifierMagnitude::ScalableFloat { value: -25.0 },
                }],
                ..Default::default()
            }),
            cooldown_effect: Some(GameplayEffectDef {
                id: "GE.CD".into(),
                duration_policy: DurationPolicy::Duration(3.0),
                granted_tags: vec![GameplayTag::new("Cooldown.P3Slam")],
                ..Default::default()
            }),
            ..Default::default()
        });
        let hero = w.spawn_blueprint(EntityBlueprint { name: "Hero".into(),
transform: Transform {
                pos: [0.0, 0.8, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.35 },
                ..Default::default()
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("ability_system", &(hero_asc)));
        let jelly = w.spawn_blueprint(EntityBlueprint { name: "JellyTarget".into(),
transform: Transform {
                pos: [1.0, 0.8, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.38 },
                ..Default::default()
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("mpm_body", &(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                fill_interior: true,
                ..Default::default()
            })).with_comp("ability_system", &(AbilitySystemComp::combat_starter(100.0, 0.0, 0.0))));

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&w),
                reframe: true,
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 0);

        // Enter Play, activate via GasActivateAbility command, step 15 frames (0.25s > 0.10s delay!)
        host.enter_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.P3Slam".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        assert_eq!(host.scripts.running_task_count(), 1);

        host.step_sim(15, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(host.schedule.metrics.script_gas_runs > 0);
        assert!(host.schedule.metrics.physics_runs > 0);
        assert_eq!(host.scripts.running_task_count(), 0);

        // Verify GAS state via live RPC query `GasInspect`
        let hero_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        let hero_mana = hero_gas["attributes"]["Mana"][0].as_f64().unwrap();
        assert!((hero_mana - 35.0).abs() < 1e-2, "Expected Mana 60->35, got {hero_mana}");

        let target_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: jelly }).unwrap(),
            )
            .unwrap();
        let target_hp = target_gas["attributes"]["Health"][0].as_f64().unwrap();
        assert!((target_hp - 70.0).abs() < 1e-2, "Expected Target HP 100->70, got {target_hp}");

        // Verify MPM particles accelerated cleanly from the Luau shockwave with 0 NaN
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(
            stats.max_speed > 0.5,
            "MPM particles should accelerate from Luau shockwave, max_speed={}",
            stats.max_speed
        );

        // Stop Play -> full rollback of Play world, GAS attributes, tags, and Luau runtime!
        host.stop_play();
        let post_stop_hero = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        assert!(
            (post_stop_hero["attributes"]["Mana"][0].as_f64().unwrap() - 60.0).abs() < 1e-2,
            "Stop must restore Edit Mana=60"
        );
        let post_stop_target = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: jelly }).unwrap(),
            )
            .unwrap();
        assert!(
            (post_stop_target["attributes"]["Health"][0].as_f64().unwrap() - 100.0).abs() < 1e-2,
            "Stop must restore Edit Health=100"
        );
    }

    #[test]
    fn phase3_rpc_error_propagation_parent_child_script_sync_and_input_key_activation() {
        use engine_ecs::components::{ScriptComp, Transform};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_gas::{AbilityDef, AbilitySystemComp};
        use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
        use engine_splat::sdf::SdfShape;
        use std::collections::BTreeMap;

        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();

        host.scripts.register_inline_module(
            "behaviors/move_parent",
            r#"
            local B = {}
            function B.on_tick(ctx, dt)
                ctx.world.translate(ctx.owner, { 2.0 * dt, 0, 0 })
            end
            return B
            "#,
        );
        host.scripts.register_inline_module(
            "abilities/key_ping",
            r#"
            local A = {}
            function A.on_activate(ctx)
                ctx.log("key1_fired")
            end
            return A
            "#,
        );

        let mut w = GameWorld::new(SceneMeta {
            name: "ParentChildScriptTest".into(),
            default_res: 0.18,
            ..Default::default()
        });
        let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 10.0);
        asc.grant_ability(AbilityDef {
            id: "Ability.KeyPing".into(),
            script_module: Some("abilities/key_ping".into()),
            input_key: Some("1".into()),
            ..Default::default()
        });
        let parent = w.spawn_blueprint(EntityBlueprint { name: "RigRoot".into(),
transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("ability_system", &(asc)).with_comp("script", &(ScriptComp {
                script_path: "behaviors/move_parent".into(),
                enabled: true,
                params: BTreeMap::new(),
            })));
        let child = w.spawn_blueprint(EntityBlueprint { name: "ChildOrb".into(),
parent: Some(parent),
transform: Transform {
                pos: [0.5, 0.0, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.3 },
                ..Default::default()
            })).with_comp("material", &(PixelMaterialComp::default())));

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&w),
                reframe: true,
            },
            None,
        )
        .unwrap();

        let child_inst_idx = host.entity_to_instance[&child] as usize;
        let orig_x = host.pool.instances_cpu[child_inst_idx].model[3][0];
        assert!((orig_x - 0.5).abs() < 1e-4);

        // 1. RPC error propagation for failing GasActivateAbility & ScriptReload
        let bad_act = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::GasActivateAbility {
                entity: parent,
                ability_id: "Ability.DoesNotExist".into(),
                target: None,
            },
            None,
        );
        assert!(bad_act.is_err(), "Missing ability must propagate Err to RPC/CLI");

        let bad_reload = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::ScriptReload {
                module: Some("behaviors/nonexistent_file".into()),
            },
            None,
        );
        assert!(bad_reload.is_err(), "Missing module reload must propagate Err");

        // 2. InputState key press triggers input_key="1" ability + parent script moves child GPU instance!
        host.input.press_key("1");
        host.step_sim(1, Some(0.5));
        let logs = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::ScriptLogs { limit: Some(16) }).unwrap(),
            )
            .unwrap();
        assert!(
            logs.as_array()
                .unwrap()
                .iter()
                .any(|l| l["message"] == "key1_fired"),
            "ScriptLogs RPC must flush queued ticks and observe input_key='1' log: {logs}"
        );
        let moved_x = host.pool.instances_cpu[child_inst_idx].model[3][0];
        assert!(
            (moved_x - 1.5).abs() < 1e-3,
            "Parent script translate must propagate to Child GPU instance (0.5 + 1.0 = 1.5), got {moved_x}"
        );

        // 3. Batch [Stop, GasActivateAbility] restores Edit GPU visuals BEFORE re-entering Play!
        host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            "stop_and_reactivate",
            vec![
                EngineCommand::SetSimControl {
                    control: engine_command::command::SimControl::Stop,
                },
                EngineCommand::GasActivateAbility {
                    entity: parent,
                    ability_id: "Ability.KeyPing".into(),
                    target: None,
                },
            ],
        )
        .unwrap();
        let restored_x = host.pool.instances_cpu[host.entity_to_instance[&child] as usize].model[3][0];
        assert!(
            (restored_x - 0.5).abs() < 1e-3,
            "Stop in batch must restore Edit GPU instance back to 0.5, got {restored_x}"
        );
    }

    #[test]
    fn phase4_gas_arena_preset_all_three_abilities_and_training_dummy_script() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();
        // Point scripts_root to workspace `scripts/` directory so real on-disk `.luau` files execute!
        let ws_scripts = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scripts");
        host.scripts = LuauRuntime::new(&ws_scripts).expect("workspace LuauRuntime");
        host.scripts.register_cue_handler_module("cues/combat_cues");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "gas_arena".into(),
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 0);
        let hero = EntityId(2);
        let dummy = EntityId(3);

        host.enter_play();

        // 1. Cast Ability.ArcaneShield (instant commit -> +35 Armor, 1.25x MoveSpeed, State.Buff.Shielded)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.ArcaneShield".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        let hero_after_shield = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        let armor_cur = hero_after_shield["attributes"]["Armor"][1].as_f64().unwrap();
        assert!(
            (armor_cur - 45.0).abs() < 1e-2,
            "Expected Armor 10+35=45, got {armor_cur}"
        );

        // 2. Cast Ability.FireDot -> ignites TrainingDummy with stacking periodic GE.Burn (-6 immediate + ticks!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.FireDot".into(),
                target: Some(dummy),
            },
            None,
        )
        .unwrap();

        // 3. Cast Ability.GravitySlam (0.22s coroutine charge -> commits -25 Mana -> MPM shockwave + SlamDamage + Stun!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.GravitySlam".into(),
                target: None,
            },
            None,
        )
        .unwrap();

        // Double-casting Ability.GravitySlam while already channeling must be rejected!
        let double_cast_err = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.GravitySlam".into(),
                target: None,
            },
            None,
        );
        assert!(
            double_cast_err.is_err(),
            "Double-casting Ability.GravitySlam mid-channel must be blocked"
        );

        // Step 36 frames (0.60s > 0.22s slam delay + 0.50s burn tick!)
        host.step_sim(36, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let dummy_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: dummy }).unwrap(),
            )
            .unwrap();
        let dummy_hp = dummy_gas["attributes"]["Health"][0].as_f64().unwrap();
        // Dummy started at 150 HP: Burn apply (-6) + Burn 0.5s tick (-6) + GravitySlam (-1.5*22 - 10 = -43) = 95 HP!
        assert!(
            dummy_hp < 105.0,
            "Expected TrainingDummy HP to drop from GravitySlam + FireDot, got {dummy_hp}"
        );
        let dummy_tags = dummy_gas["active_tags"].as_array().unwrap();
        assert!(
            dummy_tags.iter().any(|t| t[0] == "State.Debuff.Burn"),
            "TrainingDummy must have State.Debuff.Burn: {dummy_tags:?}"
        );
        assert!(
            dummy_tags.iter().any(|t| t[0] == "State.Debuff.Stun"),
            "TrainingDummy must have State.Debuff.Stun: {dummy_tags:?}"
        );

        // Verify Hero Mana (100 - 20 Shield - 15 Fire - 25 Slam = 40.0) & active cooldowns
        let hero_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        let hero_mana = hero_gas["attributes"]["Mana"][0].as_f64().unwrap();
        assert!(
            (hero_mana - 40.0).abs() < 1e-2,
            "Expected Hero Mana 40.0, got {hero_mana}"
        );

        // Verify pure DirectionalLight edit during Play preserves live GAS state (no play_world wipe!)
        let sun_id = EntityId(7);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: sun_id,
                patch: engine_ecs::world::EntityPatch::default().with_set("directional_light", &(DirectionalLightComp {
                        intensity: 1.35,
                        ..Default::default()
                    })),
            },
            None,
        )
        .unwrap();
        let hero_gas_after_light = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        assert!(
            (hero_gas_after_light["attributes"]["Mana"][0].as_f64().unwrap() - 40.0).abs() < 1e-2,
            "DirectionalLight edit during Play must preserve live GAS Mana"
        );

        // Verify null-payload Event.Combat.Hit succeeds cleanly in TrainingDummy.on_event!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasSendEvent {
                event: engine_gas::GameplayEvent {
                    tag: engine_gas::GameplayTag::new("Event.Combat.Hit"),
                    instigator: hero.0,
                    target: dummy.0,
                    magnitude: 10.0,
                    payload: serde_json::Value::Null,
                },
            },
            None,
        )
        .unwrap();

        // Trigger TrainingDummy low-HP emergency self-repair (<45 HP -> +50 HP + Cooldown.DummyRegen)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasApplyEffect {
                source: hero,
                target: dummy,
                effect: engine_gas::GameplayEffectDef {
                    id: "GE.TestDropToLowHp".into(),
                    duration_policy: engine_gas::DurationPolicy::Instant,
                    modifiers: vec![engine_gas::GameplayEffectModifier {
                        attribute: "Health".into(),
                        op: engine_gas::ModifierOp::Add,
                        magnitude: engine_gas::ModifierMagnitude::ScalableFloat { value: -70.0 },
                    }],
                    ..Default::default()
                },
                set_by_caller: std::collections::BTreeMap::new(),
            },
            None,
        )
        .unwrap();
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let dummy_after_regen = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: dummy }).unwrap(),
            )
            .unwrap();
        assert!(
            dummy_after_regen["active_tags"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t[0] == "Cooldown.DummyRegen"),
            "TrainingDummy low-HP emergency self-repair must trigger Cooldown.DummyRegen"
        );

        // Verify cues/combat_cues.luau [Cue] logs & TrainingDummy lifecycle logs actually fired
        assert!(
            host.scripts
                .logs
                .iter()
                .any(|l| l.message.contains("[Cue] Shockwave impact")),
            "Expected combat_cues.luau shockwave cue log: {:?}",
            host.scripts.logs
        );
        assert!(
            host.scripts
                .logs
                .iter()
                .any(|l| l.message.contains("TrainingDummy #3 ready")),
            "Expected TrainingDummy on_init log"
        );
        assert!(
            host.scripts
                .logs
                .iter()
                .any(|l| l.message.contains("emergency self-repair")),
            "Expected TrainingDummy emergency self-repair log"
        );

        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(stats.max_speed > 0.5);

        // Verify zero Luau runtime errors in script logs!
        assert!(
            !host
                .scripts
                .logs
                .iter()
                .any(|l| l.level == ScriptLogLevel::Error),
            "Unexpected Luau errors in gas_arena: {:?}",
            host.scripts.logs
        );

        // Stop -> full rollback to Edit baseline (Hero Mana=100, Dummy Health=150)
        host.stop_play();
        let edit_dummy = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: dummy }).unwrap(),
            )
            .unwrap();
        assert!((edit_dummy["attributes"]["Health"][0].as_f64().unwrap() - 150.0).abs() < 1e-2);
    }

    #[test]
    fn mpm_play_cue_particle_burst_overlay_hit_flash_and_stop_rollback() {
        use engine_gpu::splat_pool::{INSTANCE_FLAG_MAT_OVERRIDE, INSTANCE_FLAG_TINT_OVERRIDE};

        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            960,
            600,
            None,
        );
        host.install_test_samples();
        let ws_scripts = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scripts");
        host.scripts = LuauRuntime::new(&ws_scripts).expect("workspace LuauRuntime");
        host.scripts.register_cue_handler_module("cues/combat_cues");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "gas_arena".into(),
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 0);
        let base_splats = host.pool.base_splat_count;
        let hero = EntityId(2);
        let dummy = EntityId(3);
        let hero_slot = *host
            .entity_to_instance
            .get(&hero)
            .expect("HeroKnight must have GPU instance slot in MPM scene") as usize;
        let dummy_slot = *host
            .entity_to_instance
            .get(&dummy)
            .expect("TrainingDummy must have GPU instance slot in MPM scene") as usize;

        host.enter_play();

        let tmp_base = std::env::temp_dir().join("splax_mpm_vfx_base.png");
        let tmp_vfx = std::env::var("SPLAX_DUMP_VFX_PNG")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("splax_mpm_vfx_burst.png"));
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": tmp_base, "scale": 3 }),
        )
        .unwrap();

        // 1. Cast ArcaneShield -> spawns persistent CueShieldAura_2 overlay & applies cyan tint override on HeroKnight!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.ArcaneShield".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(
            host.pool.splat_count > base_splats,
            "CueShieldAura_2 must append Pixel-GS overlay splats in MPM scene: splat_count={} base={base_splats}",
            host.pool.splat_count
        );
        let hero_inst = host.pool.instances_cpu[hero_slot];
        assert_ne!(
            hero_inst.entity_id_flags[2] & (INSTANCE_FLAG_MAT_OVERRIDE | INSTANCE_FLAG_TINT_OVERRIDE),
            0,
            "HeroKnight must have GPU tint override active during ArcaneShield"
        );

        // 2. Cast GravitySlam -> step 15 frames (0.25s, right after 0.22s detonation, inside 0.14s white hit-flash!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.GravitySlam".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        host.step_sim(15, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let dummy_inst_flash = host.pool.instances_cpu[dummy_slot];
        assert_ne!(
            dummy_inst_flash.entity_id_flags[2] & INSTANCE_FLAG_TINT_OVERRIDE,
            0,
            "TrainingDummy must flash white via GPU tint override on Cue.Hit.Flash"
        );
        assert!(
            (dummy_inst_flash.tint_material[0] - 1.0).abs() < 1e-3
                && (dummy_inst_flash.tint_material[1] - 1.0).abs() < 1e-3
                && (dummy_inst_flash.tint_material[2] - 1.0).abs() < 1e-3,
            "Expected pure white [1,1,1] linear hit flash, got {:?}",
            dummy_inst_flash.tint_material
        );
        let burst_splat_count = host.pool.splat_count;
        assert!(
            burst_splat_count >= base_splats + 150,
            "Expected ShieldAura + Shockwave + HitSpark overlay splats (>= {}), got {burst_splat_count}",
            base_splats + 150
        );

        // Verify full GPU render pipeline renders the live MPM + VFX overlay + white hit flash visibly!
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": tmp_vfx, "scale": 3 }),
        )
        .unwrap();
        let diff = engine_render::observability::diff_png_files(&tmp_base, &tmp_vfx, None, 1.0, 100.0)
            .expect("diff_png_files");
        assert!(
            diff.changed_pixels > 500,
            "Expected visible Pixel-GS Cue VFX burst + hit-flash pixel delta (>500 px), got {}",
            diff.changed_pixels
        );
        let _ = std::fs::remove_file(&tmp_base);
        if std::env::var("SPLAX_DUMP_VFX_PNG").is_err() {
            let _ = std::fs::remove_file(&tmp_vfx);
        }

        // Verify live MPM simulation kept running with ZERO reset & ZERO NaNs!
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(stats.max_speed > 0.5);

        // 3. Step 35 more frames (+0.58s) -> hit flash (0.14s) and shockwave/spark bursts (0.45s/0.25s) expire cleanly!
        host.step_sim(35, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let dummy_inst_restored = host.pool.instances_cpu[dummy_slot];
        assert_eq!(
            dummy_inst_restored.entity_id_flags[2] & INSTANCE_FLAG_TINT_OVERRIDE,
            0,
            "TrainingDummy hit flash must expire and restore original un-overridden material"
        );
        assert!(
            host.pool.splat_count < burst_splat_count,
            "Auto-expiring TTL particle bursts must despawn and shrink overlay splat count ({} -> {})",
            burst_splat_count,
            host.pool.splat_count
        );

        // 4. Stop Play -> full GPU rollback to rest state (`base_splat_count`, zero lingering overrides)
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert_eq!(host.pool.splat_count, base_splats);
        assert_eq!(
            host.pool.instances_cpu[hero_slot].entity_id_flags[2] & INSTANCE_FLAG_TINT_OVERRIDE,
            0
        );
        assert!(
            !host
                .scripts
                .logs
                .iter()
                .any(|l| l.level == ScriptLogLevel::Error),
            "Zero Luau errors expected: {:?}",
            host.scripts.logs
        );
    }

    #[test]
    fn phase2_pbr_material_zero_rebake_and_all_shading_models_render() {
        use engine_render_config::render_settings::FootprintShape;
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};
        use engine_gpu::context::GpuContext;
        use engine_splat::{MaterialComp, MaterialPaletteMode, ProceduralSdfComp, ShadingModel};
        use engine_splat::sdf::{CsgOp, SdfShape};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();

        let mut doc_world = GameWorld::new(SceneMeta {
            name: "PbrZeroRebakeTest".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let sphere_id = doc_world.spawn_blueprint(EntityBlueprint { name: "PbrSphere".into(),
transform: Transform::default(),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.9 },
                op: CsgOp::Union,
                ..Default::default()
            })).with_comp("material", &(MaterialComp {
                color: [220, 140, 80],
                metallic: 0.1,
                roughness: 0.6,
                outline_group_id: 7,
                ..Default::default()
            })));
        let doc = SceneDoc::from_world(&doc_world);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::LoadSceneDoc { doc, reframe: true },
            None,
        )
        .expect("LoadSceneDoc should succeed");
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();

        let uploads_before = host.pool.splat_upload_count();
        let mat_writes_before = host.pool.material_write_count();

        // Cycle through all 6 UE 5.9 shading models + metallic/roughness/emissive/clearcoat/footprint
        // and verify ZERO CPU rebake & ZERO splat re-upload while rendering cleanly!
        for model in ShadingModel::ALL {
            let new_mat = MaterialComp {
                color: [220, 140, 80],
                metallic: if model == ShadingModel::DefaultLit { 0.9 } else { 0.15 },
                roughness: 0.25,
                specular: 0.65,
                ao: 0.9,
                emissive_color: [0.3, 0.15, 0.05],
                emissive_intensity: if model == ShadingModel::Unlit { 1.5 } else { 0.2 },
                shading_model: model,
                clear_coat: if model == ShadingModel::ClearCoat { 0.85 } else { 0.0 },
                clear_coat_roughness: 0.08,
                subsurface_color: [120, 240, 140],
                subsurface_opacity: 0.6,
                footprint: FootprintShape::Square,
                ramp_id: 2,
                outline_group_id: 7,
                palette_mode: MaterialPaletteMode::TrueColor,
                pixel_override: true,
                ..Default::default()
            };
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: sphere_id,
                    patch: EntityPatch::default().with_set("material", &(new_mat)),
                },
                Some("pbr_test"),
            )
            .expect("PatchEntity material should succeed");
            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();

            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        assert_eq!(
            host.pool.splat_upload_count(),
            uploads_before,
            "Editing PBR/pixel material fields must trigger ZERO splat re-uploads!"
        );
        assert!(
            host.pool.material_write_count() >= mat_writes_before + 6,
            "Each shading model update should write O(1) MaterialGpu slot"
        );
        // Switching to VolumetricMedia in loop must have flagged pool.has_vol_media() with zero re-uploads!
        assert!(host.pool.has_vol_media());

        // Restore surface DefaultLit before testing opaque G-Buffer RT5 picking!
        let restore_mat = MaterialComp {
            shading_model: ShadingModel::DefaultLit,
            outline_group_id: 7,
            ..Default::default()
        };
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: sphere_id,
                patch: EntityPatch::default().with_set("material", &restore_mat),
            },
            Some("pbr_restore"),
        )
        .unwrap();
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        let eff_cam = host.effective_camera();
        let eff_settings = host.effective_render_settings();
        let _ = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            0.0,
            1,
        );

        // Exact 64-bit EntityId pick through RT5 (R32Uint instance_idx+1) must still resolve sphere_id!
        let (vw, vh) = host.renderer.virtual_size();
        let pick = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(pick.hit);
        assert_eq!(pick.entity_id, sphere_id.0);
        assert_eq!(pick.kind_id, 7);
    }

    #[test]
    fn phase5_pbr_lighting_showcase_ron_loads_renders_all_presets_and_lights() {
        use engine_command::command::RenderSettingsPatch;
        use engine_render_config::render_settings::{StylizationPipelineMode, TonemapperKind};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let scene_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scenes")
            .join("pbr_lighting_showcase.ron");
        assert!(
            scene_path.exists(),
            "Showcase scene must exist at {}",
            scene_path.display()
        );

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            Some(&scene_path),
        );
        host.install_test_samples();
        assert_eq!(host.state.world.entity_count(), 15);
        assert_eq!(host.mpm.cloth_sheet_count(), 1);
        assert!(host.mpm.particle_count() > 300);

        let eff = host.effective_render_settings();
        let lighting = collect_scene_lighting_input(
            host.active_world(),
            host.state.baked_world.bounds_min,
            host.state.baked_world.bounds_max,
            &eff,
        );
        assert_eq!(
            lighting.local_lights.len(),
            3,
            "Showcase scene must contain Point + Spot + Rect local lights"
        );
        assert!(lighting.sky.procedural_atmosphere && lighting.sky.enabled);

        // Apply all 4 one-click style presets via CommandBus & render every mode cleanly
        for (preset, expected_mode, expected_tm) in [
            (
                "stylized_pbr_pixel",
                StylizationPipelineMode::StylizedHdrToPixel,
                TonemapperKind::PbrNeutral,
            ),
            (
                "painterly_oil",
                StylizationPipelineMode::PainterlyImpasto,
                TonemapperKind::AgX,
            ),
            (
                "painterly_impasto",
                StylizationPipelineMode::PainterlyImpasto,
                TonemapperKind::AgX,
            ),
            (
                "painterly_watercolor",
                StylizationPipelineMode::PainterlyImpasto,
                TonemapperKind::PbrNeutral,
            ),
        ] {
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some(preset.to_string()),
                        ..Default::default()
                    },
                },
                None,
            )
            .expect("SetRenderSettings preset should succeed");
            assert_eq!(host.state.settings.pipeline_mode, expected_mode);
            assert_eq!(host.state.settings.color.tonemapper, expected_tm);

            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            host.sync_scene_lighting(&eff_settings);
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        // Undo reverts `painterly_watercolor` back to `painterly_impasto` (`AgX`)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        assert_eq!(host.state.settings.color.tonemapper, TonemapperKind::AgX);

        // Step 4 live MPM physics ticks & confirm 0 NaNs + live render succeeds
        host.enter_play();
        host.pause_play();
        host.step_sim(4, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        host.stop_play();
    }

    #[test]
    fn painterly_impasto_showcase_renders_all_presets() {
        use engine_command::command::RenderSettingsPatch;
        use engine_render_config::render_settings::StylizationPipelineMode;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let scene_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scenes")
            .join("painterly_impasto_showcase.ron");
        assert!(scene_path.exists(), "missing {}", scene_path.display());

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            Some(&scene_path),
        );
        assert_eq!(host.state.world.entity_count(), 12);
        assert_eq!(host.state.settings.pipeline_mode, StylizationPipelineMode::PainterlyImpasto);

        let mut frames = Vec::new();
        for preset in ["oil", "impasto", "watercolor", "anime_cel", "pixel"] {
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some(preset.to_string()),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            host.sync_scene_lighting(&eff_settings);
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
            frames.push(rgba);
        }
        assert_ne!(frames[0], frames[1], "Oil and Impasto must visibly differ");
        assert_ne!(frames[0], frames[2], "Oil and Watercolor must visibly differ");
        assert_ne!(frames[0], frames[3], "Oil and AnimeCel must visibly differ");
        assert_ne!(frames[2], frames[3], "Watercolor and AnimeCel must visibly differ");
        assert_ne!(frames[0], frames[4], "Oil and Pixel must visibly differ");
    }

    #[test]
    fn anim_phase2_articulated_puppet_gpu_skinning_zero_rebake_and_mpm_kinematic_collider() {
        use crate::schedule::ScheduleStage;
        use engine_anim::{
            AnimClip, AnimNotifyEvent, AnimNotifyKind, AnimPlayerComp, BoneDef, BoneSocketComp,
            BoneTrack, Easing, Keyframe, SkeletonComp, SkeletonRig, SocketDef, WeightZone,
        };
        use engine_ecs::components::{MpmBodyComp, MpmMaterialKind};
        use engine_ecs::world::{EntityBlueprint, SceneMeta};

        assert_eq!(ScheduleStage::ORDERED.len(), 8);
        assert_eq!(ScheduleStage::ORDERED[2], ScheduleStage::Animation);

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        // ── Part 1: Articulated Multi-Part Puppet + Continuous GPU-Skinned Sculpture (Non-MPM, ZERO rebake!) ──
        let mut world = GameWorld::new(SceneMeta {
            name: "AnimPhase2Test".into(),
            default_res: 0.16,
            ..Default::default()
        });

        let knight_rig = SkeletonRig {
            name: "MiniKnight".into(),
            bones: vec![
                BoneDef {
                    name: "Root".into(),
                    parent: None,
                    rest_pos: [0.0, 0.5, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "RightArm".into(),
                    parent: Some(0),
                    rest_pos: [0.35, 0.3, 0.0],
                    bound_entity_name: Some("ArmMesh".into()),
                    ..Default::default()
                },
            ],
            sockets: vec![SocketDef {
                name: "WeaponSocket".into(),
                bone_name: "RightArm".into(),
                local_pos: [0.0, -0.35, 0.2],
                local_rot_deg: [0.0; 3],
                local_scale: [1.0; 3],
            }],
            weight_zones: vec![],
        };
        let swing_clip = AnimClip {
            name: "Swing".into(),
            duration: 0.5,
            looping: true,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::Linear),
                    Keyframe::rot(0.25, [-90.0, 0.0, 0.0], Easing::Linear),
                    Keyframe::rot(0.5, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![AnimNotifyEvent {
                time: 0.2,
                tag: "Notify.Test.Swing".into(),
                kind: AnimNotifyKind::GameplayEvent,
                magnitude: 10.0,
                payload: serde_json::Value::Null,
            }],
        };

        let rig_id = world.spawn_blueprint(EntityBlueprint { name: "KnightRig".into(),
..Default::default() }.with_comp("skeleton", &(SkeletonComp {
                rig: knight_rig,
                skinned: false,
                ..Default::default()
            })).with_comp("anim_player", &(AnimPlayerComp {
                quantize_fps: None,
                clips: vec![swing_clip],
                default_clip: Some("Swing".into()),
                ..Default::default()
            })));
        let arm_id = world.spawn_blueprint(EntityBlueprint { name: "ArmMesh".into(),
parent: Some(rig_id),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.12, 0.25, 0.12],
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.1,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())));
        let hammer_id = world.spawn_blueprint(EntityBlueprint { name: "Hammer".into(),
parent: Some(rig_id),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.18 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.1,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("bone_socket", &(BoneSocketComp {
                skeleton_entity: Some(rig_id.0),
                socket_name: "WeaponSocket".into(),
                ..Default::default()
            })));

        // Continuous GPU-Skinned Tentacle/Slime sculpture
        let slime_rig = SkeletonRig {
            name: "SlimeRig".into(),
            bones: vec![
                BoneDef {
                    name: "Base".into(),
                    parent: None,
                    rest_pos: [0.0, -0.2, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "Tip".into(),
                    parent: Some(0),
                    rest_pos: [0.0, 0.4, 0.0],
                    ..Default::default()
                },
            ],
            sockets: vec![],
            weight_zones: vec![
                WeightZone {
                    bone_name: "Base".into(),
                    p0: [0.0, -0.35, 0.0],
                    p1: [0.0, 0.0, 0.0],
                    radius: 0.35,
                    falloff: 0.3,
                    weight: 1.0,
                },
                WeightZone {
                    bone_name: "Tip".into(),
                    p0: [0.0, 0.1, 0.0],
                    p1: [0.0, 0.4, 0.0],
                    radius: 0.35,
                    falloff: 0.3,
                    weight: 1.0,
                },
            ],
        };
        let bend_clip = AnimClip {
            name: "Bend".into(),
            duration: 0.5,
            looping: true,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "Tip".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::Linear),
                    Keyframe::rot(0.25, [0.0, 0.0, 75.0], Easing::Linear),
                    Keyframe::rot(0.5, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![],
        };
        let _slime_id = world.spawn_blueprint(EntityBlueprint { name: "SkinnedSlime".into(),
transform: Transform {
                pos: [-1.2, 0.5, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    half_height: 0.35,
                    radius: 0.22,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.1,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("skeleton", &(SkeletonComp {
                rig: slime_rig,
                skinned: true,
                ..Default::default()
            })).with_comp("anim_player", &(AnimPlayerComp {
                quantize_fps: None,
                clips: vec![bend_clip],
                default_clip: Some("Bend".into()),
                ..Default::default()
            })));

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();

        assert!(host.skinner.has_skinned_splats());
        assert!(host.skinner.total_skinned_splats() > 10);

        let bakes_before = host.state.assets.bake_count();
        let uploads_before = host.pool.splat_upload_count();
        let hammer_slot = *host.entity_to_instance.get(&hammer_id).unwrap();
        let rest_hammer_inst = host.pool.instances_cpu[hammer_slot as usize];

        // Enter Play & advance 15 ticks (0.25s -> peak swing & peak tentacle bend!)
        host.enter_play();
        host.pause_play();
        host.step_sim(15, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(host.schedule.metrics.animation_runs > 0);
        assert!(host.skinner.dispatch_count() > 0);
        // Zero CPU rebakes & zero splat re-uploads during animated Play!
        assert_eq!(host.state.assets.bake_count(), bakes_before);
        assert_eq!(host.pool.splat_upload_count(), uploads_before);

        // Articulated arm & socketed hammer moved cleanly in Play & GPU instance table!
        let moved_hammer_inst = host.pool.instances_cpu[hammer_slot as usize];
        assert_ne!(
            moved_hammer_inst.model, rest_hammer_inst.model,
            "Socketed hammer GPU instance must move during Play animation"
        );
        let arm_slot = *host.entity_to_instance.get(&arm_id).unwrap();
        assert!(host.pool.instances_cpu[arm_slot as usize].is_active());

        // Read back GPU live_splats_buf vs rest_splats_buf to prove GPU skinning actually deformed splats!
        let skin_slice = host.skinner.slices()[0];
        let byte_off = (skin_slice.splat_offset as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let byte_len = (skin_slice.splat_count as u64) * std::mem::size_of::<SplatGpu>() as u64;
        let rb_rest = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("anim_rb_rest"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_live = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("anim_rb_live"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&host.pool.rest_splats_buf, byte_off, &rb_rest, 0, byte_len);
        enc.copy_buffer_to_buffer(&host.pool.live_splats_buf, byte_off, &rb_live, 0, byte_len);
        gpu.queue.submit(Some(enc.finish()));
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        rb_rest.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx1.send(r); });
        rb_live.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx1.recv().unwrap().unwrap();
        rx2.recv().unwrap().unwrap();
        let rest_data = rb_rest.slice(..).get_mapped_range();
        let live_data = rb_live.slice(..).get_mapped_range();
        let rest_s: &[SplatGpu] = bytemuck::cast_slice(&rest_data);
        let live_s: &[SplatGpu] = bytemuck::cast_slice(&live_data);
        let mut max_disp = 0.0f32;
        for (rs, ls) in rest_s.iter().zip(live_s.iter()) {
            assert!(ls.position().is_finite());
            max_disp = max_disp.max(rs.position().distance(ls.position()));
        }
        assert!(
            max_disp > 0.05,
            "GPU skinning must deform SkinnedSlime splats cleanly; max_disp={max_disp}"
        );
        drop(rest_data);
        drop(live_data);

        // Stop Play -> instant rollback to Edit rest pose with ZERO rebakes & ZERO splat re-uploads!
        host.stop_play();
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        assert!(!host.pool.use_live);
        assert_eq!(host.state.assets.bake_count(), bakes_before);
        assert_eq!(host.pool.splat_upload_count(), uploads_before);
        assert_eq!(
            host.pool.instances_cpu[hammer_slot as usize].model,
            rest_hammer_inst.model,
            "Stop must restore Edit-mode Hammer GPU instance in O(1)"
        );

        // ── Part 2: Animated Hammer kinematic collider colliding with MPM Elastic Jelly ──
        world.spawn_blueprint(EntityBlueprint { name: "TargetJelly".into(),
transform: Transform {
                pos: [0.35, 0.75, 0.35],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.3, 0.3, 0.3],
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.1,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("mpm_body", &(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                ..Default::default()
            })));
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 0);
        assert!(host.skinner.has_skinned_splats());

        host.enter_play();
        host.pause_play();
        host.step_sim(16, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(
            host.mpm.collider_count() >= 1,
            "Animated limbs/hammer must register live moving kinematic colliders in MPM"
        );
        let mpm_uploads_before_stop = host.pool.splat_upload_count();
        let mpm_bakes_before_stop = host.state.assets.bake_count();
        host.stop_play();
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        assert_eq!(
            host.mpm.collider_count(),
            0,
            "Stop must clear dynamic kinematic colliders back to static baseline"
        );
        assert_eq!(
            host.pool.splat_upload_count(),
            mpm_uploads_before_stop,
            "MPM Stop rollback without structural spawns must restore instances in O(1) with ZERO splat re-uploads!"
        );
        assert_eq!(host.state.assets.bake_count(), mpm_bakes_before_stop);
    }

    #[test]
    fn anim_phase2_review_regressions_edit_scrub_root_move_multi_puppet_notifies_and_spawn() {
        use engine_anim::{
            AnimClip, AnimNotifyEvent, AnimNotifyKind, AnimPlayerComp, BoneDef, BoneSocketComp,
            BoneTrack, Easing, Keyframe, SkeletonComp, SkeletonRig, SocketDef, WeightZone,
        };
        use engine_ecs::components::ScriptComp;
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut world = GameWorld::new(SceneMeta {
            name: "AnimPhase2Regressions".into(),
            default_res: 0.18,
            ..Default::default()
        });

        let make_rig = |name: &str| SkeletonRig {
            name: name.into(),
            bones: vec![
                BoneDef {
                    name: "Root".into(),
                    parent: None,
                    rest_pos: [0.0, 0.5, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "RightArm".into(),
                    parent: Some(0),
                    rest_pos: [0.4, 0.2, 0.0],
                    bound_entity_name: Some("RightArm".into()),
                    ..Default::default()
                },
            ],
            sockets: vec![SocketDef {
                name: "HandSocket".into(),
                bone_name: "RightArm".into(),
                local_pos: [0.0, -0.3, 0.0],
                local_rot_deg: [0.0; 3],
                local_scale: [1.0; 3],
            }],
            weight_zones: vec![],
        };

        let notify_clip = AnimClip {
            name: "Swing".into(),
            duration: 0.4,
            looping: false,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::Linear),
                    Keyframe::rot(0.4, [-90.0, 0.0, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![
                AnimNotifyEvent {
                    time: 0.1,
                    tag: "Notify.Test.Swing".into(),
                    kind: AnimNotifyKind::GameplayEvent,
                    magnitude: 42.0,
                    payload: serde_json::json!({ "ok": true }),
                },
                AnimNotifyEvent {
                    time: 0.15,
                    tag: "Cue.Test.Spark".into(),
                    kind: AnimNotifyKind::GameplayCue,
                    magnitude: 1.0,
                    payload: serde_json::Value::Null,
                },
            ],
        };

        // Puppet A at x = -2.0 with nested non-driven holder -> deep ancestor BoneSocketComp (skeleton_entity = None)
        let rig_a = world.spawn_blueprint(EntityBlueprint { name: "KnightA".into(),
transform: Transform {
                pos: [-2.0, 0.0, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("skeleton", &(SkeletonComp {
                rig: make_rig("RigA"),
                skinned: false,
                ..Default::default()
            })).with_comp("anim_player", &(AnimPlayerComp {
                quantize_fps: None,
                clips: vec![notify_clip.clone()],
                default_clip: Some("Swing".into()),
                ..Default::default()
            })).with_comp("script", &(ScriptComp {
                script_path: "test/anim_notify_listener".into(),
                enabled: true,
                ..Default::default()
            })));
        let arm_a = world.spawn_blueprint(EntityBlueprint { name: "RightArm".into(),
parent: Some(rig_a),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.15 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.0,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())));
        let holder_a = world.spawn_blueprint(EntityBlueprint {
            name: "NonDrivenHolder".into(),
            parent: Some(arm_a),
            transform: Transform {
                pos: [0.0, 0.2, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let weapon_a = world.spawn_blueprint(EntityBlueprint { name: "DeepWeapon".into(),
parent: Some(holder_a),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.12 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.0,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("bone_socket", &(BoneSocketComp {
                skeleton_entity: None, // Must walk ancestor chain to rig_a!
                socket_name: "HandSocket".into(),
                ..Default::default()
            })));

        // Puppet B at x = +3.0 sharing the exact same child name "RightArm"!
        let rig_b = world.spawn_blueprint(EntityBlueprint { name: "KnightB".into(),
transform: Transform {
                pos: [3.0, 0.0, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("skeleton", &(SkeletonComp {
                rig: make_rig("RigB"),
                skinned: false,
                ..Default::default()
            })));
        let arm_b = world.spawn_blueprint(EntityBlueprint { name: "RightArm".into(),
parent: Some(rig_b),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.15 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.0,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())));

        // Continuous GPU-skinned blob for spawn-rebind test
        let blob_rig = SkeletonRig {
            name: "Blob".into(),
            bones: vec![
                BoneDef { name: "B0".into(), parent: None, rest_pos: [0.0, -0.1, 0.0], ..Default::default() },
                BoneDef { name: "B1".into(), parent: Some(0), rest_pos: [0.0, 0.3, 0.0], ..Default::default() },
            ],
            sockets: vec![],
            weight_zones: vec![
                WeightZone { bone_name: "B0".into(), p0: [0.0, -0.2, 0.0], p1: [0.0, 0.0, 0.0], radius: 0.3, falloff: 0.25, weight: 1.0 },
                WeightZone { bone_name: "B1".into(), p0: [0.0, 0.1, 0.0], p1: [0.0, 0.3, 0.0], radius: 0.3, falloff: 0.25, weight: 1.0 },
            ],
        };
        let blob_id = world.spawn_blueprint(EntityBlueprint { name: "SkinnedBlob".into(),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.22 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.0,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("skeleton", &(SkeletonComp {
                rig: blob_rig,
                skinned: true,
                ..Default::default()
            })));

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();
        host.scripts.register_inline_module(
            "test/anim_notify_listener",
            r#"
local M = {}
function M.on_event(ctx, tag, mag, payload)
    ctx.log("NOTIFY_EVENT:" .. tag .. ":" .. tostring(mag))
end
return M
"#,
        );
        host.scripts.register_inline_module(
            "cues/test_anim_cue",
            r#"
local M = {}
function M.on_cue(ctx, cue)
    if cue.cue_tag == "Cue.Test.Spark" then
        ctx.log("NOTIFY_CUE:" .. cue.cue_tag)
        ctx.world.spawn_vfx({
            name = "CueSpark",
            pos = {0, 2, 0},
            radius = 0.12,
            color = {255, 220, 80},
            lifetime = 1.0
        })
    end
end
return M
"#,
        );
        host.scripts.register_cue_handler_module("cues/test_anim_cue");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();

        // 1. Multi-puppet scoping + deep ancestor BoneSocketComp + non-driven intermediate holder exact world position!
        let pos_of = |w: &GameWorld, id: EntityId| -> Vec3 {
            let e = w.hecs_entity(id).unwrap();
            w.ecs.get::<&GlobalTransform>(e).unwrap().0.transform_point3(Vec3::ZERO)
        };
        let arm_a_rest = pos_of(&host.state.world, arm_a);
        let arm_b_rest = pos_of(&host.state.world, arm_b);
        let weapon_a_rest = pos_of(&host.state.world, weapon_a);
        assert!(
            arm_a_rest.distance(Vec3::new(-1.6, 0.7, 0.0)) < 1e-3,
            "Arm A must follow Rig A at (-1.6, 0.7, 0.0), got {arm_a_rest:?}"
        );
        assert!(
            arm_b_rest.distance(Vec3::new(3.4, 0.7, 0.0)) < 1e-3,
            "Arm B must follow Rig B (NOT hijack Rig A!) at (3.4, 0.7, 0.0), got {arm_b_rest:?}"
        );
        assert!(
            weapon_a_rest.distance(Vec3::new(-1.6, 0.4, 0.0)) < 1e-3,
            "Deep weapon under non-driven holder must sit cleanly at HandSocket (-1.6, 0.4, 0.0), got {weapon_a_rest:?}"
        );

        // 2. Moving SkeletonComp root in Edit mode MUST move bound arm & socket forward (NO stale world_bones counter-translation!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: rig_b,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [5.0, 0.0, 0.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        let arm_b_moved = pos_of(&host.state.world, arm_b);
        assert!(
            arm_b_moved.distance(Vec3::new(5.4, 0.7, 0.0)) < 1e-3,
            "Moving Rig B to x=5 must move Arm B to (5.4, 0.7, 0.0), got {arm_b_moved:?}"
        );

        // 3. Edit-mode scrub_entity_animation MUST be 100% non-destructive to authoritative `state.world`!
        let arm_a_tr_before = host.state.world.export_blueprint(arm_a).unwrap().transform;
        let arm_a_slot = *host.entity_to_instance.get(&arm_a).unwrap();
        let arm_a_gpu_before = host.pool.instances_cpu[arm_a_slot as usize];
        host.scrub_entity_animation(&gpu.device, &gpu.queue, rig_a, Some("Swing"), 0.4)
            .unwrap();
        assert_eq!(
            host.state.world.export_blueprint(arm_a).unwrap().transform.rot_deg,
            arm_a_tr_before.rot_deg,
            "Edit-mode scrub must NEVER mutate authoritative state.world Transforms!"
        );
        assert!(
            !host
                .state
                .world
                .export_blueprint(rig_a)
                .unwrap()
                .get_comp::<AnimPlayerComp>("anim_player")
                .unwrap()
                .runtime_initialized,
            "Edit-mode scrub must NEVER mutate authoritative state.world AnimPlayerComp!"
        );
        assert_ne!(
            host.pool.instances_cpu[arm_a_slot as usize].model,
            arm_a_gpu_before.model,
            "Edit-mode scrub must update GPU preview instance"
        );
        host.clear_edit_animation_preview(&gpu.device, &gpu.queue);
        assert_eq!(
            host.pool.instances_cpu[arm_a_slot as usize].model,
            arm_a_gpu_before.model,
            "clear_edit_animation_preview must restore exact Edit GPU instance"
        );

        // 3b. Edit scrub -> enter_play -> immediate stop_play (0 ticks!) MUST still restore Edit GPU instances!
        host.scrub_entity_animation(&gpu.device, &gpu.queue, rig_a, Some("Swing"), 0.4)
            .unwrap();
        assert_ne!(
            host.pool.instances_cpu[arm_a_slot as usize].model,
            arm_a_gpu_before.model
        );
        host.enter_play();
        host.stop_play();
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        assert_eq!(
            host.pool.instances_cpu[arm_a_slot as usize].model,
            arm_a_gpu_before.model,
            "Edit scrub -> enter_play -> immediate stop_play must restore Edit GPU instances!"
        );

        // 4. Play mode: Frame-0 init pose via flush (0 ticks), error safety on scrub, AnimNotify Event + Cue + non-MPM spawn skin rebind!
        host.enter_play();
        host.pause_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(host.schedule.metrics.animation_runs > 0, "Frame-0 flush must run initial pose evaluation");

        // Error in Play scrub must NOT drop `self.play_world`!
        let bad = host.scrub_entity_animation(&gpu.device, &gpu.queue, rig_a, Some("NonExistentClip"), 0.1);
        assert!(bad.is_err());
        assert!(host.play_world.is_some(), "scrub error in Play mode must preserve self.play_world!");

        // Step 15 ticks (0.25s) -> crosses Notify.Test.Swing (0.10s) AND Cue.Test.Spark (0.15s, which spawns CueSpark VFX!)
        host.step_sim(15, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let logs: Vec<String> = host.scripts.logs.iter().map(|l| l.message.clone()).collect();
        assert!(
            logs.iter().any(|m| m.contains("NOTIFY_EVENT:Notify.Test.Swing:42")),
            "AnimNotify GameplayEvent must reach Luau on_event! logs={logs:?}"
        );
        assert!(
            logs.iter().any(|m| m.contains("NOTIFY_CUE:Cue.Test.Spark")),
            "AnimNotify GameplayCue must reach Luau cue handler! logs={logs:?}"
        );
        // After Cue.Test.Spark spawned a new entity in non-MPM Play mode, SkinnedBlob must STILL have valid skin bindings
        // AND `pending_rest_to_live_copy` must be fully flushed into `live_splats_buf`!
        assert!(
            !host.pending_rest_to_live_copy,
            "flush_pending_gpu_state must copy newly spawned rest splats into live_splats_buf!"
        );
        assert!(
            host.skinner.slices().iter().any(|s| s.entity_id == blob_id.0),
            "Non-MPM runtime spawn must refresh GpuSplatSkinner bindings for SkinnedBlob!"
        );

        host.stop_play();
    }

    #[test]
    fn anim_phase3_luau_gas_wait_anim_notify_ctx_anim_and_rpc_commands() {
        use engine_anim::{
            AnimClip, AnimNotifyEvent, AnimNotifyKind, AnimParamValue, AnimPlayerComp, AnimState,
            AnimStateMachine, AnimTransition, BoneDef, BoneTrack, CompareOp, Easing, Keyframe,
            SkeletonComp, SkeletonRig, TransitionCondition, TwoBoneIkTarget,
        };
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_gas::{AbilityDef, GameplayTag};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut world = GameWorld::new(SceneMeta {
            name: "AnimPhase3GasTest".into(),
            default_res: 0.18,
            ..Default::default()
        });

        let rig = SkeletonRig {
            name: "SlamKnight".into(),
            bones: vec![
                BoneDef { name: "Pelvis".into(), parent: None, rest_pos: [0.0, 0.8, 0.0], ..Default::default() },
                BoneDef { name: "RightArm".into(), parent: Some(0), rest_pos: [0.3, 0.3, 0.0], ..Default::default() },
                BoneDef { name: "RightForearm".into(), parent: Some(1), rest_pos: [0.0, -0.3, 0.0], ..Default::default() },
                BoneDef { name: "RightHand".into(), parent: Some(2), rest_pos: [0.0, -0.3, 0.0], ..Default::default() },
            ],
            sockets: vec![],
            weight_zones: vec![],
        };
        let idle = AnimClip {
            name: "Idle".into(),
            duration: 0.6,
            looping: true,
            quantize_fps: Some(12.0),
            tracks: vec![],
            notifies: vec![],
        };
        let slam = AnimClip {
            name: "Attack_Slam".into(),
            duration: 0.4,
            looping: false,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-120.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.2, [45.0, 0.0, 0.0], Easing::EaseIn),
                    Keyframe::rot(0.4, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![AnimNotifyEvent {
                time: 0.2,
                tag: "Notify.Slam.Impact".into(),
                kind: AnimNotifyKind::GameplayEvent,
                magnitude: 35.0,
                payload: serde_json::json!({ "radius": 2.5 }),
            }],
        };

        let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 20.0);
        asc.grant_ability(AbilityDef {
            id: "GA.AnimSlam".into(),
            script_module: Some("abilities/test_anim_slam".into()),
            ability_tags: vec![GameplayTag::new("Ability.Melee.Slam")],
            ..Default::default()
        });

        let knight_id = world.spawn_blueprint(EntityBlueprint { name: "SlamKnight".into(),
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.3 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.9,
                anisotropy: 0.0,
                jitter: 0.0,
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("ability_system", &(asc)).with_comp("skeleton", &(SkeletonComp {
                rig,
                ik_targets: vec![TwoBoneIkTarget {
                    name: "RightHandIK".into(),
                    root_bone: "RightArm".into(),
                    mid_bone: "RightForearm".into(),
                    end_bone: "RightHand".into(),
                    target_world: [0.3, 0.5, 0.0],
                    pole_world: None,
                    weight: 0.0,
                    enabled: false,
                }],
                ..Default::default()
            })).with_comp("anim_player", &(AnimPlayerComp {
                quantize_fps: Some(12.0),
                clips: vec![idle, slam],
                state_machine: Some(AnimStateMachine {
                    entry_state: "Idle".into(),
                    states: vec![
                        AnimState { name: "Idle".into(), clip_name: "Idle".into(), speed: 1.0, looping: Some(true) },
                        AnimState { name: "Attack_Slam".into(), clip_name: "Attack_Slam".into(), speed: 1.0, looping: Some(false) },
                    ],
                    transitions: vec![AnimTransition {
                        from_state: "Idle".into(),
                        to_state: "Attack_Slam".into(),
                        crossfade_duration: 0.05,
                        priority: 10,
                        conditions: vec![TransitionCondition::Float {
                            param: "Charge".into(),
                            op: CompareOp::Greater,
                            value: 0.5,
                        }],
                    }],
                    initial_params: BTreeMap::from([(
                        "Charge".to_string(),
                        AnimParamValue::Float(0.0),
                    )]),
                }),
                ..Default::default()
            })));

        let dummy_id = world.spawn_blueprint(EntityBlueprint { name: "Dummy".into(),
transform: Transform { pos: [1.0, 0.0, 0.0], ..Default::default() },
..Default::default() }.with_comp("ability_system", &(AbilitySystemComp::combat_starter(100.0, 0.0, 0.0))));

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.install_test_samples();
        host.scripts.register_inline_module(
            "abilities/test_anim_slam",
            r#"
local M = {}
function M.on_activate(ctx)
    local init_state = ctx.anim.get_state()
    ctx.log("INIT_STATE:" .. tostring(init_state))
    ctx.anim.play("Attack_Slam", 0.04)
    ctx.anim.play_layer("upper", "Idle", { mask = { "RightArm" }, mode = "override", blend_in = 0.0, blend_out = 0.05, looping = false })
    ctx.anim.stop_layer("upper")
    ctx.anim.set_bool("Ready", true)
    ctx.anim.set_int("Combo", 2)
    ctx.anim.set_trigger("Fire")
    ctx.anim.set_ik_target("RightHandIK", {0.5, 0.6, 0.4}, 0.8, true)
    ctx.anim.set_quantize_fps(15)
    ctx.anim.squash_stretch(0.75, 0.2)
    -- Non-existent entity & NaN speed/crossfade must never panic!
    ctx.anim.play("Idle", 0/0, 999999)
    -- Suspend coroutine until the exact animation keyframe fires Notify.Slam.Impact!
    local ev = ctx.task.wait_anim_notify("Notify.Slam.Impact")
    ctx.log("SLAM_IMPACT_WOKE:" .. tostring(ev and ev.magnitude or 0))
    if ctx.target then
        ctx.gas.apply_effect(ctx.target, {
            id = "GE.SlamDmg",
            policy = "Instant",
            modifiers = { { attr = "Health", op = "Add", value = -35 } },
        })
    end
end
return M
"#,
        );

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();

        // 0. Edit-mode AnimInspect MUST return initialized entry_state & initial_params without mutating Edit state!
        let edit_inspect = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::AnimInspect { entity: knight_id }).unwrap(),
            )
            .unwrap();
        assert_eq!(edit_inspect["current_state"], "Idle");
        assert_eq!(edit_inspect["current_clip"], "Idle");
        assert!(edit_inspect["params"].get("Charge").is_some());

        // Invalid AnimPlay in Edit mode must fail BEFORE entering Play mode!
        let bad_edit_play = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::AnimPlay {
                entity: knight_id,
                clip_or_state: "DoesNotExist".into(),
                crossfade: 0.0,
            },
            None,
        );
        assert!(bad_edit_play.is_err());
        assert!(!host.mode.is_playing(), "Invalid AnimPlay must NOT strand Edit session in Play mode");

        // 1. Activate GA.AnimSlam -> ctx.anim.get_state() sees "Idle", plays "Attack_Slam", yields on wait_anim_notify
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::GasActivateAbility {
                entity: knight_id,
                ability_id: "GA.AnimSlam".into(),
                target: Some(dummy_id),
            },
            None,
        )
        .unwrap();

        // Step 6 ticks (0.10s < 0.20s impact notify) -> Dummy MUST NOT have taken damage yet!
        host.step_sim(6, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let dummy_hp_early = host
            .play_world
            .as_ref()
            .unwrap()
            .ecs
            .get::<&AbilitySystemComp>(host.play_world.as_ref().unwrap().hecs_entity(dummy_id).unwrap())
            .unwrap()
            .attributes
            .get_current("Health")
            .unwrap();
        assert!((dummy_hp_early - 100.0).abs() < 1e-4, "Damage must NOT fire before Notify.Slam.Impact!");

        // Verify ctx.anim.set_ik_target + set_quantize_fps took effect cleanly!
        let inspect = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::AnimInspect { entity: knight_id }).unwrap(),
            )
            .unwrap();
        assert_eq!(inspect["current_state"], "Attack_Slam");
        assert_eq!(inspect["quantize_fps"], 15.0);

        // Step 10 more ticks (0.267s > 0.20s) -> Notify.Slam.Impact fires, waking wait_anim_notify & dealing 35 damage!
        host.step_sim(10, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let dummy_hp_after = host
            .play_world
            .as_ref()
            .unwrap()
            .ecs
            .get::<&AbilitySystemComp>(host.play_world.as_ref().unwrap().hecs_entity(dummy_id).unwrap())
            .unwrap()
            .attributes
            .get_current("Health")
            .unwrap();
        assert!(
            (dummy_hp_after - 65.0).abs() < 1e-4,
            "wait_anim_notify must wake coroutine at t=0.20s and deal 35 damage; got HP={dummy_hp_after}"
        );
        assert!(host.scripts.logs.iter().any(|l| l.message.contains("INIT_STATE:Idle")));
        assert!(host.scripts.logs.iter().any(|l| l.message.contains("SLAM_IMPACT_WOKE:35")));

        // 1b. Invalid AnimPlay / AnimSetParam in Play mode must preserve `self.play_world`!
        let bad_play = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::AnimPlay {
                entity: knight_id,
                clip_or_state: "MissingClip".into(),
                crossfade: 0.0,
            },
            None,
        );
        assert!(bad_play.is_err());
        assert!(host.play_world.is_some());

        // Test EngineCommand::AnimPlayLayer
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::AnimPlayLayer {
                entity: knight_id,
                layer_name: "overlay".into(),
                clip_name: "Idle".into(),
                mask: None,
                mode: None,
                blend_in: 0.0,
                blend_out: 0.05,
                looping: true,
            },
            None,
        )
        .unwrap();

        // 2. Test EngineCommand::AnimPlay + AnimSetParam + AnimScrub via RPC
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::AnimPlay {
                entity: knight_id,
                clip_or_state: "Idle".into(),
                crossfade: 0.0,
            },
            None,
        )
        .unwrap();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::AnimSetParam {
                entity: knight_id,
                param: "Charge".into(),
                value: AnimParamValue::Float(1.0),
            },
            None,
        )
        .unwrap();
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let inspect2 = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::AnimInspect { entity: knight_id }).unwrap(),
            )
            .unwrap();
        assert_eq!(
            inspect2["current_state"], "Attack_Slam",
            "AnimSetParam(Charge=1.0) must drive State Machine transition Idle -> Attack_Slam"
        );

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::AnimScrub {
                entity: knight_id,
                clip_or_state: Some("Attack_Slam".into()),
                time: 0.25,
            },
            None,
        )
        .unwrap();
        let inspect3 = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::AnimInspect { entity: knight_id }).unwrap(),
            )
            .unwrap();
        assert!((inspect3["state_time"].as_f64().unwrap() - 0.25).abs() < 1e-4);

        host.stop_play();
    }

    #[test]
    fn anim_phase4_showcase_luau_slam_skinning_mpm_and_stop_rollback() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            192,
            192,
            None,
        );
        host.install_test_samples();
        // Point script loader at workspace `scripts/` so `abilities/anim_slam.luau` loads cleanly
        let scripts_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scripts");
        host.scripts = LuauRuntime::new(&scripts_root).expect("LuauRuntime with workspace scripts/");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::LoadPreset {
                name: "anim_showcase".into(),
            },
            None,
        )
        .expect("LoadPreset anim_showcase");

        assert!(host.skinner.has_skinned_splats(), "SkinnedSlime must bind to GPU skinner");
        assert!(host.mpm.particle_count() > 0, "SlimeTargetJelly must build MPM particles");

        let find_entity = |h: &EngineHost, name: &str| -> EntityId {
            h.state
                .world
                .entity_ids()
                .iter()
                .copied()
                .find(|&id| {
                    h.state
                        .world
                        .entity_summary(id)
                        .map(|s| s.name == name)
                        .unwrap_or(false)
                })
                .unwrap_or_else(|| panic!("Entity '{name}' not found"))
        };
        let knight_id = find_entity(&host, "KnightPuppet");
        let slime_id = find_entity(&host, "SkinnedSlime");
        let jelly_id = find_entity(&host, "SlimeTargetJelly");
        let hammer_id = find_entity(&host, "KnightWarhammer");
        let rest_hammer_pos = host
            .state
            .world
            .export_blueprint(hammer_id)
            .unwrap()
            .transform
            .pos;

        // 1. Edit-mode non-destructive scrub preview + clean cross-entity switching (Puppet <-> Skinned)
        host.scrub_entity_animation(
            &gpu.device,
            &gpu.queue,
            knight_id,
            Some("Attack_Slam"),
            0.14,
        )
        .expect("Edit scrub Attack_Slam");
        assert!(host.is_edit_anim_preview_active());
        assert_eq!(host.edit_anim_preview_bones.len(), 1);
        assert!(host.edit_anim_preview_bones.contains_key(&knight_id));
        assert!(!host.pool.use_live, "Articulated puppet scrub must keep pool.use_live == false");

        // Switch scrub target to GPU-skinned SkinnedSlime -> clears KnightPuppet preview bones & enables live splats!
        host.scrub_entity_animation(&gpu.device, &gpu.queue, slime_id, Some("Wobble"), 0.50)
            .expect("Edit scrub SkinnedSlime");
        assert_eq!(host.edit_anim_preview_bones.len(), 1);
        assert!(host.edit_anim_preview_bones.contains_key(&slime_id));
        assert!(host.pool.use_live, "Skinned scrub must enable pool.use_live");

        // Switch scrub back to KnightPuppet -> clears SkinnedSlime live splats & preview bones!
        host.scrub_entity_animation(
            &gpu.device,
            &gpu.queue,
            knight_id,
            Some("Attack_Slam"),
            0.24,
        )
        .expect("Edit scrub KnightPuppet again");
        assert_eq!(host.edit_anim_preview_bones.len(), 1);
        assert!(host.edit_anim_preview_bones.contains_key(&knight_id));
        assert!(!host.pool.use_live, "Switching back to articulated puppet must disable pool.use_live");

        assert_eq!(
            host.state
                .world
                .export_blueprint(hammer_id)
                .unwrap()
                .transform
                .pos,
            rest_hammer_pos,
            "Edit scrub must NEVER mutate authoritative state.world!"
        );
        host.clear_edit_animation_preview(&gpu.device, &gpu.queue);
        assert!(!host.is_edit_anim_preview_active());
        assert!(host.edit_anim_preview_bones.is_empty());

        // 1b. Verify State Machine Any-State ("*") Trigger transitions KnightPuppet Idle -> Attack_Slam!
        host.enter_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::AnimSetParam {
                entity: knight_id,
                param: "Attack".into(),
                value: engine_anim::AnimParamValue::Trigger(true),
            },
            None,
        )
        .expect("AnimSetParam Attack trigger");
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        {
            let pw = host.play_world.as_ref().unwrap();
            let ap = pw
                .ecs
                .get::<&engine_anim::AnimPlayerComp>(pw.hecs_entity(knight_id).unwrap())
                .unwrap();
            assert_eq!(
                ap.current_state, "Attack_Slam",
                "State Machine '*' Trigger('Attack') must transition KnightPuppet from Idle -> Attack_Slam"
            );
        }
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        // 2. Enter Play, activate GA.AnimSlam -> Luau waits for Notify.Slam.Impact -> damages Jelly!
        host.enter_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::GasActivateAbility {
                entity: knight_id,
                ability_id: "GA.AnimSlam".into(),
                target: Some(jelly_id),
            },
            None,
        )
        .expect("Activate GA.AnimSlam");

        // Advance 25 ticks @ 60Hz (~0.42s, well past Notify.Slam.Impact at t=0.24s)
        host.step_sim(25, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let pw = host.play_world.as_ref().expect("active play world");
        let je = pw.hecs_entity(jelly_id).unwrap();
        let jelly_hp = pw
            .ecs
            .get::<&AbilitySystemComp>(je)
            .unwrap()
            .attributes
            .get_current("Health")
            .unwrap();
        assert!(
            jelly_hp < 150.0,
            "GA.AnimSlam wait_anim_notify('Notify.Slam.Impact') must damage SlimeTargetJelly (got HP={jelly_hp})"
        );
        // Verify Knight's warhammer actually moved during Play
        let hammer_play_pos = pw.export_blueprint(hammer_id).unwrap().transform.pos;
        assert!(
            Vec3::from(hammer_play_pos).distance(Vec3::from(rest_hammer_pos)) > 0.05,
            "Socket-attached KnightWarhammer must move during Attack_Slam!"
        );

        // 3. Stop Play rolls back cleanly with ZERO mutation to Edit world
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(!host.mode.is_playing());
        let edit_jelly_hp = host
            .state
            .world
            .ecs
            .get::<&AbilitySystemComp>(host.state.world.hecs_entity(jelly_id).unwrap())
            .unwrap()
            .attributes
            .get_base("Health")
            .unwrap();
        assert!((edit_jelly_hp - 150.0).abs() < 1e-4);
    }

    #[test]
    fn terrain_phase2_trails_crater_and_stop_rollback() {
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_gpu::context::GpuContext;
        use engine_terrain::{TerrainComp, TerrainGenConfig};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 32,
            grid_z: 32,
            chunk_size: 16,
            cell_size: 0.25,
            amplitude: 0.2,
            terrace_steps: None,
            water_level: None,
            ..Default::default()
        });
        tc.ensure_grid();

        let mut world = GameWorld::new(SceneMeta {
            name: "TerrainPhase2RuntimeTest".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let tid = world.spawn_blueprint(EntityBlueprint { name: "MainTerrain".into(),
..Default::default() }.with_comp("terrain", &(tc)));
        world.rebuild_children_and_transforms();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            160,
            120,
            None,
        );
        host.install_test_samples();
        host.state.world = world;
        host.state.dirty.full_asset_rebuild = true;
        host.run_sync_schedule(&gpu.device, &gpu.queue, None)
            .expect("sync terrain");
        assert!(host.terrain_trails.has_terrain_splats());

        let rest_center_h = {
            let e = host.state.world.hecs_entity(tid).unwrap();
            let tc_ref = host.state.world.ecs.get::<&TerrainComp>(e).unwrap();
            tc_ref.sample_world(Mat4::IDENTITY, 0.0, 0.0).height
        };

        // Enter Play, stamp a trail, step 2 frames -> GPU trails compute pass dispatches!
        host.enter_play();
        host.inject_play_terrain_trail(0.0, 0.0, TrailChannel::Print, 0.6, 1.0)
            .expect("inject trail");
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(
            host.terrain_trails.dispatch_count() > 0,
            "GpuTerrainTrails compute pass must dispatch in Play mode"
        );

        // Runtime Play-mode crater deformation mutates play_world ONLY
        let bakes_before = host.state.assets.bake_count();
        host.apply_play_terrain_crater(&gpu.device, &gpu.queue, 0.0, 0.0, 1.2, 0.65)
            .expect("runtime crater");
        host.step_sim(1, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let bakes_after = host.state.assets.bake_count();
        assert!(
            bakes_after > bakes_before,
            "crater must re-bake dirty chunks: before={bakes_before}, after={bakes_after}"
        );

        let play_center_h = {
            let pw = host.play_world.as_ref().unwrap();
            let e = pw.hecs_entity(tid).unwrap();
            let tc_ref = pw.ecs.get::<&TerrainComp>(e).unwrap();
            tc_ref.sample_world(Mat4::IDENTITY, 0.0, 0.0).height
        };
        assert!(
            play_center_h < rest_center_h - 0.25,
            "Play crater must depress terrain center: rest={rest_center_h:.3}, play={play_center_h:.3}"
        );

        // Stop Play -> Edit world MUST remain 100% untouched & clean rollback restores rest state!
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let edit_after_stop_h = {
            let e = host.state.world.hecs_entity(tid).unwrap();
            let tc_ref = host.state.world.ecs.get::<&TerrainComp>(e).unwrap();
            tc_ref.sample_world(Mat4::IDENTITY, 0.0, 0.0).height
        };
        assert!(
            (edit_after_stop_h - rest_center_h).abs() < 1e-4,
            "Stop must restore exact Edit terrain height with zero leak"
        );
    }

    #[test]
    fn terrain_phase2_mpm_crater_immediate_paused_overlay_and_sync_fast_parity() {
        use engine_ecs::components::*;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_gpu::context::GpuContext;
        use engine_terrain::{TerrainComp, TerrainGenConfig};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        // 1. Non-MPM `sync_instances_fast` must preserve TerrainComp `MAT_EXT_OVERRIDE_META == 0`
        let mut world_static = GameWorld::new(SceneMeta::default());
        let st_tid = world_static.spawn_blueprint(EntityBlueprint { name: "FastSyncTerrain".into(),
..Default::default() }.with_comp("terrain", &(TerrainComp::new(TerrainGenConfig {
                grid_x: 17,
                grid_z: 17,
                chunk_size: 16,
                cell_size: 0.25,
                amplitude: 0.2,
                terrace_steps: None,
                ..Default::default()
            }))).with_comp("material", &(PixelMaterialComp::default())));
        world_static.rebuild_children_and_transforms();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            128,
            96,
            None,
        );
        host.install_test_samples();
        host.state.world = world_static;
        host.state.dirty.full_asset_rebuild = true;
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();

        // Edit Transform -> triggers sync_instances_fast
        {
            let e = host.state.world.hecs_entity(st_tid).unwrap();
            let mut tr = host.state.world.ecs.get::<&mut Transform>(e).unwrap();
            tr.pos[0] = 1.5;
        }
        host.state.world.rebuild_children_and_transforms();
        host.sync_instances_fast(&gpu.device, &gpu.queue);
        let mat_slot = host.entity_to_material[&st_tid] as usize;
        assert_eq!(
            (host.pool.materials_cpu[mat_slot].packed_ext[2] >> 16) & 1,
            0,
            "sync_instances_fast must keep MAT_EXT_OVERRIDE_META == 0 on TerrainComp"
        );

        // 2. MPM + TerrainComp: crater immediately after enter_play() (before first physics flush),
        //    step 15 frames, spawn a Play overlay entity, pause & stamp 2nd crater -> verify:
        //    (a) base_instance_count does not leak, (b) live MPM particles do NOT teleport to t=0!
        let mut world_mpm = GameWorld::new(SceneMeta {
            name: "MpmCraterTest".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let mut tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 17,
            grid_z: 17,
            chunk_size: 16,
            cell_size: 0.3,
            amplitude: 0.0,
            terrace_steps: None,
            water_level: None,
            ..Default::default()
        });
        tc.scatter_rules.clear();
        world_mpm.spawn_blueprint(EntityBlueprint { name: "FlatValley".into(),
..Default::default() }.with_comp("terrain", &(tc)));
        world_mpm.spawn_blueprint(EntityBlueprint { name: "DropBall".into(),
transform: Transform {
                pos: [0.0, 1.5, 0.0],
                ..Default::default()
            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.3 },
                ..Default::default()
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("mpm_body", &(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                ..Default::default()
            })));
        world_mpm.rebuild_children_and_transforms();

        host.state.world = world_mpm;
        host.state.dirty.full_asset_rebuild = true;
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        let initial_base_instances = host.pool.base_instance_count;
        let first_mpm_rest_y = host.pool_splats_cpu[0].pos_density[1];

        host.enter_play();
        assert!(host.pending_mpm_reset);
        // Stamp crater BEFORE first flush -> pending_mpm_reset must flush first and NOT erase crater!
        host.apply_play_terrain_crater(&gpu.device, &gpu.queue, 0.0, 0.0, 1.0, 0.7)
            .expect("immediate crater");
        assert!(!host.pending_mpm_reset);

        // Simulate 20 frames so DropBall falls well below its t=0 rest Y
        host.step_sim(20, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let stats_mid = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats_mid.nan_count, 0);
        assert!(
            stats_mid.min_y < first_mpm_rest_y - 0.3,
            "DropBall must have fallen under gravity"
        );

        // Spawn a transient Play overlay entity, sync overlay, then stamp a 2nd crater while PAUSED (0 ticks!)
        if let Some(ref mut pw) = host.play_world {
            pw.spawn_blueprint(EntityBlueprint { name: "VfxSpark".into(),
transform: Transform {
                    pos: [1.0, 1.0, 0.0],
                    ..Default::default()
                },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.15 },
                    ..Default::default()
                })).with_comp("material", &(PixelMaterialComp::default())));
            pw.rebuild_children_and_transforms();
        }
        let pw_clone = host.play_world.take().unwrap();
        host.sync_play_mpm_live_overlay(&gpu.device, &gpu.queue, &pw_clone);
        host.play_world = Some(pw_clone);
        assert_eq!(host.pool.base_instance_count, initial_base_instances);
        assert!(host.pool.instances_cpu.len() as u32 > initial_base_instances);

        host.mode = EngineMode::Play { paused: true };
        host.apply_play_terrain_crater(&gpu.device, &gpu.queue, 0.5, 0.5, 0.8, 0.5)
            .expect("paused crater");
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        // base_instance_count must NEVER absorb overlay instances!
        assert_eq!(
            host.pool.base_instance_count, initial_base_instances,
            "apply_play_terrain_crater must not leak overlay instances into base_instance_count"
        );
        // Read back live_splats_buf[0] -> must STILL be at fallen Y, NOT reverted to rest_y!
        let byte_len = std::mem::size_of::<SplatGpu>() as u64;
        let rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("live_splat0_rb"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&host.pool.live_splats_buf, 0, &rb, 0, byte_len);
        gpu.queue.submit(Some(enc.finish()));
        let sl = rb.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);
        let mapped = sl.get_mapped_range();
        let live0: &[SplatGpu] = bytemuck::cast_slice(&mapped);
        assert!(
            live0[0].pos_density[1] < first_mpm_rest_y - 0.2,
            "Paused crater must NOT teleport live MPM splat back to rest pose: rest={first_mpm_rest_y:.3}, live={:.3}",
            live0[0].pos_density[1]
        );
        drop(mapped);

        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(!host.mode.is_playing());
    }

    #[test]
    fn terrain_phase3_luau_crater_and_rpc_live_sample_with_stop_rollback() {
        use engine_ecs::components::ScriptComp;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_gpu::context::GpuContext;
        use engine_terrain::{TerrainComp, TerrainGenConfig};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut world = GameWorld::new(SceneMeta::default());
        let tid = world.spawn_blueprint(EntityBlueprint { name: "PlayTerrain".into(),
..Default::default() }.with_comp("terrain", &(TerrainComp::new(TerrainGenConfig {
                grid_x: 17,
                grid_z: 17,
                chunk_size: 16,
                cell_size: 0.25,
                amplitude: 0.0,
                terrace_steps: None,
                water_level: None,
                ..Default::default()
            }))));
        world.spawn_blueprint(EntityBlueprint { name: "SlamActor".into(),
..Default::default() }.with_comp("script", &(ScriptComp {
                script_path: "inline/phase3_crater".into(),
                enabled: true,
                params: BTreeMap::new(),
            })));
        world.rebuild_children_and_transforms();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            128,
            96,
            None,
        );
        host.install_test_samples();
        host.state.world = world;
        host.state.dirty.full_asset_rebuild = true;
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();

        host.scripts.register_inline_module(
            "inline/phase3_crater",
            r#"
            return {
                on_init = function(ctx)
                    ctx.terrain.stamp_crater(0.0, 0.0, 1.0, 0.65)
                    ctx.terrain.add_trail(0.0, 0.0, "print", 0.8, 1.0)
                end
            }
            "#,
        );

        let edit_h0 = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::TerrainSample {
                    entity: Some(tid),
                    x: 0.0,
                    z: 0.0,
                })
                .unwrap(),
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();

        host.enter_play();
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let play_h = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::TerrainSample {
                    entity: None,
                    x: 0.0,
                    z: 0.0,
                })
                .unwrap(),
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();
        assert!(
            play_h < edit_h0 - 0.25,
            "Luau ctx.terrain.stamp_crater must depress live Play terrain: edit={edit_h0:.3}, play={play_h:.3}"
        );
        // Verify exact 1x depth (zero 2x double-stamping between flush_commands and EngineHost!)
        let mut ref_tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 17,
            grid_z: 17,
            chunk_size: 16,
            cell_size: 0.25,
            amplitude: 0.0,
            terrace_steps: None,
            water_level: None,
            ..Default::default()
        });
        ref_tc.stamp_crater_local(0.0, 0.0, 1.0, 0.65);
        let expected_h = ref_tc.sample_world(Mat4::IDENTITY, 0.0, 0.0).height as f64;
        assert!(
            (play_h - expected_h).abs() < 1e-4,
            "Luau Play crater must stamp exact 1x depth (no double-stamp!): play={play_h:.4}, expected={expected_h:.4}"
        );
        assert!(
            host.terrain_trails.dispatch_count() > 0,
            "Luau ctx.terrain.add_trail must trigger GpuTerrainTrails dispatch"
        );

        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let edit_after = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::TerrainSample {
                    entity: Some(tid),
                    x: 0.0,
                    z: 0.0,
                })
                .unwrap(),
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();
        assert!(
            (edit_after - edit_h0).abs() < 1e-4,
            "Stop must restore exact Edit terrain height"
        );

        // Pre-Play guard: calling inject_play_terrain_trail on a scene with NO terrain must NOT enter Play!
        host.state.world = GameWorld::new(SceneMeta::default());
        host.state.dirty.full_asset_rebuild = true;
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        assert!(!host.mode.is_playing());
        assert!(
            host.inject_play_terrain_trail(0.0, 0.0, TrailChannel::Print, 0.5, 1.0)
                .is_err()
        );
        assert!(
            !host.mode.is_playing(),
            "Failed inject_play_terrain_trail must leave host in Edit mode"
        );
    }

    #[test]
    fn terrain_phase4_valley_showcase_crater_slam_mpm_flow_and_stop_rollback() {
        use engine_gpu::context::GpuContext;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            160,
            120,
            None,
        );
        host.install_test_samples();
        // Resolve scripts root robustly whether test cwd is workspace root or crate dir
        let workspace_scripts = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scripts");
        host.scripts = LuauRuntime::new(workspace_scripts).expect("scripts root");
        host.scripts.register_cue_handler_module("cues/combat_cues");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "terrain_valley".into(),
            },
            None,
        )
        .expect("load terrain_valley preset");

        assert!(host.mpm.particle_count() > 200, "terrain_valley must have live MPM bodies");
        assert!(host.terrain_trails.has_terrain_splats(), "terrain_valley must bind TerrainTrails");

        let knight_id = host
            .state
            .world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "KnightPuppet")
            .expect("KnightPuppet")
            .id;
        let jelly_id = host
            .state
            .world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "ValleyJellyBall")
            .expect("ValleyJellyBall")
            .id;
        let knight_pos = host
            .state
            .world
            .ecs
            .get::<&GlobalTransform>(host.state.world.hecs_entity(knight_id).unwrap())
            .unwrap()
            .0
            .transform_point3(Vec3::ZERO);
        let impact_x = knight_pos.x + 0.95;
        let impact_z = knight_pos.z - 0.15;

        let rest_h = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::TerrainSample {
                    entity: None,
                    x: impact_x,
                    z: impact_z,
                })
                .unwrap(),
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();

        // Enter Play, activate GA.CraterSlam (`scripts/abilities/crater_slam.luau`), step 30 frames (0.5s)!
        host.enter_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasActivateAbility {
                entity: knight_id,
                ability_id: "GA.CraterSlam".into(),
                target: Some(jelly_id),
            },
            None,
        )
        .expect("activate GA.CraterSlam");
        host.step_sim(30, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let play_h = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::TerrainSample {
                    entity: None,
                    x: impact_x,
                    z: impact_z,
                })
                .unwrap(),
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();
        assert!(
            play_h < rest_h - 0.25,
            "GA.CraterSlam must carve live Play crater: rest={rest_h:.3}, play={play_h:.3}"
        );
        let valley_id = host
            .play_world
            .as_ref()
            .unwrap()
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "ValleyTerrain")
            .expect("ValleyTerrain")
            .id;
        let play_trail_count = host
            .play_world
            .as_ref()
            .unwrap()
            .ecs
            .get::<&engine_terrain::TerrainComp>(
                host.play_world.as_ref().unwrap().hecs_entity(valley_id).unwrap(),
            )
            .unwrap()
            .active_trails
            .len();
        assert!(
            play_trail_count > 0,
            "GA.CraterSlam + Footstep notifies must inject live TerrainTrail contacts (got 0)"
        );
        assert!(host.terrain_trails.dispatch_count() > 0);

        let jelly_hp_play = host
            .play_world
            .as_ref()
            .unwrap()
            .ecs
            .get::<&AbilitySystemComp>(host.play_world.as_ref().unwrap().hecs_entity(jelly_id).unwrap())
            .unwrap()
            .attributes
            .get_current("Health")
            .unwrap();
        assert!(
            jelly_hp_play < 150.0,
            "ValleyJellyBall must take CraterSlam GAS damage: hp={jelly_hp_play}"
        );

        let mpm_stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(mpm_stats.nan_count, 0, "Zero MPM NaNs in terrain_valley");
        assert!(
            mpm_stats.max_speed > 0.25 && mpm_stats.avg_speed > 0.05,
            "MPM fluid/jelly/snow actors must actively move under gravity, river flow & slam blast (max={:.3}, avg={:.3})",
            mpm_stats.max_speed,
            mpm_stats.avg_speed
        );

        // Stop -> 100% lossless rollback of terrain height, trails, deltas AND GAS Health!
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let edit_h_after = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::TerrainSample {
                    entity: None,
                    x: impact_x,
                    z: impact_z,
                })
                .unwrap(),
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();
        assert!(
            (edit_h_after - rest_h).abs() < 1e-4,
            "Stop must restore exact Edit terrain height: rest={rest_h:.4}, after={edit_h_after:.4}"
        );
        let edit_tc_after = host
            .state
            .world
            .ecs
            .get::<&engine_terrain::TerrainComp>(host.state.world.hecs_entity(valley_id).unwrap())
            .unwrap();
        assert!(
            edit_tc_after.active_trails.is_empty(),
            "Stop must clear Play terrain trails from Edit world"
        );
        assert!(
            edit_tc_after.height_deltas.is_empty(),
            "Stop must not leak Play crater height_deltas into Edit world"
        );
        drop(edit_tc_after);

        let edit_asc_after = host
            .state
            .world
            .ecs
            .get::<&AbilitySystemComp>(host.state.world.hecs_entity(jelly_id).unwrap())
            .unwrap();
        let edit_hp_base = edit_asc_after.attributes.get_base("Health").unwrap();
        let edit_hp_curr = edit_asc_after.attributes.get_current("Health").unwrap();
        assert!((edit_hp_base - 150.0).abs() < 1e-4);
        assert!((edit_hp_curr - 150.0).abs() < 1e-4);
    }

    #[test]
    fn living_world_wave2_pcg_chemistry_wildfire_and_watchtower_collapse_rollback() {
        let gpu = engine_gpu::context::GpuContext::new_headless().expect("headless GPU");
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();

        // 1. Compile deterministic PCG Living Valley recipe into Edit world
        let recipe = engine_pcg::PcgWorldRecipe::living_valley_default();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PcgCompileWorld {
                recipe,
                seed_chemistry: true,
                replace_world: true,
            },
            None,
        )
        .expect("pcg compile world");
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let edit_entity_count = host.state.world.entity_count();
        let entities = host.state.world.list_entities(None);
        let bridge_id = entities
            .iter()
            .find(|e| e.name.contains("WoodenBridge") || e.name.contains("Bridge"))
            .expect("PCG WoodenBridge entity")
            .id;
        let tower_id = entities
            .iter()
            .find(|e| e.name.contains("Watchtower") || e.name.contains("Tower"))
            .expect("PCG Watchtower entity")
            .id;

        let bridge_edit_voxels = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::DestructInspect { entity: bridge_id }).unwrap(),
            )
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        let tower_edit_voxels = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::DestructInspect { entity: tower_id }).unwrap(),
            )
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        assert!(bridge_edit_voxels > 40 && tower_edit_voxels > 100);

        let bridge_pos = host
            .state
            .world
            .ecs
            .get::<&GlobalTransform>(host.state.world.hecs_entity(bridge_id).unwrap())
            .unwrap()
            .0
            .w_axis
            .truncate();
        let tower_pos = host
            .state
            .world
            .ecs
            .get::<&GlobalTransform>(host.state.world.hecs_entity(tower_id).unwrap())
            .unwrap()
            .0
            .w_axis
            .truncate();

        // 2. Enter Play mode -> EnvironmentField seeds from ValleyTerrain & uploads Rgba32Float GPU texture
        host.enter_play();
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(
            host.chemistry_surface.is_active(),
            "GpuChemistrySurface must activate in Play mode"
        );
        assert!(
            host.chemistry_surface.dispatch_count() > 0,
            "chemistry_surface.wgsl must dispatch in Play mode"
        );
        let chem_snap0 = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::ChemistryInspect { entity: None }).unwrap(),
            )
            .unwrap();
        assert!(
            chem_snap0["wet_cells"].as_u64().unwrap_or(0) > 0,
            "Terrain-seeded river must populate wet_cells: {chem_snap0}"
        );

        // 3. Inject wildfire onto the WoodenBridge and step chemistry -> flammable wood burns!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [bridge_pos.x, bridge_pos.z],
                radius: 2.2,
                element: ElementKind::Fire,
                strength: 1.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("inject fire on bridge");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryStep {
                steps: 12,
                dt: Some(1.0 / 20.0),
                edit_persistent: false,
            },
            None,
        )
        .expect("step chemistry");
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let bridge_play_voxels = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::DestructInspect { entity: bridge_id }).unwrap(),
            )
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        assert!(
            bridge_play_voxels < bridge_edit_voxels,
            "Wildfire chemistry must burn flammable WoodenBridge voxels: before={bridge_edit_voxels}, after={bridge_play_voxels}"
        );

        // 4. Blast Watchtower base pillars -> upper watchtower detaches as DynamicRigid MPM debris!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::DestructBlast {
                entity: Some(tower_id),
                world_center: [tower_pos.x, tower_pos.y + 0.6, tower_pos.z],
                radius: 1.9,
                power: 8.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("blast watchtower base");
        host.step_sim(16, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let tower_play_voxels = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::DestructInspect { entity: tower_id }).unwrap(),
            )
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        assert!(
            tower_play_voxels < tower_edit_voxels,
            "Blast must remove Watchtower voxels & detach upper island: before={tower_edit_voxels}, after={tower_play_voxels}"
        );
        let play_entity_count = host.play_world.as_ref().unwrap().entity_count();
        assert!(
            play_entity_count > edit_entity_count,
            "Watchtower collapse must spawn independent DynamicRigid DebrisIsland entities: edit={edit_entity_count}, play={play_entity_count}"
        );
        assert!(
            host.mpm.rigid_body_count() > 0 && host.mpm.particle_count() > 0,
            "Detached DebrisIsland must activate GPU MPM DynamicRigid solver (rb={}, p={})",
            host.mpm.rigid_body_count(),
            host.mpm.particle_count()
        );
        let mpm_stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(mpm_stats.nan_count, 0, "Zero NaNs in falling voxel rigid debris");

        // 5. Export live chemistry heatmap PNG via RPC
        let heatmap_path = std::env::temp_dir().join("splax_wave2_chem_heatmap_test.png");
        let _ = std::fs::remove_file(&heatmap_path);
        let heat_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.chem_export_heatmap",
                serde_json::json!({ "out": heatmap_path }),
            )
            .expect("export chemistry heatmap");
        assert!(heatmap_path.exists(), "Heatmap PNG must be written: {heat_res}");
        let _ = std::fs::remove_file(&heatmap_path);

        // 6. Stop Play -> 100% lossless rollback of Edit entities, voxel volumes, and GPU chemistry surface!
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(host.play_world.is_none());
        assert_eq!(
            host.state.world.entity_count(),
            edit_entity_count,
            "Stop must remove all Play-spawned DebrisIsland entities"
        );
        let bridge_restored_voxels = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::DestructInspect { entity: bridge_id }).unwrap(),
            )
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        let tower_restored_voxels = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::DestructInspect { entity: tower_id }).unwrap(),
            )
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        assert_eq!(bridge_restored_voxels, bridge_edit_voxels);
        assert_eq!(tower_restored_voxels, tower_edit_voxels);
        assert!(!host.chemistry_surface.is_active());
    }

    #[test]
    fn living_world_wave2_mpm_crater_preserves_voxels_and_chemistry_deactivate_restores() {
        let gpu = engine_gpu::context::GpuContext::new_headless().expect("headless GPU");
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();

        let recipe = engine_pcg::PcgWorldRecipe::living_valley_default();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PcgCompileWorld {
                recipe,
                seed_chemistry: true,
                replace_world: true,
            },
            None,
        )
        .expect("pcg compile world");

        // Add an MPM dynamic elastic sphere high above the valley so MPM solver is active
        let ball_bp = EntityBlueprint { name: "TestMpmSphere".into(),
transform: Transform {
                pos: [0.0, 4.5, 0.0],
                rot_deg: [0.0; 3],
                scale: [1.0; 3],
            },
..EntityBlueprint::default() }.with_comp("sdf", &(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.45 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.14),
                ..ProceduralSdfComp::default()
            })).with_comp("material", &(PixelMaterialComp::default())).with_comp("mpm_body", &(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                ..MpmBodyComp::default()
            }));
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::SpawnEntity { blueprint: ball_bp },
            None,
        )
        .expect("spawn mpm sphere");
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        // Verify Finding #4: bake_world_with_assets includes DestructibleVoxelComp splats
        let mut tmp_assets = AssetServer::new();
        let baked_cpu = engine_scene::scene_doc::bake_world_with_assets(
            &host.state.world,
            &mut tmp_assets,
            Some(host.state.bake_resolution),
        );
        assert!(
            baked_cpu.splats.len() > 2000,
            "bake_world_with_assets must emit terrain + voxel splats (got {})",
            baked_cpu.splats.len()
        );

        host.enter_play();
        host.step_sim(10, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(host.mpm.particle_count() > 0);
        let splats_before_crater = host.pool_splats_cpu.len();
        let chem_meta_before = host.chemistry_surface.total_meta();
        let stats_before = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert!(stats_before.avg_speed > 0.1, "MPM sphere should be falling");

        // Finding #1: Play terrain crater in MPM scene must preserve static voxel splats & chem bindings
        host.apply_play_terrain_crater(&gpu.device, &gpu.queue, 2.0, 2.0, 1.0, 0.4)
            .expect("apply play crater");
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let splats_after_crater = host.pool_splats_cpu.len();
        assert!(
            splats_after_crater + 500 >= splats_before_crater,
            "MPM terrain crater must NOT erase static DestructibleVoxelComp splats: before={splats_before_crater}, after={splats_after_crater}"
        );
        assert!(
            host.chemistry_surface.total_meta() > 0
                && host.chemistry_surface.total_meta() + 500 >= chem_meta_before,
            "MPM terrain crater must rebuild chemistry_surface_bindings cleanly"
        );

        // Finding #2: Static voxel carve with 0 spawned islands must NOT reset live MPM particle motion!
        let tower_id = host
            .play_world
            .as_ref()
            .unwrap()
            .list_entities(None)
            .into_iter()
            .find(|e| e.name.contains("Watchtower") || e.name.contains("Tower"))
            .expect("Watchtower")
            .id;
        let tower_pos = host
            .play_world
            .as_ref()
            .unwrap()
            .ecs
            .get::<&GlobalTransform>(host.play_world.as_ref().unwrap().hecs_entity(tower_id).unwrap())
            .unwrap()
            .0
            .w_axis
            .truncate();
        host.handle_destruct_blast(
            &gpu.device,
            &gpu.queue,
            Some(tower_id),
            [tower_pos.x, tower_pos.y + 0.3, tower_pos.z + 0.9],
            0.45,
            5.0,
        )
        .expect("small corner carve");
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let stats_after_carve = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert!(
            stats_after_carve.avg_speed > 0.1,
            "Static voxel carve with 0 islands must preserve live MPM velocities (avg_speed={:.3})",
            stats_after_carve.avg_speed
        );

        // Finding #3: Deactivating chemistry mid-Play must still dispatch its GPU restore pass!
        let dispatches_before = host.chemistry_surface.dispatch_count();
        host.chemistry_surface.deactivate_and_restore();
        assert!(
            host.chemistry_surface.needs_pass(),
            "deactivate_and_restore must request a one-shot restore pass"
        );
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(
            host.chemistry_surface.dispatch_count() > dispatches_before,
            "EngineHost must dispatch the chemistry restore pass when deactivated"
        );
        assert!(!host.chemistry_surface.needs_pass());

        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    }

    #[test]
    fn rpc_asset_export_and_import_roundtrip_with_undo() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();
        // Load floating_island preset
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::LoadPreset {
                name: "floating_island".to_string(),
            },
            None,
        )
        .unwrap();

        let disc = host
            .handle_rpc(&gpu.device, &gpu.queue, "rpc.discover", serde_json::Value::Null)
            .unwrap();
        let methods = disc["methods"].as_array().unwrap();
        assert!(methods.iter().any(|m| m == "engine.asset_export"));
        assert!(methods.iter().any(|m| m == "engine.asset_import"));

        let dir = std::env::temp_dir().join("splax_phase2_rpc_interop");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Export full scene to .spz, .compressed.ply, .glb (mesh + gaussian-spz)
        let spz_path = dir.join("island.spz");
        let spz_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_export",
                serde_json::json!({ "out": spz_path }),
            )
            .unwrap();
        assert!(spz_res["splat_count"].as_u64().unwrap() > 100);
        assert!(spz_res["compression_ratio"].as_f64().unwrap() > 3.0);

        let cply_path = dir.join("island.compressed.ply");
        let cply_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_export",
                serde_json::json!({ "out": cply_path }),
            )
            .unwrap();
        assert!(cply_res["splat_count"].as_u64().unwrap() > 100);

        let glb_spz_path = dir.join("island_spz.glb");
        let glb_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_export",
                serde_json::json!({ "out": glb_spz_path, "gltf_mode": "gaussian-spz" }),
            )
            .unwrap();
        assert!(glb_res["splat_count"].as_u64().unwrap() > 100);

        // 2. Import the .spz back into the scene via engine.asset_import (Undo/Redo-safe!)
        let count_before = host.state.world.entity_count();
        let imp = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_import",
                serde_json::json!({
                    "path": spz_path,
                    "name": "ReimportedIsland",
                    "pos": [4.0, 0.0, 0.0]
                }),
            )
            .unwrap();
        assert_eq!(imp["name"], "ReimportedIsland");
        assert_eq!(host.state.world.entity_count(), count_before + 1);

        // 3. Undo & Redo must cleanly remove and restore the imported entity!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        assert_eq!(host.state.world.entity_count(), count_before);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Redo { steps: 1 },
            None,
        )
        .unwrap();
        assert_eq!(host.state.world.entity_count(), count_before + 1);

        // 4. Non-existent entity ID export returns explicit "Entity ... not found"
        let missing_err = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_export",
                serde_json::json!({ "out": dir.join("missing.spz"), "entity": EntityId(999_999) }),
            )
            .unwrap_err();
        assert!(
            missing_err.1.contains("Entity 999999 not found"),
            "unexpected error: {}",
            missing_err.1
        );

        // 5. Importing while in Play mode must be rejected cleanly
        host.enter_play();
        let play_imp_err = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_import",
                serde_json::json!({ "path": spz_path }),
            )
            .unwrap_err();
        assert!(play_imp_err.1.contains("Stop Play mode"));
        host.stop_play();

        // 6. Legacy SplatAssetRefComp JSON/RON without new fields defaults stylize_pixel to true
        let legacy: SplatAssetRefComp =
            serde_json::from_str(r#"{"asset":0,"source_uri":"legacy.ply"}"#).unwrap();
        assert!(legacy.stylize_pixel);
        assert!(legacy.import_res.is_none());
        assert!(legacy.max_splats.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rpc_vox_lossless_export_import_destructible_blast_and_stop_rollback() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();

        // Spawn a small destructible crate stack
        let dv = DestructibleVoxelComp::new(
            engine_destruct::VoxelRecipe::CrateStack {
                width: 6,
                height: 6,
                depth: 6,
            },
            0.20,
        );
        let receipt = host
            .execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint { name: "SourceCrate".to_string(),
..Default::default() }.with_comp("destructible_voxel", &(dv)),
                },
                None,
            )
            .unwrap();
        let src_id = receipt.affected_entity.unwrap();

        let dir = std::env::temp_dir().join("splax_phase2_vox_destruct");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vox_path = dir.join("crate.vox");

        // Lossless .vox export of the DestructibleVoxelComp entity
        let exp = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_export",
                serde_json::json!({ "out": vox_path, "entity": src_id }),
            )
            .unwrap();
        let exported_voxels = exp["splat_count"].as_u64().unwrap();
        assert!(exported_voxels >= 100);

        // Re-import as a brand new DestructibleVoxelComp entity!
        let imp = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_import",
                serde_json::json!({
                    "path": vox_path,
                    "name": "ImportedVoxCrate",
                    "as_destructible": true,
                    "res": 0.20,
                    "pos": [3.0, 0.0, 0.0]
                }),
            )
            .unwrap();
        assert_eq!(imp["as_destructible"], true);
        assert_eq!(imp["splat_count"].as_u64().unwrap(), exported_voxels);
        let imp_id: EntityId = serde_json::from_value(imp["entity_id"].clone()).unwrap();

        // Enter Play mode, blast the imported .vox destructible, verify voxels removed, then Stop rollback!
        host.enter_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let play_before = {
            let pw = host.active_world();
            let e = pw.hecs_entity(imp_id).unwrap();
            pw.ecs
                .get::<&DestructibleVoxelComp>(e)
                .unwrap()
                .inspect_snapshot()
                .current_solid_count
        };
        assert_eq!(play_before as u64, exported_voxels);

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::DestructBlast {
                entity: Some(imp_id),
                world_center: [3.0, 0.6, 0.0],
                radius: 0.65,
                power: 5.0,
                edit_persistent: false,
            },
            None,
        )
        .unwrap();
        let play_after = {
            let pw = host.active_world();
            let e = pw.hecs_entity(imp_id).unwrap();
            pw.ecs
                .get::<&DestructibleVoxelComp>(e)
                .unwrap()
                .inspect_snapshot()
                .current_solid_count
        };
        assert!(
            play_after < play_before,
            "Blast should remove voxels from imported .vox destructible ({play_after} < {play_before})"
        );

        // Stop Play -> Edit snapshot must be 100% untouched!
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let edit_restored = {
            let ew = host.active_world();
            let e = ew.hecs_entity(imp_id).unwrap();
            ew.ecs
                .get::<&DestructibleVoxelComp>(e)
                .unwrap()
                .inspect_snapshot()
                .current_solid_count
        };
        assert_eq!(edit_restored, play_before);

        // Inactive DestructibleVoxelComp entity must NOT bypass active check on .vox export
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::PatchEntity {
                id: imp_id,
                patch: engine_ecs::world::EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        let inactive_err = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.asset_export",
                serde_json::json!({ "out": dir.join("hidden.vox"), "entity": imp_id }),
            )
            .unwrap_err();
        assert!(
            inactive_err.1.contains("No active splats"),
            "inactive .vox export should fail consistently, got: {}",
            inactive_err.1
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn authoring_showcase_preset_ron_roundtrip_and_per_splat_paint_gpu_materials() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::LoadPreset {
                name: "authoring_showcase".to_string(),
            },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(
            host.pool_splats_cpu.len() > 2000,
            "authoring_showcase should bake rich splats, got {}",
            host.pool_splats_cpu.len()
        );

        // Verify RON roundtrip preserves SplatPaintLayerComp, SpriteExtrudeComp, and SDF modifiers
        let ron_path = std::env::temp_dir().join("splax_authoring_showcase_rt.ron");
        let doc = SceneDoc::from_world(&host.state.world);
        doc.save_ron(&ron_path).expect("RON serialize authoring_showcase");
        let parsed = SceneDoc::load_from_path(&ron_path).expect("RON parse authoring_showcase");
        let _ = std::fs::remove_file(&ron_path);
        assert_eq!(parsed.entities.len(), doc.entities.len());

        // Verify PaintedRuneMonolith has INSTANCE_FLAG_PER_SPLAT_MAT & painted slots 1, 2, 5
        let hero_id = host
            .state
            .world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "PaintedRuneMonolith")
            .expect("PaintedRuneMonolith")
            .id;
        let inst_idx = *host
            .entity_to_instance
            .get(&hero_id)
            .expect("hero instance");
        let inst = host.pool.instances_cpu[inst_idx as usize];
        assert_ne!(
            inst.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT,
            0,
            "PaintedRuneMonolith must enable INSTANCE_FLAG_PER_SPLAT_MAT"
        );
        let mut saw_gold = false;
        let mut saw_rune = false;
        let mut saw_moss = false;
        for (s, &sid) in host
            .pool_splats_cpu
            .iter()
            .zip(host.pool.splat_instance_ids_cpu.iter())
        {
            if sid == inst_idx {
                let (_, _, _, slot) = unpack_kind_footprint_mat(s.cov1_kind[3]);
                if slot == 2 {
                    saw_gold = true;
                } else if slot == 3 {
                    saw_rune = true;
                } else if slot == 5 {
                    saw_moss = true;
                }
            }
        }
        assert!(saw_gold, "Expected Brushed Gold painted splats (slot 2)");
        assert!(saw_rune, "Expected Emissive Rune decal splats (slot 3)");
        assert!(saw_moss, "Expected Velvet Moss surface coat splats (slot 5)");

        // Verify actual GPU MaterialGpu properties at base + slot (guards against palette off-by-one!)
        let base_mat = inst.material_id() as usize;
        let gold_mat = host.pool.materials_cpu[base_mat + 2];
        let rune_mat = host.pool.materials_cpu[base_mat + 3];
        let moss_mat = host.pool.materials_cpu[base_mat + 5];
        assert!(
            gold_mat.pbr_params[0] > 0.9,
            "Slot 2 (Brushed Gold) metallic must be > 0.9, got {}",
            gold_mat.pbr_params[0]
        );
        let rune_emissive_peak = rune_mat.emissive_sss[0]
            .max(rune_mat.emissive_sss[1])
            .max(rune_mat.emissive_sss[2]);
        assert!(
            rune_emissive_peak > 2.0,
            "Slot 3 (Emissive Rune) emissive peak must be > 2.0, got {rune_emissive_peak}"
        );
        let moss_shading = (moss_mat.packed_ext[0] >> 24) & 0xF;
        assert_eq!(
            moss_shading, 3,
            "Slot 5 (Velvet Moss) shading_model must be 3 (TwoSidedFoliage)"
        );

        // Verify SpriteSwordInflated is hittable via raycast_edit_world!
        let sword_id = host
            .state
            .world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "SpriteSwordInflated")
            .expect("SpriteSwordInflated")
            .id;
        let hit = host.raycast_edit_world(Vec3::new(1.45, 0.72, 3.0), Vec3::NEG_Z, 10.0);
        assert!(hit.hit, "Raycast should hit SpriteSwordInflated");
        assert_eq!(hit.entity_id, Some(sword_id));
    }

    #[test]
    fn raycast_edit_world_excluding_and_entity_subtree_world_aabb() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            160,
            120,
            None,
        );

        let floor_id = host.state.world.spawn_blueprint(
            EntityBlueprint {
                name: "Floor".into(),
                transform: Transform {
                    pos: [0.0, -0.5, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [6.0, 0.5, 6.0],
                    },
                    ..Default::default()
                },
            ),
        );
        let rig_root = host.state.world.spawn_blueprint(EntityBlueprint {
            name: "CharacterRoot".into(),
            transform: Transform {
                pos: [0.0, 2.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let torso_id = host.state.world.spawn_blueprint(
            EntityBlueprint {
                name: "Torso".into(),
                parent: Some(rig_root),
                transform: Transform {
                    pos: [0.0, 0.5, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [0.5, 0.5, 0.5],
                    },
                    ..Default::default()
                },
            ),
        );
        let _hat_id = host.state.world.spawn_blueprint(
            EntityBlueprint {
                name: "Hat".into(),
                parent: Some(torso_id),
                transform: Transform {
                    pos: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.4 },
                    ..Default::default()
                },
            ),
        );
        host.state.world.rebuild_children_and_transforms();

        // Ray straight down without exclusion hits Hat/Torso above Y=2.0
        let hit_all = host.raycast_edit_world_excluding(Vec3::new(0.0, 6.0, 0.0), Vec3::NEG_Y, 20.0, None);
        assert!(hit_all.hit);
        assert_ne!(hit_all.entity_id, Some(floor_id));

        // Excluding CharacterRoot skips Torso AND nested Hat and hits Floor at Y=0.0
        let hit_floor = host.raycast_edit_world_excluding(
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::NEG_Y,
            20.0,
            Some(rig_root),
        );
        assert!(hit_floor.hit);
        assert_eq!(hit_floor.entity_id, Some(floor_id));
        assert!((hit_floor.position[1] - 0.0).abs() < 0.05);

        // Subtree AABB merges Torso [2.0..3.0] and Hat [3.1..3.9] in Edit world
        let (emin, emax) = host
            .entity_subtree_world_aabb(rig_root)
            .expect("rig subtree AABB");
        assert!((emin.y - 2.0).abs() < 0.15, "expected emin.y ~ 2.0, got {}", emin.y);
        assert!((emax.y - 3.9).abs() < 0.15, "expected emax.y ~ 3.9, got {}", emax.y);

        // Repeated query hits AssetServer cache (zero redundant CPU baking!)
        let bakes_before = host.state.assets.bake_count();
        let _ = host.entity_subtree_world_aabb(rig_root);
        assert_eq!(host.state.assets.bake_count(), bakes_before);

        // In Play mode, entity_subtree_world_aabb reflects play_world's live moved pose!
        let mut pw = host.state.world.clone_snapshot();
        pw.patch_entity(
            rig_root,
            engine_ecs::world::EntityPatch {
                transform: Some(Transform {
                    pos: [0.0, 7.0, 0.0],
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
        host.play_world = Some(pw);
        let (pmin, pmax) = host
            .entity_subtree_world_aabb(rig_root)
            .expect("play subtree AABB");
        assert!((pmin.y - 7.0).abs() < 0.15, "expected pmin.y ~ 7.0, got {}", pmin.y);
        assert!((pmax.y - 8.9).abs() < 0.15, "expected pmax.y ~ 8.9, got {}", pmax.y);
        host.play_world = None;
    }

    #[test]
    fn splat_paint_preview_commit_undo_redo_sdf_rebake_and_export_parity() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();
        // Spawn a clean standalone SDF sphere
        let receipt = host
            .execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint { name: "PaintSphere".to_string(),
transform: Transform {
                            pos: [0.0, 1.0, 0.0],
                            ..Default::default()
                        },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                            shape: SdfShape::Sphere { radius: 0.6 },
                            res_override: Some(0.10),
                            ..Default::default()
                        })).with_comp("material", &(PixelMaterialComp {
                            color: [100, 100, 120],
                            ..Default::default()
                        })),
                },
                None,
            )
            .unwrap();
        let sphere_id = receipt.affected_entity.unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        // 1. Live GPU dab preview must touch splats with ZERO AssetServer bake_count increase!
        let bakes_before_preview = host.state.assets.bake_count();
        let touched = host.preview_paint_dab_gpu(
            &gpu.device,
            &gpu.queue,
            sphere_id,
            &PaintDab {
                pos: [0.0, 0.0, 0.6],
                normal: [0.0, 0.0, 1.0],
                radius: 0.35,
            },
            &PaintStrokeStyle {
                color: [255, 210, 40],
                opacity: 1.0,
                material_slot: Some(1),
                ..Default::default()
            },
        );
        assert!(touched > 0, "Live GPU preview dab must touch front splats");
        assert_eq!(
            host.state.assets.bake_count(),
            bakes_before_preview,
            "Live preview dab must NOT trigger CPU SDF re-bake"
        );

        // 2. Commit via RPC engine.paint_stroke + engine.paint_decal
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.paint_stroke",
            serde_json::json!({
                "entity": sphere_id,
                "dabs": [{ "pos": [0.0, 0.0, 0.6], "normal": [0.0, 0.0, 1.0], "radius": 0.38 }],
                "style": {
                    "color": [255, 200, 30],
                    "opacity": 1.0,
                    "hardness": 0.85,
                    "blend": "replace",
                    "falloff": "hard",
                    "material_slot": 1,
                    "normal_cone_cos": 0.1
                }
            }),
        )
        .unwrap();
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.paint_decal",
            serde_json::json!({
                "entity": sphere_id,
                "origin": [0.0, 0.6, 0.0],
                "right": [1.0, 0.0, 0.0],
                "up": [0.0, 0.0, -1.0],
                "forward": [0.0, -1.0, 0.0],
                "half_extents": [0.35, 0.35, 0.35],
                "builtin_stamp": "star",
                "tint": [50, 240, 255],
                "material_slot": 2
            }),
        )
        .unwrap();

        let count_slot = |h: &EngineHost, slot_want: u16| -> usize {
            let ii = *h.entity_to_instance.get(&sphere_id).unwrap();
            h.pool_splats_cpu
                .iter()
                .zip(h.pool.splat_instance_ids_cpu.iter())
                .filter(|(s, sid)| **sid == ii && unpack_kind_footprint_mat(s.cov1_kind[3]).3 == slot_want)
                .count()
        };
        assert!(count_slot(&host, 1) > 0, "Committed gold stroke must exist");
        assert!(count_slot(&host, 2) > 0, "Committed star decal must exist");

        // 3. Changing SDF resolution preserves paint layer non-destructively!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::PatchEntity {
                id: sphere_id,
                patch: engine_ecs::world::EntityPatch::default().with_set("sdf", &(ProceduralSdfComp {
                        shape: SdfShape::Sphere { radius: 0.6 },
                        res_override: Some(0.08),
                        ..Default::default()
                    })),
            },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(
            count_slot(&host, 1) > 0 && count_slot(&host, 2) > 0,
            "Non-destructive paint must survive SDF resolution re-bake!"
        );

        // 4. Export painted entity to .spz preserves gold RGB!
        let dir = std::env::temp_dir().join("splax_phase2_paint_export");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let spz_path = dir.join("painted.spz");
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.asset_export",
            serde_json::json!({ "out": spz_path, "entity": sphere_id }),
        )
        .unwrap();
        let (reloaded, _) =
            engine_assets::loader::load_asset_from_path_with_options(&spz_path, &AssetImportOptions::default())
                .unwrap();
        let has_gold_rgb = reloaded.splats.iter().any(|s| {
            let (rgb, _) = unpack_rgb_ramp(s.cov0_color[3]);
            rgb[0] > 210 && rgb[1] > 160 && rgb[2] < 90
        });
        assert!(has_gold_rgb, "Exported .spz must preserve painted gold RGB");
        let _ = std::fs::remove_dir_all(&dir);

        // 5. Clear paint + Undo restores painted splats!
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.paint_clear",
            serde_json::json!({ "entity": sphere_id }),
        )
        .unwrap();
        assert_eq!(count_slot(&host, 1), 0, "paint_clear must remove painted slots");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(count_slot(&host, 1) > 0, "Undo after paint_clear must restore paint");
    }

    #[test]
    fn sprite_extrude_rpc_to_destructible_play_blast_and_stop_rollback() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();
        let spawned = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.sprite_extrude",
                serde_json::json!({
                    "name": "HeroShield",
                    "builtin_sprite": "shield",
                    "profile": { "Inflated": { "max_depth_layers": 5, "roundness": 0.9 } },
                    "pixel_size": 0.09,
                    "pos": [0.0, 0.8, 0.0]
                }),
            )
            .unwrap();
        let sid = EntityId(spawned["entity_id"].as_u64().expect("entity_id"));
        assert!(spawned["splat_count"].as_u64().unwrap() > 100);

        // Convert SpriteExtrudeComp -> DestructibleVoxelComp (and verify Undo/Redo!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::SpriteExtrudeToDestructible { entity: sid },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        {
            let e = host.state.world.hecs_entity(sid).unwrap();
            assert!(host.state.world.ecs.get::<&SpriteExtrudeComp>(e).is_err());
            assert!(host.state.world.ecs.get::<&DestructibleVoxelComp>(e).is_ok());
        }
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        {
            let e = host.state.world.hecs_entity(sid).unwrap();
            assert!(host.state.world.ecs.get::<&SpriteExtrudeComp>(e).is_ok());
        }
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Redo { steps: 1 },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let before_voxels = {
            let e = host.state.world.hecs_entity(sid).unwrap();
            host.state
                .world
                .ecs
                .get::<&DestructibleVoxelComp>(e)
                .unwrap()
                .inspect_snapshot()
                .current_solid_count
        };
        assert!(before_voxels > 50);

        // Play blast + Stop lossless rollback
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::DestructBlast {
                entity: Some(sid),
                world_center: [0.0, 0.8, 0.0],
                radius: 0.45,
                power: 5.0,
                edit_persistent: false,
            },
            None,
        )
        .unwrap();
        let after_blast = {
            let pw = host.active_world();
            let e = pw.hecs_entity(sid).unwrap();
            pw.ecs
                .get::<&DestructibleVoxelComp>(e)
                .unwrap()
                .inspect_snapshot()
                .current_solid_count
        };
        assert!(
            after_blast < before_voxels,
            "Blast must shatter extruded sprite voxels ({after_blast} < {before_voxels})"
        );

        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let restored = {
            let e = host.state.world.hecs_entity(sid).unwrap();
            host.state
                .world
                .ecs
                .get::<&DestructibleVoxelComp>(e)
                .unwrap()
                .inspect_snapshot()
                .current_solid_count
        };
        assert_eq!(restored, before_voxels, "Stop must restore sprite voxels 100%");
    }

    #[test]
    fn gate2_regressions_csg_paint_sync_mpm_voxel_paint_and_validation() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        host.install_test_samples();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::LoadPreset {
                name: "floating_island".to_string(),
            },
            None,
        )
        .unwrap();
        // floating_island has a CsgGroupComp (#1) with children!
        let csg_child_id = host
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| host.state.world.has_csg_group_parent(id))
            .expect("floating_island CSG child");
        let csg_parent_id = host.state.world.parent_of(csg_child_id).expect("CSG parent");

        // P1-1: Direct CommandBus SplatPaintStroke targeting CSG child redirects to parent CsgGroupComp
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::SplatPaintStroke {
                entity: csg_child_id,
                op: PaintOp::Stroke {
                    dabs: vec![PaintDab {
                        pos: [0.0, 0.5, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        radius: 1.5,
                    }],
                    style: PaintStrokeStyle {
                        color: [255, 210, 40],
                        opacity: 1.0,
                        material_slot: Some(2),
                        normal_cone_cos: -1.0,
                        ..Default::default()
                    },
                },
            },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        {
            let pe = host.state.world.hecs_entity(csg_parent_id).unwrap();
            assert!(
                host.state.world.ecs.get::<&SplatPaintLayerComp>(pe).is_ok(),
                "CommandBus paint on CSG child must redirect to parent CsgGroupComp"
            );
        }

        // P0-2: Moving an unrelated entity triggers sync_instances_fast; CSG child material must keep override_meta == 0!
        let child_mat_slot = *host.entity_to_material.get(&csg_child_id).expect("child mat slot");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: csg_parent_id,
                patch: engine_ecs::world::EntityPatch {
                    transform: Some(Transform {
                        pos: [0.25, 0.0, 0.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let child_mat = host.pool.materials_cpu[child_mat_slot as usize];
        assert_eq!(
            (child_mat.packed_ext[2] >> 16) & 1,
            0,
            "sync_instances_fast must NOT re-enable override_meta on painted CSG child!"
        );

        // P1-3: Validation rejects zero-axis ProjectionDecal, inverted SurfaceCoat, and NaN palette
        let bad_decal = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::SplatPaintStroke {
                entity: csg_parent_id,
                op: PaintOp::ProjectionDecal {
                    origin: [0.0; 3],
                    right: [0.0; 3],
                    up: [0.0, 1.0, 0.0],
                    forward: [0.0, 0.0, -1.0],
                    half_extents: [0.3; 3],
                    normal_fade_cos: 0.2,
                    source_uri: Some("   ".into()),
                    builtin_stamp: None,
                    tint: [255; 3],
                    opacity: 1.0,
                    blend: PaintBlendMode::Mix,
                    pixel_nearest: true,
                    ramp_id: None,
                    footprint: None,
                    material_slot: None,
                },
            },
            None,
        );
        assert!(bad_decal.is_err(), "Zero-axis / blank-URI decal must be rejected");

        let bad_coat = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::SplatPaintStroke {
                entity: csg_parent_id,
                op: PaintOp::SurfaceCoat {
                    axis: [0.0, 1.0, 0.0],
                    min_dot: 0.9,
                    max_dot: 0.2,
                    min_y: None,
                    max_y: None,
                    color: [255; 3],
                    opacity: 1.0,
                    noise_strength: 0.0,
                    seed: 1,
                    ramp_id: None,
                    footprint: None,
                    material_slot: None,
                },
            },
            None,
        );
        assert!(bad_coat.is_err(), "min_dot > max_dot SurfaceCoat must be rejected");

        let mut bad_preset = SplatPaintLayerComp::default().palette;
        bad_preset[0].metallic = f32::NAN;
        let bad_pal = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::SplatPaintSetPalette {
                entity: csg_parent_id,
                palette: bad_preset,
            },
            None,
        );
        assert!(bad_pal.is_err(), "NaN float in PaintMaterialPreset must be rejected");

        // P0-3: Painted DestructibleVoxelComp inside an MPM world retains painted slots!
        let mut paint_vox = SplatPaintLayerComp::default();
        paint_vox.push_op(PaintOp::Stroke {
            dabs: vec![PaintDab {
                pos: [0.0, 0.5, 0.0],
                normal: [0.0, 1.0, 0.0],
                radius: 2.0,
            }],
            style: PaintStrokeStyle {
                color: [60, 240, 255],
                opacity: 1.0,
                material_slot: Some(3),
                normal_cone_cos: -1.0,
                ..Default::default()
            },
        });
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::LoadPreset {
                name: "mpm_playground".to_string(),
            },
            None,
        )
        .unwrap();
        let vox_rec = host
            .execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint { name: "PaintedMpmCrate".to_string(),
..Default::default() }.with_comp("destructible_voxel", &(DestructibleVoxelComp::new(
                            engine_destruct::VoxelRecipe::CrateStack {
                                width: 4,
                                height: 4,
                                depth: 4,
                            },
                            0.2,
                        ))).with_comp("splat_paint_layer", &(paint_vox)),
                },
                None,
            )
            .unwrap();
        let vox_id = vox_rec.affected_entity.unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let vox_inst_idx = *host.entity_to_instance.get(&vox_id).expect("vox inst");
        let painted_vox_count = host
            .pool_splats_cpu
            .iter()
            .zip(host.pool.splat_instance_ids_cpu.iter())
            .filter(|(s, sid)| **sid == vox_inst_idx && unpack_kind_footprint_mat(s.cov1_kind[3]).3 == 3)
            .count();
        assert!(
            painted_vox_count > 0,
            "Painted DestructibleVoxelComp inside MPM world must retain painted slots!"
        );
    }

    #[test]
    fn phase1_engine_host_new_is_clean_without_samples() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        // Clean engine core: zero hardcoded showcase presets, zero hardcoded sample audio events/cue routes,
        // zero hardcoded demo Luau modules!
        assert!(
            host.audio.event_map.is_empty(),
            "Clean EngineHost::new must start with empty AudioEngine event_map"
        );
        assert!(
            host.project.manifest.audio.cue_routing.is_empty(),
            "Clean EngineHost::new must start with empty data-driven cue_routing"
        );
        assert!(
            host.project.manifest.scripts.cue_handlers.is_empty(),
            "Clean EngineHost::new must not hardcode cues/combat_cues"
        );
        // Without installing sample pack, LoadPreset must cleanly reject unknown preset names
        let preset_res = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "floating_island".into(),
            },
            None,
        );
        assert!(
            preset_res.is_err(),
            "LoadPreset without engine-samples must return Err"
        );
    }

    #[test]
    fn phase1_arrow_keys_move_kcc_via_input_action_map() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::EntityBlueprint;
        use engine_gameplay::CharacterControllerComp;
        use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
        use engine_splat::sdf::SdfShape;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );
        // Spawn a floor + KCC character in a completely clean host (zero engine-samples!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::SpawnEntity {
                blueprint: EntityBlueprint {
                    name: "Floor".into(),
                    transform: Transform {
                        pos: [0.0, -0.25, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Box {
                            half_extents: [8.0, 0.25, 8.0],
                        },
                        ..Default::default()
                    },
                )
                .with_comp("material", &PixelMaterialComp::default()),
            },
            None,
        )
        .unwrap();
        let rec = host
            .execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Cli,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "Hero".into(),
                        transform: Transform {
                            pos: [0.0, 0.9, 0.0],
                            ..Default::default()
                        },
                        ..Default::default()
                    }
                    .with_comp("character_controller", &CharacterControllerComp::default())
                    .with_comp(
                        "sdf",
                        &ProceduralSdfComp {
                            shape: SdfShape::Capsule {
                                radius: 0.3,
                                half_height: 0.5,
                            },
                            ..Default::default()
                        },
                    )
                    .with_comp("material", &PixelMaterialComp::default()),
                },
                None,
            )
            .unwrap();
        let hero_id = rec.affected_entity.unwrap();

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::SetSimControl {
                control: engine_command::command::SimControl::Play,
            },
            None,
        )
        .unwrap();
        // Hold "up" + "right" (matching winit Key::Named(ArrowUp/ArrowRight) lowercase key names!)
        host.input.press_key("up");
        host.input.press_key("right");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::StepSim {
                frames: 20,
                dt: Some(1.0 / 60.0),
            },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        host.input.release_key("up");
        host.input.release_key("right");

        let pw = host.play_world.as_ref().unwrap();
        let he = pw.hecs_entity(hero_id).unwrap();
        let pos = pw.ecs.get::<&Transform>(he).unwrap().pos;
        let horiz = (pos[0] * pos[0] + pos[2] * pos[2]).sqrt();
        assert!(
            horiz > 0.35,
            "Arrow keys ('up'/'right') must drive CharacterControllerComp via InputActionMap (pos={pos:?})"
        );
    }

    #[test]
    fn phase1_splaxpak_vfs_roundtrips_scene_doc_v1_and_luau_script() {
        use engine_vfs::{SplaxPakVfs, Vfs, pack_directory_to_splaxpak};

        let dir = std::env::temp_dir().join("splax_phase1_pak_test");
        let _ = std::fs::remove_dir_all(&dir);
        let src_dir = dir.join("proj");
        std::fs::create_dir_all(src_dir.join("scenes")).unwrap();
        std::fs::create_dir_all(src_dir.join("scripts")).unwrap();
        let pak_path = dir.join("game.splaxpak");

        let mut world = engine_ecs::world::GameWorld::default();
        world.spawn_blueprint(engine_ecs::world::EntityBlueprint {
            name: "PakBeacon".into(),
            ..Default::default()
        });
        let doc = engine_scene::scene_doc::SceneDoc::from_world(&world);
        doc.save_ron(&src_dir.join("scenes/main.ron")).unwrap();
        std::fs::write(
            src_dir.join("scripts/hello.luau"),
            "return { answer = 42 }",
        )
        .unwrap();
        pack_directory_to_splaxpak(&src_dir, &pak_path).unwrap();

        let pak = SplaxPakVfs::open(&pak_path, dir.join("saves")).unwrap();
        let loaded =
            engine_scene::scene_doc::SceneDoc::load_from_vfs(&pak, "res://scenes/main.ron")
                .expect("SceneDoc::load_from_vfs from SplaxPakVfs");
        assert_eq!(
            loaded.schema_version,
            engine_scene::scene_doc::SCENE_SCHEMA_VERSION
        );
        assert!(loaded.entities.iter().any(|e| e.name == "PakBeacon"));
        assert!(
            pak.read_res_string("res://scripts/hello.luau")
                .unwrap()
                .contains("42")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phase1_all_v1_ron_scenes_load_cleanly() {
        let scenes_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scenes");
        let mut checked = 0usize;
        if let Ok(rd) = std::fs::read_dir(&scenes_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("ron") {
                    let doc = engine_scene::scene_doc::SceneDoc::load_from_path(&p)
                        .unwrap_or_else(|e| panic!("RON scene {} failed: {e}", p.display()));
                    assert_eq!(
                        doc.schema_version,
                        engine_scene::scene_doc::SCENE_SCHEMA_VERSION
                    );
                    assert!(
                        !doc.entities.is_empty(),
                        "Scene {} must have entities",
                        p.display()
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 23, "Expected at least 23 canonical v1 RON scenes verified, got {checked}");
    }

    #[test]
    fn phase2_ui_overlay_renders_pixels_and_scene_transition_preserves_autoload() {
        use engine_ecs::components::{ScriptComp, Transform};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
        use engine_splat::sdf::SdfShape;
        use engine_ui::{UiAnchor, UiCanvasComp, UiNode};
        use engine_vfs::{ProjectContext, ProjectManifest};
        use std::collections::BTreeMap;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        engine_scene::plugins::ensure_builtin_components_registered();

        let tmp = std::env::temp_dir().join("splax_phase2_runtime_e2e");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("scenes")).unwrap();
        std::fs::create_dir_all(tmp.join("scripts/autoloads")).unwrap();
        std::fs::create_dir_all(tmp.join("scripts/behaviors")).unwrap();

        let mut manifest = ProjectManifest::default();
        manifest.name = "Phase2UiTest".into();
        manifest.startup_scene = "res://scenes/level1.ron".into();
        manifest.scripts.autoloads = vec!["autoloads/state_keeper".into()];
        manifest.save_ron(&tmp.join("splax.project.ron")).unwrap();

        std::fs::write(
            tmp.join("scripts/autoloads/state_keeper.luau"),
            r#"
            local M = {}
            function M.on_ready(ctx, self)
                ctx.game_state.coins = 42
                self.loaded_count = 0
            end
            function M.on_scene_loaded(ctx, self, uri)
                self.loaded_count = (self.loaded_count or 0) + 1
                ctx.ui.set_text("hud_title", "LVL2 COINS:" .. tostring(ctx.game_state.coins))
            end
            return M
            "#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("scripts/behaviors/level1_ctrl.luau"),
            r#"
            local M = {}
            function M.on_physics_tick(ctx, self, dt)
                if ctx.ui.was_clicked("next_btn") then
                    ctx.game_state.coins = (ctx.game_state.coins or 0) + 8
                    ctx.scene.load("res://scenes/level2.ron")
                end
            end
            return M
            "#,
        )
        .unwrap();

        let build_scene = |title: &str, color: [u8; 3], with_ctrl: bool| {
            let mut w = GameWorld::new(SceneMeta {
                name: title.into(),
                ..Default::default()
            });
            let hero = w.spawn_blueprint(
                EntityBlueprint {
                    name: "Beacon".into(),
                    transform: Transform {
                        pos: [0.0, 0.5, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Sphere { radius: 0.55 },
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color,
                        ..Default::default()
                    },
                ),
            );
            let mut canvas = UiCanvasComp::default();
            let mut panel = UiNode::panel("hud_box", UiAnchor::TopLeft, [8.0, 8.0], [220.0, 72.0]);
            panel.bg_color = [20, 28, 52, 240];
            panel.children.push(UiNode::label(
                "hud_title",
                title,
                UiAnchor::TopLeft,
                [8.0, 8.0],
            ));
            panel.children.push(UiNode::progress_bar(
                "hp_bar",
                UiAnchor::TopLeft,
                [8.0, 34.0],
                [180.0, 18.0],
                0.8,
                [48, 240, 110, 255],
            ));
            canvas.root.children.push(panel);
            canvas.root.children.push(UiNode::button(
                "next_btn",
                "NEXT",
                UiAnchor::BottomRight,
                [-12.0, -12.0],
                [84.0, 28.0],
            ));
            let mut tag = UiNode::world_anchor("beacon_tag", Some(hero.0), [0.0, 1.0, 0.0], [96.0, 22.0]);
            tag.text = "BEACON".into();
            canvas.root.children.push(tag);
            w.spawn_blueprint(
                EntityBlueprint {
                    name: "HudCanvas".into(),
                    ..Default::default()
                }
                .with_comp("ui_canvas", &canvas),
            );
            if with_ctrl {
                w.spawn_blueprint(
                    EntityBlueprint {
                        name: "Controller".into(),
                        ..Default::default()
                    }
                    .with_comp(
                        "script",
                        &ScriptComp {
                            script_path: "behaviors/level1_ctrl".into(),
                            enabled: true,
                            params: BTreeMap::new(),
                        },
                    ),
                );
            }
            SceneDoc::from_world(&w)
        };
        build_scene("LEVEL 1", [90, 180, 255], true)
            .save_ron(&tmp.join("scenes/level1.ron"))
            .unwrap();
        build_scene("LEVEL 2", [255, 160, 64], false)
            .save_ron(&tmp.join("scenes/level2.ron"))
            .unwrap();

        let project = ProjectContext::open_dir(&tmp).unwrap();
        let mut host = EngineHost::new_with_project(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            project,
            None,
        );
        host.enter_play();

        // Render Level 1 with UI overlay and confirm bright green progress bar pixels appear in top-left!
        let eff_cam = host.effective_camera();
        let eff_settings = host.effective_render_settings();
        host.sync_scene_lighting(&eff_settings);
        let (vw, vh) = host.renderer.virtual_size();
        let sc = eff_settings.pixel_scale.max(1);
        host.sync_ui_overlay_to_renderer(&eff_cam, vw * sc, vh * sc);
        let (out_w, out_h, pixels) = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            0.0,
            sc,
        );
        let mut green_bar_px = 0usize;
        for y in 36..68.min(out_h) {
            for x in 14..190.min(out_w) {
                let idx = ((y * out_w + x) * 4) as usize;
                let (r, g, b) = (pixels[idx], pixels[idx + 1], pixels[idx + 2]);
                if g > 180 && r < 110 && b < 160 {
                    green_bar_px += 1;
                }
            }
        }
        assert!(
            green_bar_px > 200,
            "UiOverlayRenderer must composite crisp green ProgressBar pixels into headless PNG (got {green_bar_px})"
        );

        // Simulate clicking `next_btn` -> Luau bumps coins 42+8=50 and calls `ctx.scene.load("res://scenes/level2.ron")`!
        host.pending_clicked_ui_nodes.push("next_btn".to_string());
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::StepSim {
                frames: 2,
                dt: Some(1.0 / 60.0),
            },
            None,
        )
        .unwrap();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(host.mode.is_playing(), "ctx.scene.load must stay in Play mode");
        assert_eq!(host.current_scene_uri, "res://scenes/level2.ron");
        let ui_json = crate::ui_bridge::inspect_world_ui(host.active_world(), None);
        let ui_str = ui_json.to_string();
        assert!(
            ui_str.contains("LVL2 COINS:50"),
            "Autoload on_scene_loaded must preserve game_state.coins=50 and update Level 2 HUD! ui={ui_str}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn play_material_override_preserves_runtime_debris_and_supports_explicit_flash() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut edit_world = GameWorld::new(engine_ecs::world::SceneMeta::default());
        let edit_id = edit_world.spawn_blueprint(
            EntityBlueprint {
                name: "Castle".into(),
                ..Default::default()
            }
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [188, 167, 140],
                    opacity: 1.0,
                    ..PixelMaterialComp::default()
                },
            ),
        );

        let mut play_world = edit_world.clone_snapshot();
        // Runtime-spawned DebrisIsland exists ONLY in play_world, NOT in edit_world!
        let debris_id = play_world.spawn_blueprint(
            EntityBlueprint {
                name: "Castle_Debris_1".into(),
                ..Default::default()
            }
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [220, 214, 204],
                    ramp_id: 2,
                    tint_override: false,
                    ..PixelMaterialComp::default()
                },
            ),
        );

        // 1. Even before baseline recording, runtime-spawned entity without tint_override must NOT override RGB.
        let empty_baked: HashMap<EntityId, PixelMaterialComp> = HashMap::new();
        assert!(
            play_material_override(&edit_world, &empty_baked, &play_world, debris_id).is_none(),
            "Runtime-spawned DebrisIsland absent from edit_world must never trigger flat tint override"
        );

        // 2. Once recorded in play_baked_materials, unchanged DebrisIsland returns None.
        let mut baked = HashMap::new();
        let mut inst_map = HashMap::new();
        inst_map.insert(edit_id, 0);
        inst_map.insert(debris_id, 1);
        sync_play_baked_materials_baseline_fields(&mut baked, &inst_map, &play_world, false);
        assert!(
            play_material_override(&edit_world, &baked, &play_world, debris_id).is_none(),
            "Unmodified runtime DebrisIsland must return None from play_material_override"
        );

        // 3. Explicit runtime hit-flash (mutating color on DebrisIsland) enables tint_override,
        //    and restoring its color clears the override cleanly.
        {
            let pe = play_world.hecs_entity(debris_id).unwrap();
            play_world
                .ecs
                .get::<&mut PixelMaterialComp>(pe)
                .unwrap()
                .color = [255, 255, 255];
        }
        let flash = play_material_override(&edit_world, &baked, &play_world, debris_id)
            .expect("Explicit hit-flash on runtime-spawned entity must produce PlayMaterialOverride");
        assert!(flash.tint_override);
        assert_eq!(flash.color, [255, 255, 255]);

        {
            let pe = play_world.hecs_entity(debris_id).unwrap();
            play_world
                .ecs
                .get::<&mut PixelMaterialComp>(pe)
                .unwrap()
                .color = [220, 214, 204];
        }
        assert!(
            play_material_override(&edit_world, &baked, &play_world, debris_id).is_none(),
            "Restoring hit-flash color on runtime entity must clear tint override"
        );

        // 4. Opacity-only runtime change on an Edit entity must preserve per-splat RGB (tint_override == false).
        {
            let pe = play_world.hecs_entity(edit_id).unwrap();
            play_world
                .ecs
                .get::<&mut PixelMaterialComp>(pe)
                .unwrap()
                .opacity = 0.5;
        }
        let fade = play_material_override(&edit_world, &baked, &play_world, edit_id)
            .expect("Opacity-only edit must produce PlayMaterialOverride");
        assert!(
            !fade.tint_override,
            "Opacity-only change must NOT enable INSTANCE_FLAG_TINT_OVERRIDE"
        );
        assert!((fade.opacity_mult - 0.5).abs() < 1e-4);
    }

    #[test]
    fn debris_island_preserves_voxel_palette_across_play_ecs_sync() {
        use engine_destruct::{
            AnchorPolicy, DestructibleVoxelComp, VoxelMaterialDef, VoxelMaterialKind,
            VoxelPalette, VoxelRecipe, VoxelVolume,
        };
        use engine_ecs::components::PointLightComp;
        use engine_gpu::splat_pool::INSTANCE_FLAG_TINT_OVERRIDE;
        use engine_splat::types::MAT_FLAG_TINT_OVERRIDE;

        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            320,
            None,
        );

        // Build a 5-slot custom VoxelPalette tower matching the reported sandstone/cyan-green/orange/brown/gray colors.
        let mut pal = VoxelPalette::default();
        pal.set(
            8,
            VoxelMaterialDef::from_rgb_and_kind("Sandstone", [188, 167, 140], VoxelMaterialKind::Stone),
        );
        pal.set(
            9,
            VoxelMaterialDef::from_rgb_and_kind("CyanDome", [158, 164, 110], VoxelMaterialKind::Stone),
        );
        pal.set(
            10,
            VoxelMaterialDef::from_rgb_and_kind("OrangeMechanism", [255, 148, 0], VoxelMaterialKind::Stone),
        );
        pal.set(
            11,
            VoxelMaterialDef::from_rgb_and_kind("DarkRelief", [118, 100, 86], VoxelMaterialKind::Stone),
        );
        pal.set(
            12,
            VoxelMaterialDef::from_rgb_and_kind("DarkGray", [75, 75, 75], VoxelMaterialKind::Stone),
        );

        // Lower anchored pillar (y=0..4) supporting a heavy 5-color upper crown (y=4..10) so blasting y=2 detaches a large DebrisIsland!
        let mut vol = VoxelVolume::new_empty([8, 10, 8], 0.25, AnchorPolicy::BottomLayer);
        vol.palette = pal.clone();
        for y in 0..4 {
            for z in 3..5 {
                for x in 3..5 {
                    vol.set_id(x, y, z, 8);
                }
            }
        }
        for y in 4..10 {
            for z in 1..7 {
                for x in 1..7 {
                    let slot = match (x + y) % 5 {
                        0 => 8,
                        1 => 9,
                        2 => 10,
                        3 => 11,
                        _ => 12,
                    };
                    vol.set_id(x, y, z, slot);
                }
            }
        }
        let dv = DestructibleVoxelComp::new(VoxelRecipe::from_volume_compressed(&vol), 0.25)
            .with_palette(pal);

        let mut world = GameWorld::new(engine_ecs::world::SceneMeta::default());
        let castle_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "MultiColorCastle".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [188, 167, 140],
                    roughness: 0.72,
                    ramp_id: 1,
                    tint_override: false,
                    ..PixelMaterialComp::default()
                },
            )
            .with_comp("destructible_voxel", &dv),
        );
        let light_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "PrePlacedBlastLight".into(),
                transform: Transform {
                    pos: [0.0, 3.0, 2.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "point_light",
                &PointLightComp {
                    enabled: true,
                    color: [1.0, 0.8, 0.5],
                    intensity: 4.0,
                    radius: 8.0,
                    ..Default::default()
                },
            ),
        );

        let tmp = std::env::temp_dir().join("splax_debris_palette_ecs_sync_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("scripts")).unwrap();
        let script_src = format!(
            r#"
local M = {{}}
local tick_n = 0
function M.on_physics_tick(ctx, self, dt)
    tick_n = tick_n + 1
    if tick_n == 1 then
        -- Blast ONLY the narrow base pillar (y=0.5, r=0.52) to cleanly detach the 216-voxel 5-color upper crown as a DebrisIsland
        ctx.destruct.blast({{0.0, 0.5, 0.0}}, 0.52, 24.0, {castle})
    elseif tick_n == 2 then
        -- Trigger all 3 reported Play-mode ECS sync paths while DebrisIsland is active:
        -- (1) ctx.world.spawn_entity with short TTL (structure_changed + later TTL despawn)
        ctx.world.spawn_entity({{
            name = "BlastFlash",
            active = true,
            transform = {{ pos = {{0.0, 1.5, 0.0}}, rot_deg = {{0, 0, 0}}, scale = {{1, 1, 1}} }},
            components = {{
                point_light = {{ enabled = true, color = {{1.0, 0.56, 0.18}}, intensity = 12.0, radius = 10.0 }},
            }},
        }}, 0.05)
        -- (2) ctx.volume.spawn_smoke (spawns temporary VolumeComp entity -> structure_changed)
        ctx.volume.spawn_smoke("BlastSmoke", {{0.0, 1.5, 0.0}}, {{2.0, 2.0, 2.0}}, 2.5, 0.06)
        -- (3) pre-placed PointLight set_transform + set_light (dirty_instances)
        ctx.world.set_transform({light}, {{ pos = {{0.5, 2.2, 1.0}} }})
        ctx.world.set_light({light}, 14.0, {{1.0, 0.6, 0.2}}, true)
    end
end
return M
"#,
            castle = castle_id.0,
            light = light_id.0
        );
        std::fs::write(tmp.join("scripts").join("blast_driver.luau"), script_src).unwrap();
        world.spawn_blueprint(
            EntityBlueprint {
                name: "BlastDriver".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &engine_ecs::components::ScriptComp {
                    script_path: "blast_driver".into(),
                    enabled: true,
                    ..Default::default()
                },
            ),
        );

        host.scripts = LuauRuntime::new(&tmp.join("scripts")).expect("LuauRuntime");
        host.state.world = world;
        host.state.world.rebuild_children_and_transforms();
        host.sync_world_to_gpu(&gpu.device, &gpu.queue);
        host.state.camera.target = Vec3::new(0.0, 1.4, 0.0);
        host.state.camera.distance = 6.0;
        host.state.camera.yaw = 0.6;
        host.state.camera.pitch = 0.25;

        host.enter_play();
        // Tick 1: blast spawns DebrisIsland; Tick 2: spawn_entity + spawn_smoke + set_transform/set_light;
        // Ticks 3..12: TTL despawns trigger additional structure_changed syncs!
        host.step_sim(12, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(
            !host
                .scripts
                .logs
                .iter()
                .any(|l| l.level == ScriptLogLevel::Error),
            "Zero Luau errors expected: {:?}",
            host.scripts.logs
        );

        // Also exercise full-world Sequencer O(1) instance sync path (`sync_play_world_instances_o1`).
        let pw_clone = host.play_world.as_ref().unwrap().clone_snapshot();
        host.sync_play_world_instances_o1(&gpu.queue, &pw_clone);

        let pw = host.play_world.as_ref().expect("active play_world");
        let debris_ids: Vec<EntityId> = pw
            .entity_ids()
            .iter()
            .copied()
            .filter(|&id| {
                pw.hecs_entity(id)
                    .and_then(|e| pw.ecs.get::<&Name>(e).ok().map(|n| n.0.contains("_Debris_")))
                    .unwrap_or(false)
            })
            .collect();
        assert!(
            !debris_ids.is_empty(),
            "Blast must detach at least one MultiColorCastle_Debris_* DebrisIsland"
        );

        for did in &debris_ids {
            let inst_idx = *host
                .entity_to_instance
                .get(did)
                .expect("DebrisIsland must have a GPU instance slot") as usize;
            let inst = host.pool.instances_cpu[inst_idx];
            assert_eq!(
                inst.entity_id_flags[2] & INSTANCE_FLAG_TINT_OVERRIDE,
                0,
                "DebrisIsland #{} must NOT have INSTANCE_FLAG_TINT_OVERRIDE set after Play ECS sync (flags={:#x}, tint={:?})",
                did.0,
                inst.entity_id_flags[2],
                inst.tint_material
            );
            let mat_slot = inst.material_id() as usize;
            let mat_gpu = host.pool.materials_cpu[mat_slot];
            let mat_flags = (mat_gpu.packed_ext[0] >> 30) & 0x3;
            assert_eq!(
                mat_flags & MAT_FLAG_TINT_OVERRIDE,
                0,
                "DebrisIsland #{} MaterialGpu must NOT set MAT_FLAG_TINT_OVERRIDE",
                did.0
            );
            assert!(
                (mat_gpu.pbr_params[1] - 0.72).abs() < 1e-3,
                "DebrisIsland #{} must inherit parent PixelMaterialComp.roughness (0.72), got {}",
                did.0,
                mat_gpu.pbr_params[1]
            );
            // Verify baked splats owned by this DebrisIsland still carry distinct VoxelPalette colors (e.g. orange [255,148,0]).
            let mut orange_splats = 0usize;
            let mut distinct_rgb = HashSet::new();
            for (s, &sid) in host
                .pool_splats_cpu
                .iter()
                .zip(host.pool.splat_instance_ids_cpu.iter())
            {
                if sid as usize == inst_idx {
                    let (rgb, _) = engine_splat::types::unpack_rgb_ramp(s.cov0_color[3]);
                    distinct_rgb.insert(rgb);
                    if rgb[0] > 210 && rgb[1] > 100 && rgb[1] < 190 && rgb[2] < 50 {
                        orange_splats += 1;
                    }
                }
            }
            assert!(
                distinct_rgb.len() >= 4 && orange_splats > 0,
                "DebrisIsland #{} must preserve multi-color VoxelPalette splats (distinct_rgb={}, orange_splats={})",
                did.0,
                distinct_rgb.len(),
                orange_splats
            );
        }

        // Verify actual GPU base-color G-Buffer render preserves orange VoxelPalette pixels on screen
        // (and does NOT collapse everything to flat gray-white RGB(220, 214, 204)).
        let base_color_png = tmp.join("debris_base_color.png");
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({
                "out": base_color_png,
                "pass": "base_color",
                "scale": 1
            }),
        )
        .expect("render base-color pass");
        let img = image::open(&base_color_png)
            .expect("open base-color png")
            .to_rgba8();
        let mut orange_px = 0usize;
        let mut gray_220_px = 0usize;
        for px in img.pixels() {
            let [r, g, b, _] = px.0;
            if r > 200 && g > 100 && g < 185 && b < 45 {
                orange_px += 1;
            }
            if r.abs_diff(220) <= 2 && g.abs_diff(214) <= 2 && b.abs_diff(204) <= 2 {
                gray_220_px += 1;
            }
        }
        assert!(
            orange_px > 20,
            "base-color G-Buffer must render vibrant orange VoxelPalette debris pixels (orange_px={orange_px}, gray_220_px={gray_220_px})"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_play_mpm_live_overlay_fields(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pw: &GameWorld,
    entity_to_instance: &HashMap<EntityId, u32>,
    assets: &mut AssetServer,
    bake_resolution: f32,
    pool: &mut GpuSplatPool,
    pool_splats_cpu: &mut Vec<SplatGpu>,
) {
    let res = bake_resolution.clamp(0.05, 0.35);
    let base_i = pool.base_instance_count;
    let mut overlay_splats: Vec<SplatGpu> = Vec::new();
    let mut overlay_inst_ids: Vec<u32> = Vec::new();
    let mut overlay_instances: Vec<GpuInstance> = Vec::new();
    let mut overlay_world_cpu: Vec<SplatGpu> = Vec::new();

    for &id in pw.entity_ids() {
        if entity_to_instance.contains_key(&id) || !pw.is_effective_active(id) {
            continue;
        }
        let Some((aid, model, ext_mat, is_external)) =
            resolve_entity_local_asset(pw, id, assets, res)
        else {
            continue;
        };
        let Some(asset) = assets.get(aid) else {
            continue;
        };
        if asset.splats.is_empty() {
            continue;
        }
        let inst_slot = base_i + overlay_instances.len() as u32;
        let mut inst = GpuInstance::from_transform(id.0, model, true);
        if is_external {
            if let Some(ref m) = ext_mat {
                inst = inst.with_tint_override(m.color, m.opacity, m.tint_override);
            }
        }
        overlay_instances.push(inst);
        let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
        for &ls in &asset.splats {
            overlay_splats.push(ls);
            overlay_inst_ids.push(inst_slot);
            overlay_world_cpu.push(if is_identity { ls } else { ls.transformed(model) });
        }
    }

    pool.update_live_overlay(
        device,
        queue,
        &overlay_splats,
        &overlay_inst_ids,
        &overlay_instances,
    );
    pool_splats_cpu.truncate(pool.base_splat_count as usize);
    pool_splats_cpu.extend_from_slice(&overlay_world_cpu);
}

fn find_terrain_at_world_xz(world: &GameWorld, world_x: f32, world_z: f32) -> Option<EntityId> {
    let mut best: Option<(EntityId, f32)> = None;
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(tc) = world.ecs.get::<&TerrainComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let sample = tc.sample_world(global, world_x, world_z);
        let horiz = (world_x - sample.pos[0]).hypot(world_z - sample.pos[2]);
        if horiz <= 1e-3 {
            return Some(id);
        }
        if best.map(|(_, d)| horiz < d).unwrap_or(true) {
            best = Some((id, horiz));
        }
    }
    best.map(|(id, _)| id)
}

fn sample_first_terrain_underwater(pw: &GameWorld, world_x: f32, world_z: f32) -> bool {
    let Some(id) = find_terrain_at_world_xz(pw, world_x, world_z) else {
        return false;
    };
    let Some(e) = pw.hecs_entity(id) else {
        return false;
    };
    let Ok(tc) = pw.ecs.get::<&TerrainComp>(e) else {
        return false;
    };
    let global = pw
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);
    tc.sample_world(global, world_x, world_z).is_underwater
}

fn inject_terrain_trail_into_world(
    pw: &mut GameWorld,
    world_x: f32,
    world_z: f32,
    channel: TrailChannel,
    radius: f32,
    strength: f32,
) -> bool {
    if !world_x.is_finite()
        || !world_z.is_finite()
        || !radius.is_finite()
        || radius <= 0.0
        || !strength.is_finite()
        || strength <= 0.0
    {
        return false;
    }
    let Some(id) = find_terrain_at_world_xz(pw, world_x, world_z) else {
        return false;
    };
    let Some(e) = pw.hecs_entity(id) else {
        return false;
    };
    let global = pw
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);
    let surface_y = pw
        .ecs
        .get::<&TerrainComp>(e)
        .map(|tc| tc.sample_world(global, world_x, world_z).pos[1])
        .unwrap_or(0.0);
    let inv = if global.is_finite() && global.determinant().abs() > 1e-8 {
        global.inverse()
    } else {
        Mat4::IDENTITY
    };
    let lp = inv.transform_point3(Vec3::new(world_x, surface_y, world_z));
    if let Ok(mut tc) = pw.ecs.get::<&mut TerrainComp>(e) {
        if !tc.trails_config.enabled {
            return false;
        }
        tc.add_trail_contact(TerrainTrailContact {
            pos_xz: [lp.x, lp.z],
            radius,
            strength,
            channel,
            age: 0.0,
            duration: 0.0,
        });
        return true;
    }
    false
}

/// Immutable per-instance GPU feature bits preserved when Play-mode instance sync rebuilds
/// a `GpuInstance` from transforms / active state (prevents wiping volumetric, shadow, crisp-normal,
/// oct12-normal, or PBR sideband flags on MPM & static entities).
/// Asset-baked per-instance GPU format bits (set at SPXG v2 / asset assembly time, not stored on
/// ECS transform/tag components) that must be preserved whenever `build_entity_gpu_instance_with_mat`
/// rebuilds an instance during Edit/Play sync.
const ASSET_PRESERVED_INSTANCE_FLAGS: u32 = engine_splat::types::INSTANCE_FLAG_OCT12_NORMALS
    | engine_splat::types::INSTANCE_FLAG_HAS_PBR_SIDEBAND
    | engine_splat::types::INSTANCE_FLAG_HAS_GSTEX;

const PLAY_SYNC_PRESERVED_INSTANCE_FLAGS: u32 = engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT
    | engine_splat::types::INSTANCE_FLAG_VOLUMETRIC_MEDIA
    | engine_splat::types::INSTANCE_FLAG_CRISP_NORMALS
    | engine_splat::types::INSTANCE_FLAG_NO_SHADOW
    | ASSET_PRESERVED_INSTANCE_FLAGS
    | engine_splat::types::INSTANCE_FLAG_NO_GI
    | engine_splat::types::INSTANCE_FLAG_DYNAMIC_SURFACE;

struct PendingDebrisIslandSpawn {
    parent_name: String,
    parent_global: Mat4,
    splat_scale: f32,
    outline_group: u16,
    parent_gen: u32,
    parent_material: Option<PixelMaterialComp>,
    island: engine_destruct::DebrisIsland,
}

/// Snapshot baseline `PixelMaterialComp` for Play-mode entities whose splats have been baked
/// into `GpuSplatPool`, preserving pre-existing baselines across incremental rebuilds (e.g. an
/// active hit-flash on an existing entity) while pruning despawned entities.
fn sync_play_baked_materials_baseline_fields(
    play_baked_materials: &mut HashMap<EntityId, PixelMaterialComp>,
    entity_to_instance: &HashMap<EntityId, u32>,
    pw: &GameWorld,
    reset: bool,
) {
    if reset {
        play_baked_materials.clear();
        for &eid in pw.entity_ids() {
            if let Some(e) = pw.hecs_entity(eid) {
                if let Ok(mat) = pw.ecs.get::<&PixelMaterialComp>(e) {
                    play_baked_materials.insert(eid, (*mat).clone());
                }
            }
        }
        return;
    }
    play_baked_materials.retain(|eid, _| entity_to_instance.contains_key(eid));
    for &eid in entity_to_instance.keys() {
        if play_baked_materials.contains_key(&eid) {
            continue;
        }
        if let Some(e) = pw.hecs_entity(eid) {
            if let Ok(mat) = pw.ecs.get::<&PixelMaterialComp>(e) {
                play_baked_materials.insert(eid, (*mat).clone());
            }
        }
    }
}

#[allow(dead_code)]
struct PlayMaterialOverride {
    color: [u8; 3],
    ramp_id: u8,
    footprint: engine_splat::types::FootprintShape,
    outline_group_id: u16,
    opacity_mult: f32,
    tint_override: bool,
}

/// Compare an entity's Play-mode `PixelMaterialComp` against its baked Play baseline (falling back
/// to Edit rest baseline for Edit-mode preview). Returns `Some(...)` only when runtime scripts/cues
/// altered its color/ramp/opacity/material so GPU instancing can apply a zero-rebake, zero-MPM-reset
/// `INSTANCE_FLAG_MAT_OVERRIDE` (and `INSTANCE_FLAG_TINT_OVERRIDE` strictly when color changed or
/// `tint_override` is explicitly enabled).
fn play_material_override(
    edit_world: &GameWorld,
    play_baked_materials: &HashMap<EntityId, PixelMaterialComp>,
    play_world: &GameWorld,
    id: EntityId,
) -> Option<PlayMaterialOverride> {
    let pe = play_world.hecs_entity(id)?;
    let pm = play_world.ecs.get::<&PixelMaterialComp>(pe).ok()?;
    let rest_mat = play_baked_materials.get(&id).cloned().or_else(|| {
        edit_world
            .hecs_entity(id)
            .and_then(|ee| edit_world.ecs.get::<&PixelMaterialComp>(ee).ok().map(|m| (*m).clone()))
    });
    if let Some(rm) = rest_mat {
        let color_changed = pm.color != rm.color;
        let opacity_changed = (pm.opacity - rm.opacity).abs() >= 1e-4;
        let meta_changed = pm.ramp_id != rm.ramp_id
            || pm.footprint != rm.footprint
            || pm.outline_group_id != rm.outline_group_id;
        if !color_changed && !opacity_changed && !meta_changed {
            return None;
        }
        let opacity_mult = if rm.opacity > 1e-4 {
            (pm.opacity / rm.opacity).clamp(0.0, 1.0)
        } else {
            1.0
        };
        Some(PlayMaterialOverride {
            color: pm.color,
            ramp_id: pm.ramp_id,
            footprint: pm.footprint,
            outline_group_id: pm.outline_group_id,
            opacity_mult,
            tint_override: color_changed || pm.tint_override,
        })
    } else if pm.tint_override {
        Some(PlayMaterialOverride {
            color: pm.color,
            ramp_id: pm.ramp_id,
            footprint: pm.footprint,
            outline_group_id: pm.outline_group_id,
            opacity_mult: 1.0,
            tint_override: true,
        })
    } else {
        // Runtime-spawned entities (e.g. DebrisIsland, spawn_entity, spawn_prefab) were baked
        // directly from their Play components and must never be flat-overridden with their
        // PixelMaterialComp.color unless explicitly tinted via set_color/flash_color/tint_override.
        None
    }
}

fn find_active_chemistry_entity(world: &GameWorld) -> Option<EntityId> {
    world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &EnvironmentFieldComp)>()
        .iter()
        .filter_map(|(_, (id, ea, _))| ea.0.then_some(*id))
        .min_by_key(|id| id.0)
}

fn seed_env_field_from_flammable_voxels(world: &GameWorld, ef: &mut EnvironmentFieldComp) {
    let grid = ef.ensure_grid();
    let cs = grid.cell_size();
    let gx = grid.grid_x();
    let gz = grid.grid_z();
    if cs <= 1e-4 || gx < 2 || gz < 2 {
        return;
    }
    let ox = grid.origin_x();
    let oz = grid.origin_z();

    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(dv) = world.ecs.get::<&DestructibleVoxelComp>(e) else {
            continue;
        };
        let vol = dv.volume_cow();
        let has_wood = vol.has_flammable();
        let has_explosive = vol.has_explosive();
        let has_metal = vol.has_conductive();
        if !has_wood && !has_explosive && !has_metal {
            continue;
        }
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let (lmin, lmax) = vol.local_bounds();
        let corners = [
            Vec3::new(lmin.x, lmin.y, lmin.z),
            Vec3::new(lmax.x, lmin.y, lmin.z),
            Vec3::new(lmin.x, lmax.y, lmin.z),
            Vec3::new(lmax.x, lmax.y, lmin.z),
            Vec3::new(lmin.x, lmin.y, lmax.z),
            Vec3::new(lmax.x, lmin.y, lmax.z),
            Vec3::new(lmin.x, lmax.y, lmax.z),
            Vec3::new(lmax.x, lmax.y, lmax.z),
        ];
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for c in corners {
            let wc = global.transform_point3(c);
            wmin = wmin.min(wc);
            wmax = wmax.max(wc);
        }
        let ix0 = (((wmin.x - ox) / cs).floor().max(0.0) as u32).min(gx - 1);
        let ix1 = (((wmax.x - ox) / cs).ceil().max(0.0) as u32).min(gx - 1);
        let iz0 = (((wmin.z - oz) / cs).floor().max(0.0) as u32).min(gz - 1);
        let iz1 = (((wmax.z - oz) / cs).ceil().max(0.0) as u32).min(gz - 1);
        for iz in iz0..=iz1 {
            for ix in ix0..=ix1 {
                if let Some(cell) = grid.cell_mut(ix, iz) {
                    if has_wood {
                        // Dry timber bridge decks & crates above terrain/water carry combustible wood fuel.
                        cell.fuel = cell.fuel.max(0.82);
                        cell.moisture = cell.moisture.min(0.10);
                    }
                    if has_explosive {
                        cell.oil = cell.oil.max(0.55);
                        cell.fuel = cell.fuel.max(0.65);
                        cell.moisture = cell.moisture.min(0.10);
                    }
                }
                if has_metal {
                    let idx = grid.idx(ix, iz);
                    if idx < grid.conductive_mask.len() {
                        grid.conductive_mask[idx] = 1;
                    }
                }
            }
        }
    }
}

pub fn seed_env_field_from_world_terrain(world: &GameWorld, ef: &mut EnvironmentFieldComp) {
    if !ef.seed_from_scene_terrain {
        ef.ensure_grid();
        return;
    }
    let first_terrain = world.entity_ids().iter().find_map(|&tid| {
        if !world.is_effective_active(tid) {
            return None;
        }
        let te = world.hecs_entity(tid)?;
        let tc = world.ecs.get::<&TerrainComp>(te).ok()?;
        let g = world
            .ecs
            .get::<&GlobalTransform>(te)
            .map(|gt| gt.0)
            .unwrap_or(Mat4::IDENTITY);
        Some(((*tc).clone(), g))
    });
    if let Some((tc, g)) = first_terrain {
        ef.seed_from_terrain_with_overrides(&tc, g);
    } else {
        ef.ensure_grid();
    }
    seed_env_field_from_flammable_voxels(world, ef);
}

/// Clone an Edit `GameWorld` into a Play snapshot with every `AbilitySystemComp`, `AnimPlayerComp`,
/// `TerrainComp`, `DestructibleVoxelComp`, and `EnvironmentFieldComp` runtime-initialized.
pub(crate) fn clone_play_world_initialized(world: &GameWorld) -> GameWorld {
    let pw = world.clone_snapshot();
    // Snapshot first active terrain (if any) before mutating EnvironmentFieldComp so Play chemistry
    // automatically inherits river moisture, shoreline dampness, and biome fuel/frost!
    let first_terrain: Option<(TerrainComp, Mat4)> = pw.entity_ids().iter().find_map(|&tid| {
        if !pw.is_effective_active(tid) {
            return None;
        }
        let te = pw.hecs_entity(tid)?;
        let tc = pw.ecs.get::<&TerrainComp>(te).ok()?;
        let g = pw
            .ecs
            .get::<&GlobalTransform>(te)
            .map(|gt| gt.0)
            .unwrap_or(Mat4::IDENTITY);
        Some(((*tc).clone(), g))
    });
    let mut chem_ids: Vec<EntityId> = Vec::new();
    for &id in pw.entity_ids() {
        if let Some(e) = pw.hecs_entity(id) {
            if let Ok(mut asc) = pw.ecs.get::<&mut AbilitySystemComp>(e) {
                asc.ensure_runtime_init();
            }
            if let Ok(mut ap) = pw.ecs.get::<&mut AnimPlayerComp>(e) {
                ap.ensure_runtime_init();
            }
            if let Ok(mut tc) = pw.ecs.get::<&mut TerrainComp>(e) {
                tc.ensure_grid();
            }
            if let Ok(mut dv) = pw.ecs.get::<&mut DestructibleVoxelComp>(e) {
                dv.ensure_volume();
            }
            if let Ok(mut ef) = pw.ecs.get::<&mut EnvironmentFieldComp>(e) {
                if ef.seed_from_scene_terrain {
                    if let Some((ref tc, g)) = first_terrain {
                        ef.seed_from_terrain_with_overrides(tc, g);
                    } else {
                        ef.ensure_grid();
                    }
                    chem_ids.push(id);
                } else {
                    ef.ensure_grid();
                }
            }
        }
    }
    for cid in chem_ids {
        if let Some(ce) = pw.hecs_entity(cid) {
            if let Ok(mut ef) = pw.ecs.get::<&mut EnvironmentFieldComp>(ce) {
                seed_env_field_from_flammable_voxels(&pw, &mut ef);
            }
        }
    }
    let mut pw = pw;
    bake_auto_nav_grids(&mut pw);
    pw
}

fn find_active_nav_grid_entity(world: &GameWorld) -> Option<EntityId> {
    world.entity_ids().iter().copied().find(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&NavGridComp>(e).is_ok())
                .unwrap_or(false)
    })
}
