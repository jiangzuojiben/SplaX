# SplaX Engine Architecture & Decoupling Guide

SplaX is organized as a strict **38-member Cargo workspace** enforcing acyclic layering, headless testability, and hard isolation between core engine systems, Luau scripting, Studio authoring tools, standalone Agent Harness (`splax-harness`), and shipping game players.

---

## 1. Layered Workspace Topology

| Layer | Crates | Hard Dependency Contract |
| :--- | :--- | :--- |
| **L0 — Math & Core Types** | `engine-core` | Pure Rust + `glam` / `bytemuck` / `serde` / `schemars`. Zero `wgpu`, `egui`, `mlua`, `ureq`. |
| **L1 — Headless Subsystems (18)** | `engine-ecs` (Fan-Out = 1: ONLY `engine-core`), `engine-vfs`, `engine-splat`, `engine-volume`, `engine-wind`, `engine-terrain`, `engine-pcg`, `engine-chemistry`, `engine-anim`, `engine-gas`, `engine-destruct`, `engine-gameplay`, `engine-audio`, `engine-ui`, `engine-input`, `engine-debug`, `engine-curve`, `engine-vfx`, `engine-cinematics` | Pure CPU data & simulation. Strictly **0 `wgpu`**, **0 `egui`**, **0 `mlua`**, **0 `engine-script`**, **0 `ureq`**. `engine-curve`, `engine-vfx`, `engine-cinematics`, `engine-debug`, and `engine-input` additionally maintain **0 `engine-ecs`** so they remain embeddable anywhere. |
| **L2 — Scene, Pipeline, Assets, Command & GPU (8)** | `engine-scene`, `engine-pipeline`, `engine-assets`, `engine-command`, `engine-samples`, `engine-gpu`, `engine-physics-mpm`, `engine-render` | Composes L1 components into Schema v1 `SceneDoc`, declarative spatial layout solving & deterministic verification (`engine-scene`), pure-Rust/WASM extensible Agent Harness (`HarnessSession`, `WorkflowDefinition`, `lighting_cinematic`, `MasterLightRigPreset`, `HarnessMonitor`, 3-tier memory in `engine-pipeline`), SSOT `ToolRegistry` (29 MCP tools) & atomic Undo/Redo `CommandBus` (`CapabilityScope::LightingAuthor` geometry guard in `engine-command`), asset codecs & custom normal-map projection (`engine-assets`), and WebGPU compute/render pipelines (`GpuSemanticMotion`, `GpuVfxSim`, MLS-MPM, 7-MRT 3DGS RenderGraph with `BuddyShadowAtlas`, `LightTextureArray`, `1024` Punctual + `128` LTC Area Lights). Strictly **0 `engine-script`**, **0 `mlua`**, **0 `egui`**. |
| **L2.5 — Optional Scripting & Authoring PTC Layer (1)** | `engine-script` | Sandboxed Luau VM (`mlua-native` C++20 vendored Luau OR `web-luau-sidecar` browser WASM bridge) plus L2.5 Sandboxed Luau Authoring PTC (`AuthoringPtcHost`, `StdLib::ALL_SAFE`, 16 MB RAM / 500k instructions / 500 spawn budgets). Depends ONLY on L0/L1 data crates; **0 `wgpu`**, **0 `egui`**, **0 `engine-gpu`**, **0 `engine-render`**, **0 `engine-runtime`**, **0 `engine-editor`**, **0 `engine-samples`**. |
| **L3 — Runtime Orchestration (1)** | `engine-runtime` | `EngineHost` (`Edit ↔ Play ↔ Pause ↔ Step ↔ Stop`), subsystem bridges (including `semantic_motion_bridge`, dual-track CPU/GPU `vfx_bridge`, streaming `ffmpeg` `video_bridge`, and `lighting_harness`), unified Harness interceptor, and optional `native-ipc` / `native-plugins` / `scripting` features. Zero `egui` deps. |
| **L4 — Editor, Harness, CLI & Players (8)** | `engine-editor`, `apps/studio` (`splax-studio`), `apps/harness` (`splax-harness` standalone Unreal-Canvas 2D Workflow & Live Monitor), `apps/cli` (`splax`), `tools/xtask`, `apps/player` (`splax-player`), `apps/player-web` (`splax-player-web`), `apps/player-mobile` (`splax-player-mobile`) | All 3 shipping players (`player`, `player-web`, `player-mobile`) have **0 `egui`**, **0 `engine-editor`**, **0 `engine-samples`**, and **0 `ureq`**. `splax-harness` stays decoupled from `splax-studio` and connects over localhost HTTP JSON-RPC 2.0 or offline `.splax/runs/`. |

---

## 2. Engine Layer vs. Script Logic Layer Decoupling

SplaX enforces **unidirectional, data-only decoupling** between core engine systems and user game logic:

1. **Zero Reverse Coupling**: None of the 28 engine crates beneath `engine-runtime` import `engine-script` or `mlua`.
2. **Optional Compile-Time Scripting (`feature = "scripting"`)**:
   - `crates/engine-runtime/Cargo.toml` declares `engine-script = { optional = true }` behind feature `scripting` (enabled by `default`, `mlua-native`, and `web-luau-sidecar`).
   - Compiling `cargo check -p engine-runtime --no-default-features` routes `crate::script_shim` to a zero-dependency null backend, proving **zero `engine-script` and zero `mlua`** anywhere in the pure-Rust engine dependency graph.
3. **Deferred Command & Snapshot Protocol**:
   - `EngineHost` pushes a read-only `ScriptRuntimeSnapshot` (input, camera, viewport, CVar/profiler stats, UI clicks) into `LuauRuntime` once per tick.
   - Luau scripts emit deferred data mutations (`ScriptStepOutput`: transforms, GAS effects, audio/VFX/wind/camera/sequence/scene actions) which `EngineHost` reconciles deterministically after VM execution with zero ECS borrow conflicts.
   - Core engine paths (`gameplay.rs` KCC landing contacts, `rpc.rs` / `input_panel.rs` input override persistence) call native `EngineHost` methods (`dispatch_contact_event`, `save_input_overrides`, `reset_input_overrides`) rather than constructing script-layer action enums.
4. **Automated Architectural Gate**:
   - `cargo test -p engine-runtime workspace_engine_script_boundary_and_stub_sync_gate` parses workspace `Cargo.toml` manifests on every test run to fail immediately if any red line is violated or if `scripts/types/splax.d.luau` drifts from `generate_luau_type_stubs()`.

---

## 3. Rendering Architecture (7-MRT RenderGraph)

- **Graph Compilation & Surgical Pass Culling** (`engine-render/src/graph/`):
  - Every frame registers pure-3DGS geometry (`GpuSemanticMotion` 16-slot micro-motion pre-pass & `GpuVfxSim` zero-copy GPU compute particle pre-pass writing directly into `live_splats_buf` and `motion_delta_buf` / `gbuf_velocity`), shadow (`Hard` / `Pcf4x` / `Pcss` contact-hardening blocker-search + rotated Poisson, decoupled directional CSM vs `2048×2048` dynamic `BuddyShadowAtlas` with `512/256/128` hysteresis + PointLight 6-face frustum culling + Perspective Sub-Texel `shadow_cluster_cull` LOD), directional & `SpotLightComp` Gobo/Cookie projections (modulating both surface `deferred_pbr` and volumetric `volfog_inject`), `16×9×24` workgroup-tiled Froxel clustering (`1024` punctual lights + `128` analytic LTC area lights `Rect`/`Disk`/`Tube` with Barn Doors, dual-track Atlas PCSS / Voxel Cone soft shadows, `512×512×16` 10-mip `LightTextureArray`, `area_light_vis_pass` visible emitters, and hoisted `SurfaceViewCache`) & global fog (`VolumetricFog.start_distance` + fade), Hi-Z, Surfel VCT, Hybrid AO, Deferred PBR, GI/SSR, Smolder/Vol3DGS volumetrics (including iridescent multi-band clouds), dual-track AA & upscaling (jitter-free native G-Buffer + depth/normal/albedo `bilateral_lighting_upsample.wgsl` for stylized modes, and dynamic Halton-cycle `UpscalerMode::{Taa, Fsr1Spatial, Fsr2Temporal}` with `gbuf_velocity` reconstruction, persistent accum/luma-lock, anti-overshoot Catmull-Rom, noise-attenuated RCAS & padded Hi-Z culling), `StylizationPipelineMode` (`StylizedHdrToPixel` Pixel Art LUT/Dither/Outlines, `None` raw HDR PBR pass-through, **Painterly 3.0** with separable ETF tensor blur, 3-layer 3D-anchored visible-surface stroke seeder + Early-Z silhouette overhang guard, `Oil`/`Impasto`/`Watercolor` media, ping-pong history + Mixbox + 4-zone brushes + 2D point relief light, and native 3DGS-First `GlyphAscii` cell/custom-atlas stylization), 3-pass Depth of Field (`PhysicalLens` & `TiltShift` runnable at `PreStylizeHdr` or `PostStylizeVirtual`), LUT/Exposure/Bloom, project-level `.rgraph.ron` `CustomRenderHook` passes (`naga`-verified for WebGPU Core), and Debug Resolve passes into `RenderGraphBuilder`.
  - Per-splat material palette, custom normal maps & SH1–3 (`engine-splat`, `engine-assets`, `engine-gpu`): `MaterialPaletteComp` resolves per-splat local `mat_slot` offsets and `SemanticMotionComp` encodes slots `0..=15` in `anim_mode` bytes `64..=79` while keeping `SplatGpu` strictly 64 bytes (`pack_kind_footprint_mat`); `CustomNormalMapComp` non-destructively projects `ObjectSpace`/`TangentSpace` normal maps onto entity splats with optional covariance alignment and crisp-normal bilateral bypass; `.spz`/`.ply` bidirectional quantized `u8` SH1–3 sideband buffers (`sh_coeffs_buf` + `sh_instance_meta_buf`) conditionally run `sh_eval_pass` when `sh_splat_count > 0 && sh_max_degree > 0 && sh_strength > 0`.
  - Dead-pass culling automatically eliminates unused branches per `DebugView` (e.g., all 12 G-Buffer/Material views cull all 5 lighting/AO/GI passes; Direct views cull Hi-Z/AO/GI/SSR; AO views cull Froxel/Direct/GI/SSR).
  - `TransientResourcePool` aliases non-overlapping transient GPU textures and reserves `ExternalTexture::Retained` physical IDs via `reserve_imported_texture()` so cross-frame extracted buffers (picking, retained debug sheets, history) never alias live render targets.
- **Splat-First Custom RenderGraph & Budget Contracts** (`engine-core/src/render_ext.rs`, `engine-render/src/{dynamic_textures,custom_graph}.rs`):
  - `CustomRenderHook` exposes 7 Splat-First hook stages (`PreSplatCompute`, `AfterGeometry`, `AfterLighting`, `AfterStylize`, `BeforeBloom`, `AfterBloom`, `AfterFinalComposite`); `ReplaceStylize` is removed so custom graphs augment rather than bypass the 3DGS/PBR/stylization pipeline.
  - Every non-`PreSplatCompute` `.rgraph.ron` graph must bind at least one upstream 3D engine texture (`scene_hdr`, `stylized_virtual`, `bloom_tex`, `output_view`, `gbuf_*` including `gbuf_velocity`), validated both at runtime (`CustomRenderGraphRuntime::register_graph`) and offline (`splax doctor --strict`).
  - `ParamBuf` warns above `4 KB` (`4,096 B`) and rejects above `16 KB` (`16,384 B`) so projects use `.spz`/`.splat` assets and `DynamicTexturePool` rather than packing raster tables into uniform buffers; `ctx.texture.upload_rgba8` warns above `256×256` and rejects above `512×512` pixels per frame.
  - `DynamicTexturePool` unifies script pixel/ASCII uploads, `UiCanvasComp` offscreen RTT, secondary `CameraComp` RTT slots, `VideoSourceComp` streaming `ffmpeg` / Web `<video>` frame decoding (`dyn://<slot>`, live-feeding `LightTextureArray` for textured/video LTC area lights and Spot Gobo cookies), and custom `GlyphAscii` atlases.
- **Prefab Expansion, Voxel Hydration & Asset Baking** (`engine-scene/src/scene_doc.rs`, `engine-destruct`, `engine-assets`, `apps/cli`):
  - `PrefabRefComp` expands recursively on scene load via `expand_prefab_refs_in_world` (depth limit 8, cycle guard, component override merging, `TRANSIENT_PREFAB_CHILD_TAG` stripped on `SceneDoc` save).
  - `DestructibleVoxelComp` supports 255-slot `VoxelPalette` definitions, compact **SPXV v1** LZ4+Base64 sparse `8×8×8` brick serialization (`VoxelRecipe::SparseCompressed`), and external `.vox` `VoxelRecipe::AssetRef` hydration (`hydrate_world_destructibles`) with `AssetServer` caching, live disk reload, and undoable inline baking.
  - `splax scene bake-splats` and `splax asset bake-script` convert procedural SDF/CSG/Luau scenes into persistent compressed `.spz`/`.splat`/`.ply` assets; offline CLI & MCP commands automatically walk upward to discover the project root and bind project VFS (`res://` resolution + deduplicated load-error tracking).
- **WebGPU Portability Constraints**:
  - `StyleUniform` is strictly 112 bytes; `PainterlyUniform` is strictly 336 bytes; `LightingUniform` is 16-byte aligned with `debug_flags` / `debug_params`.
  - Every WGSL shader (including Deferred PBR with GGX `64×64×2` LTC LUT + `512×512×16` `LightTextureArray`, Painterly 3.0 ETF tensor blur & 3-layer stroke seeder compute passes) stays strictly within WebGPU Core default `maxStorageBuffersPerShaderStage ≤ 8` (`7/8` in Deferred PBR) and `maxSampledTexturesPerShaderStage ≤ 16` (`13/16` in Deferred PBR), enabling identical execution on DX12, Vulkan, Metal, and Chrome/Edge WebGPU.

---

## 4. `Edit ↔ Play ↔ Stop` Zero-Copy Rollback

- **ECS Snapshot**: Entering Play clones `state.world` (`Edit`) into `play_world` (`Play`) in `O(N)`. `stop_play()` drops `play_world` and resets transient physics/VFX/audio/script state cleanly.
- **GPU Two-Tier Splat Pool (`engine-gpu/src/splat_pool.rs`)**:
  - `rest_splats_buf` holds immutable Edit-mode rest geometry; `live_splats_buf` receives dynamic MLS-MPM, cloth, skinning, and wind deformations.
  - `Stop` restores the visual world in `O(1)` by switching `pool.use_live = false` without re-baking SDFs or re-uploading static geometry.
- **Schema v1 `SceneDoc`**:
  - All 28 scenes under `scenes/` use canonical `schema_version: 1` `EntityBlueprint { components: BTreeMap<String, Value> }` (plus Ink Studio `SceneScript` `.ron`/`.json` interop). Legacy v0 flat-field RON deserializers have been removed for production cleanliness.
