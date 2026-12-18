# SplaX Engine

**SplaX** is a production-ready, agent-native **Pixel / HD-2D / Painterly Gaussian Splat** game engine written in **Rust + WebGPU (`wgpu 24`) + `hecs` ECS + Luau + `egui_dock`**, designed for desktop, WebGPU browsers, and mobile (Android / iOS) from a single layered 41-member workspace.

> **Production Documentation Suite**
> - [Pull Request Checks & Codex Review](docs/PR_REVIEW.md) — Required CI, change-based test selection, draft handling, and manual review requests.
> - [API Reference (v0.7.5)](docs/API_REFERENCE.md) — Complete public interfaces across Luau SDK, RenderGraph, 62 ECS components, 105 OpenRPC methods, 56 CLI subcommands, 29 Stdio MCP tools (6 resources), and C-ABI extensions.
> - [Agentic 3D Modeling Skill & MCP Reference](docs/AGENT_MODELING_SKILL.md) — Extensible 2D Canvas Workflows (`modeling_strict` & `lighting_cinematic` in `splax-harness`), `LightingAuthor` geometry guard, Lookdev QC & Master Light Rigs, L2.5 Sandboxed Luau Authoring PTC (`splax_ptc_luau`), declarative layout solver, multi-level deterministic verifier, read-only multi-view/`#ID` observers, 3-tier memory, and `splax mcp serve`.
> - [Architecture & Decoupling Guide](docs/ARCHITECTURE.md) — 41-member layered workspace architecture, dependency red lines, optional scripting feature (`2B`), RenderGraph, and O(1) `Edit ↔ Play` rollback.
> - [Luau Scripting & SDK Guide](docs/SCRIPTING_GUIDE.md) — Entity/Autoload/Ability/Cue/Editor-Hook lifecycles, `ctx.*` SDK, Native `mlua` vs WebGPU WASM Sidecar, and `splax.d.luau` LSP workflow.
> - [Build, WebGPU & Packaging Guide](docs/BUILD_AND_PACKAGING.md) — Engine SDK distribution (`cargo xtask`), L1–L3 dependency-culling & multi-pak chunking (`splax pack analyze` / `splax build`), WebGPU & Xiaohongshu/Bilibili publishing, Android/iOS templates, and device-free multi-platform CI.
> - [CLI & Render Debugging Guide](docs/CLI_AND_DEBUGGING.md) — Dual-mode `splax` CLI (offline GPU & live `--attach auto` JSON-RPC 2.0), 42 Render Debug Views, `Render Debugger`, and `--debug-sheet` contact sheets.
> - [UI Internationalization & Locale Table Guide](docs/I18N_GUIDE.md) — Table-driven bilingual i18n (`zh_cn` default / `en_us` live switch), 5 modular JSON tables under `assets/i18n/`, semantic key naming, mandatory `/* English wording */` comments, glossary, and automated integrity gate.
> - [Multi-Domain Physics Engine & Elemental Coupling Guide](docs/PHYSICS_SYSTEM.md) — Havok-class pure-Rust 6-DOF RigidBody (`engine-physics`), OBB SAT + Island Sleeping + CCD, Joints, Verlet Silk Ribbons & Flexible Grass, Physical Embers/Particles, 2.5D Shallow-Water Flow, 3D Wind Field coupling, and Studio Physics Workbench.
> - [RunTime Window, Third-Person Camera & Fine Character Sculpting Guide](docs/THIRD_PERSON_RUNTIME_GUIDE.md) — Unity-style zero-black-frame `RunTime` game viewport, *A Short Hike* + Unity Cinemachine third-person camera rig & 3D/2D live debugging tools, 5 mm adaptive SDF/CSG organic sculpting, and the dual-stance `snow_stoat_painter` showcase.
> - [32 Showcase & Lab Scenes Index](Contents/README.md) — Technical guides and regression gates for all 32 scenes under `scenes/`.

---

## Key Capabilities

- **Multi-Style & Dynamic Relightable PBR 3DGS Deferred Rendering (`engine-render`, `engine-gpu`)**
  - **Unified 2DGS Visibility Buffer + GStex + 7-MRT RenderGraph Pipeline (v0.7.0–v0.7.5)** with automatic dead-pass culling and transient texture/buffer aliasing: unified 2DGS exact ray-tangent-plane intersection + elongated analytic cell coverage (4B/px `R32Uint` Visibility Buffer + zero-overdraw 7-MRT Resolve + O(W×H) 5×5 Screen Bilateral normal filter, legacy Early-Z & Object-EWA paths removed), **GStex** per-splat tangent-plane UV derivatives & mipmapped Albedo/Normal/ORM texture arrays (`--bake-gstex --oct12-normals`), per-splat 8-bit PBR sideband + 12+12-bit Octahedral normals + Toksvig LOD roughness inflation + split `GeometricNormal`/`ShadingNormal` + Kaplanyan Specular AA, `StochasticSplats` blue-noise OIT, optional 32B compact static splat projection (`SplatCompact32B`), and orthogonal styles (`None` Raw HDR PBR, `StylizedHdrToPixel` Pixel-GS, `Hd2dPbr`, `TrueColorPbr`, native `GlyphAscii`, and **Painterly 4.0** procedural `brush_atlas`/`paper_atlas` with 4 specialized WebGPU-Core pipelines `Oil` / `Impasto` / `Watercolor` / `AnimeCel`), plus dual-track jitter-stable TAA/FSR 2 and stylized joint-bilateral lighting upsampling.
  - **Splat-Native Large-Scale GI, Ray-Traced Glossy Reflections & Dynamic Lighting (v0.7.5 Option 2B)**: Longest-axis median **KD-Split Cluster-BVH** (`C2_KdSplit_256`, `~3×` lower leaf overlap, `1.7–1.9×` faster RT directional shadows) + pre-baked 8-byte **`BucketSurfel8B`** cards (`10.75 KB` WebGPU LDS, 2D dispatch) + **Incremental $O(D \log N)$ Dynamic TLAS Refit**, **3-Tier Splat-Native GI** (**Tier 0** deterministic 2DGS **SSILVB** contact AO/GI post-`deferred_pbr`, **Tier 1** 4-level camera-centered sparse rolling **Clipmap World RC** with Chebyshev depth moments & zero-`raw_splats` `BucketSurfel8B` probe raytracing, **Tier 2** `mac64` Far Field; legacy `25.71 MiB` `surfel_vol` retired, `gi_ssr_composite` down to `14/16` sampled textures), **Shared Cluster-BVH 1-spp GGX VNDF Glossy Ray-Gaussian Reflections** with `BucketSurfel8B` emissive/local-light hit shading + virtual-reflection-point temporal + 2-pass À-Trous denoising, **MegaLights ReSTIR DI** (Temporal `M ≤ 20` + 1-Pass Spatial Unbiased MIS) across **1024 Punctual Lights + 128 LTC Area Lights** (`Rect` with Barn Doors / `Disk` / `Tube`) in `16×9×24` Froxels, `512×512×16` mipmapped `LightTextureArray`, `area_light_vis_pass`, SpotLight Gobos, Sky L2 SH + HDRI PMREM IBL, 32³ AgX/ACES LUT, 64-bin Eye Adaptation, and UE5 FFT Convolution Bloom.
  - **Dual-Track Volumetrics**: Smolder Froxel Volumes + real-time 3D GPU fluid/smoke sim + 4-Moment MBOIT volumetric shadows + Track B Native Volumetric 3DGS (`Vol3DGS`).
  - **42 Categorized Render Debug Views**: UE5-style 6-category `View Mode ▾` menu (`Alt+1..6`), Unity/UE5 `Render Debugger` panel with 10 real-time Lighting Show Flags, Material Overrides, single-frame GPU **Split-Screen A/B** & **2×2 Quad Overview**, dynamic color-ramp legends, and `splax render debug-sheet` 3×3 labeled contact sheets.
- **Unified Multi-Domain CPU & GPU Simulation & Living World**
  - **Havok-Class Pure-Rust Multi-Domain Physics (`engine-physics`)**: 3D Spatial Hash Broadphase, 15-axis OBB SAT + 4-pt manifold clipping, Warm-Started PGS/XPBD 6-DOF RigidBody solver with full 3×3 world inertia tensors, Union-Find Island Sleeping, Swept CCD, mechanical joints (`Fixed` / `BallSocket` / `Hinge` / `SpringDamper` / `Distance`), Verlet soft strands (wind-blown silk ribbons & flexible grass), SOA physical particle pool (bouncing thermal embers & splashes), and 2.5D Pipe-Model shallow-water flow solver — Desktop & WebGPU WASM compatible.
  - **6-Material WGSL MLS-MPM (`engine-physics-mpm`)**: Elastic, Fluid, Sand, Snow, Dynamic/Kinematic Rigid Bodies, tearable 2-way coupled Cloth, ForceFields, and Coulomb SDF colliders writing zero-copy into `live_splats_buf`.
  - **Living World & Elemental Systems**: 8×8 Elemental Reaction & Brush Engine (`engine-element`, with LOS-occluded fire spread, physical embers & Wind-Carrier dipping), Heightfield Terrain + real-time trails/craters (`engine-terrain`), Ocean FFT & Buoyancy (`engine-water`), Whittaker Biome PCG (`engine-pcg`), 5-element Chemistry Field (`engine-chemistry`), anchor-propagated **Destructible Voxels 2.0** (`engine-destruct` with 255-slot `VoxelPalette`, SPXV LZ4 sparse `8³` bricks & external `.vox` `AssetRef` hot-reload), God-of-War-style 3D Eulerian Wind Field (`engine-wind`), **GPU Semantic Multi-Mode Micro-Motion** (`SemanticMotionComp` with 16 slots / 7 motion primitives writing exact per-splat `gbuf_velocity` deltas), non-destructive per-object **`CustomNormalMapComp`**, and **Niagara-Inspired Dual-Track CPU / Zero-Copy GPU Compute VFX (`VfxSystemAsset` + `GpuVfxSim`)**.
- **Gameplay, Scripting & Cinematics**
  - **Strict Engine / Script Decoupling (`engine-script`)**: Sandboxed Luau VM (`mlua-native` on Desktop/Mobile, official `luau_vm.wasm` sidecar on WebGPU, or completely omitted via `engine-runtime --no-default-features`), plus L2.5 Sandboxed Luau Authoring PTC (`splax ptc run` / `splax_ptc_luau`).
  - **Gameplay Framework**: Gameplay Ability System (`engine-gas`), KCC + 2.5D NavGrid + TriggerVolumes (`engine-gameplay`), Skeletal Animation + IK (`engine-anim`), 3D Splines (`engine-curve`), Modular CPU/GPU Particle & 3D Ribbon Trail VFX + Material Contact Matrix (`engine-vfx`), Virtual Cameras + Level Sequencer (`engine-cinematics`), Headless Pixel UI (`engine-ui`), Enhanced Input + Gamepad/Touch + Replay (`engine-input`), and Native + Audiokinetic Wwise C-ABI Spatial Audio (`engine-audio`).
- **UE5 Dark Slate Studio IDE (`splax-studio`, `engine-editor`) & Standalone Agent Harness (`splax-harness`)**
  - Dockable panels (including **`Physics Workbench`**, **`Character 3C Tuner`**, **`Element & GAS Reaction/FX Workbench`** with dedicated 3D preview window, Runtime **`GM Console (~)`** with autocomplete & gizmo toggles, **`Graphics Settings`** with Desktop Realistic / Stylized / WebGPU-Mobile presets & RT Glossy / ReSTIR DI / 2DGS VisBuffer switches, mode-gated `Style`, `Environment`, `Post-Process` & `World Settings`, viewport `Cam ▾` menu & `Render Debugger`) + 6 Workspace Presets & named layouts persisted in `.splax/layouts/`, zero-emoji vector icon library (`icons.rs`), `World Outliner`, collapsible `Place Actors` (incl. Disk/Tube LTC Area Light & elemental/physics templates + 3D wireframe gizmos), `Details` (67+ component inspectors), UE5 dual-pane `Content Browser` + `Ctrl+Space` Drawer, **10-Type Asset Preview & `Asset Viewer`** (including CPU 3DGS turntable & live audio audition), `Ctrl+P` Command Palette, `LightingAuthor` scope badge, 1-click `Build & Export`, and 1-click launch of the decoupled **`splax-harness`** Unreal-Canvas 2D Workflow & Live Monitor desktop window (with Dailies Lighting QC & Master Light Rigs UI).
- **Unified Agent-Native Harness, Extensible Workflows & Stdio MCP (`engine-pipeline`, `splax-harness`, `splax mcp serve`)**
  - Model-agnostic JSON-RPC 2.0 Stdio MCP server (29 SSOT `ToolRegistry` tools + 6 resources incl. `splax://skill/lighting`) synced live with Studio via `--attach auto` or offline headless mode, Sandboxed Luau Authoring PTC (`splax_ptc_luau`), strict `AgentDiagnostic` self-healing & RFC-7396 merge patching, extensible 2D Canvas Workflows (`modeling_strict` Design → Reference → Modeling → Verify/Rework → Finalize, **`lighting_cinematic` 6-stage Film+Game Lighting Workflow** with `CapabilityScope::LightingAuthor` geometry lock, 18% Matte Grey/Chrome Lookdev probes, style-agnostic Lighting QC, 3×3 AOV Dailies & `.splax/memory/light_rigs/*.lightrig.json` Master Light Rigs, and custom `.splax/workflows/*.workflow.json`), declarative spatial layout solver, multi-level deterministic verifier, read-only 4-view hero sheets & shaded `#ID` grounding maps, MUSE human entity locks, emergency `ReadOnly` Freeze, and 3-tier procedural/diagnostic memory.

---

## Architecture (41-Member Cargo Workspace)

```mermaid
flowchart TB
    L0["L0/L1 Pure Headless Core (Zero wgpu/egui/mlua/ureq)\nengine-core · engine-ecs · engine-vfs · engine-curve · engine-vfx\nengine-cinematics · engine-input · engine-debug · engine-ui\nengine-splat · engine-volume · engine-wind · engine-terrain · engine-water\nengine-pcg · engine-chemistry · engine-element · engine-physics\nengine-anim · engine-gas · engine-destruct · engine-gameplay · engine-audio"]
    L2["L2 Scene, Pipeline, Assets, Commands & GPU\nengine-scene · engine-pipeline · engine-assets · engine-command · engine-samples\nengine-gpu · engine-physics-mpm · engine-render"]
    SCR["L2.5 Optional Scripting & Authoring PTC Layer\nengine-script (mlua-native | web-luau-sidecar)"]
    L3["L3 Runtime Orchestration\nengine-runtime (EngineHost · IPC · Bridges)\n--no-default-features = 0 engine-script / 0 mlua"]
    L4["L4 Authoring, Harness & Distribution Apps\nsplax-studio (engine-editor) · splax-harness · splax (CLI) · xtask\nsplax-player · splax-player-web (WebGPU) · splax-player-mobile"]

    L2 --> L0
    SCR --> L0
    L3 --> L2
    L3 -. "optional feature = scripting" .-> SCR
    L4 --> L3
```

---

## Quick Start

### 1. Run Verification Suite
```powershell
# Headless crates + Editor + CLI
cargo test -p engine-core -p engine-ecs -p engine-scene -p engine-command -p engine-script -p engine-editor -p splax

# GPU compute, physics, render & full 28-scene runtime integration (single-threaded on Windows DXGI)
cargo test -p engine-gpu -- --test-threads=1
cargo test -p engine-physics-mpm -- --test-threads=1
cargo test -p engine-render -- --test-threads=1
cargo test -p engine-runtime -- --test-threads=1

# Cross-platform & zero-scripting verification
cargo check -p engine-runtime --no-default-features
cargo check -p splax-player-web --target wasm32-unknown-unknown
cargo check -p splax-player-mobile
```

### 2. Build Release Binaries
```powershell
cargo build --release -p splax-studio -p splax-harness -p splax-player -p splax -p xtask
```

### 3. Launch Studio, Standalone Player, or Agent CLI
```powershell
# Launch UE5-style Studio IDE on any v1 scene
.\target\release\splax-studio.exe .\scenes\pbr_lighting_showcase.ron

# Launch zero-editor standalone Player directly in Play mode
.\target\release\splax-player.exe .\scenes\living_world.ron

# Offline Agent CLI: render a 3x3 labeled Render Debug contact sheet
.\target\release\splax.exe --preset floating_island render debug-sheet --sheet-preset lighting --out lighting_sheet.png

# Live attach to a running Studio or Player instance via HTTP JSON-RPC 2.0
.\target\release\splax.exe --json instances list
.\target\release\splax.exe --json --attach auto render stats
```

### 4. Package Engine SDK & Export Game Builds
```powershell
# Assemble redistributable Engine SDK (bin/, sdk/, templates/ + SHA-256 manifests)
cargo run --release -p xtask -- dist-engine --out dist/engine
cargo run --release -p xtask -- verify-templates --dir dist/engine/templates

# Analyze bundle dependency graph & package game builds (Desktop, WebGPU, Xiaohongshu/Bilibili, Mobile)
.\target\release\splax.exe --json pack analyze --target web --chunk-by-scene
.\target\release\splax.exe build --target windows-single
.\target\release\splax.exe build --target web --chunk-by-scene --auto-bake-splats
.\target\release\splax.exe build --target xhs-minitool
.\target\release\splax.exe build --target bilibili-minigame
```

---

## Studio Shortcuts

| Shortcut | Action |
| :--- | :--- |
| **LMB / RMB / Scroll** | Orbit / Pan / Zoom Viewport |
| **`Alt+1` .. `Alt+6`** | Quick View Mode (`Final` / `BaseColor` / `Direct` / `Indirect` / `LightingOnly` / `Normals`) |
| **`Ctrl+Space`** | Toggle Content Drawer |
| **`Ctrl+P`** | Open Command Palette |
| **`Ctrl+S` / `Ctrl+Z` / `Ctrl+Y`** | Save Scene / Undo / Redo |
| **`F` / `G` / `F2` / `Del`** | Frame Selection / Game View (hide gizmos) / Rename / Delete |
