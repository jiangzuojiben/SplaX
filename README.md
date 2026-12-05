# SplaX Engine

**SplaX** is a production-ready, agent-native **Pixel / HD-2D / Painterly Gaussian Splat** game engine written in **Rust + WebGPU (`wgpu 24`) + `hecs` ECS + Luau + `egui_dock`**, designed for desktop, WebGPU browsers, and mobile (Android / iOS) from a single layered 36-crate workspace.

> **Production Documentation Suite**
> - [Architecture & Decoupling Guide](docs/ARCHITECTURE.md) — 36-crate layered architecture, dependency red lines, optional scripting feature (`2B`), RenderGraph, and O(1) `Edit ↔ Play` rollback.
> - [Luau Scripting & SDK Guide](docs/SCRIPTING_GUIDE.md) — Entity/Autoload/Ability/Cue/Editor-Hook lifecycles, `ctx.*` SDK, Native `mlua` vs WebGPU WASM Sidecar, and `splax.d.luau` LSP workflow.
> - [Build, WebGPU & Packaging Guide](docs/BUILD_AND_PACKAGING.md) — Engine SDK distribution (`cargo xtask`), game project `.spak` packaging (`splax build`), WebGPU browser deployment, and Android/iOS templates.
> - [CLI & Render Debugging Guide](docs/CLI_AND_DEBUGGING.md) — Dual-mode `splax` CLI (offline GPU & live `--attach auto` JSON-RPC 2.0), 42 Render Debug Views, `Render Debugger`, and `--debug-sheet` contact sheets.
> - [24 Showcase & Lab Scenes Index](Contents/README.md) — Technical guides and regression gates for all 24 scenes under `scenes/`.

---

## Key Capabilities

- **Multi-Style 3DGS Deferred Rendering (`engine-render`, `engine-gpu`)**
  - **7-MRT RenderGraph Pipeline** with automatic dead-pass culling and transient texture/buffer aliasing: `StylizedHdrToPixel` (Pixel-GS), `Hd2dPbr` (HD-2D Smooth/Pixel hybrid), `TrueColorPbr`, and 4-pass **3DGS-Native Painterly Impasto** (`Oil`, `Thick Impasto`, `Watercolor`).
  - **UE-Inspired Lighting & GI**: Texel-snapped 2-cascade CSM shadows, Froxel clustered local lights (Point/Spot/Rect), Sky L2 SH + Split-Sum IBL, 3D Surfel Radiance Volume 5-cone VCT GI, Virtual Hi-Z SSGI & SSR, Hybrid AO + Bent Normals, 32³ dirty-cached AgX/ACES LUT, 64-bin Eye Adaptation, and UE5 FFT Convolution Bloom.
  - **Dual-Track Volumetrics**: Smolder Froxel Volumes + real-time 3D GPU fluid/smoke sim + 4-Moment MBOIT volumetric shadows + Track B Native Volumetric 3DGS (`Vol3DGS`).
  - **42 Categorized Render Debug Views**: UE5-style 6-category `View Mode ▾` menu (`Alt+1..6`), Unity/UE5 `Render Debugger` panel with 10 real-time Lighting Show Flags, Material Overrides, single-frame GPU **Split-Screen A/B** & **2×2 Quad Overview**, dynamic color-ramp legends, and `splax render debug-sheet` 3×3 labeled contact sheets.
- **Unified GPU Simulation & Living World**
  - **6-Material WGSL MLS-MPM (`engine-physics-mpm`)**: Elastic, Fluid, Sand, Snow, Dynamic/Kinematic Rigid Bodies, tearable 2-way coupled Cloth, ForceFields, and Coulomb SDF colliders writing zero-copy into `live_splats_buf`.
  - **Living World Stack**: Heightfield Terrain + real-time trails/craters (`engine-terrain`), Whittaker Biome PCG (`engine-pcg`), 5-element Chemistry Field (`engine-chemistry`), anchor-propagated Destructible Voxels (`engine-destruct`), and God-of-War-style 3D Eulerian Wind Field + foliage spring bending (`engine-wind`).
- **Gameplay, Scripting & Cinematics**
  - **Strict Engine / Script Decoupling (`engine-script`)**: Sandboxed Luau VM (`mlua-native` on Desktop/Mobile, official `luau_vm.wasm` sidecar on WebGPU, or completely omitted via `engine-runtime --no-default-features`).
  - **Gameplay Framework**: Gameplay Ability System (`engine-gas`), KCC + 2.5D NavGrid + TriggerVolumes (`engine-gameplay`), Skeletal Animation + IK (`engine-anim`), 3D Splines (`engine-curve`), Particle/Ribbon VFX & Material Contact Matrix (`engine-vfx`), Virtual Cameras + Level Sequencer (`engine-cinematics`), Headless Pixel UI (`engine-ui`), Enhanced Input + Gamepad/Touch + Replay (`engine-input`), and Native + Audiokinetic Wwise C-ABI Spatial Audio (`engine-audio`).
- **UE5 Dark Slate Studio IDE (`splax-studio`, `engine-editor`)**
  - 15 dockable panels + 6 Workspace Presets persisted in `.splax/studio_layout.ron`, zero-emoji vector icon library (`icons.rs`), `World Outliner`, `Place Actors` (32 templates), `Details` (50 component inspectors), UE5 dual-pane `Content Browser` + `Ctrl+Space` Drawer, **10-Type Asset Preview & `Asset Viewer`** (including CPU 3DGS turntable & live audio audition), `Ctrl+P` Command Palette, `Render Debugger`, and 1-click `Build & Export`.

---

## Architecture (36-Member Cargo Workspace)

```mermaid
flowchart TB
    L0["L0/L1 Pure Headless Core (Zero wgpu/egui/mlua/ureq)\nengine-core · engine-ecs · engine-vfs · engine-curve · engine-vfx\nengine-cinematics · engine-input · engine-debug · engine-ui\nengine-splat · engine-volume · engine-wind · engine-terrain\nengine-pcg · engine-chemistry · engine-anim · engine-gas\nengine-destruct · engine-gameplay · engine-audio"]
    L2["L2 Scene, Assets, Commands & GPU\nengine-scene · engine-assets · engine-command · engine-samples\nengine-gpu · engine-physics-mpm · engine-render"]
    SCR["L2.5 Optional Scripting Layer\nengine-script (mlua-native | web-luau-sidecar)"]
    L3["L3 Runtime Orchestration\nengine-runtime (EngineHost · IPC · Bridges)\n--no-default-features = 0 engine-script / 0 mlua"]
    L4["L4 Authoring & Distribution Apps\nsplax-studio (engine-editor) · splax (CLI) · xtask\nsplax-player · splax-player-web (WebGPU) · splax-player-mobile"]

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

# GPU compute, physics, render & full 24-scene runtime integration (single-threaded on Windows DXGI)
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
cargo build --release -p splax-studio -p splax-player -p splax -p xtask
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

# Package a game project into Windows single-EXE or WebGPU web bundle
.\target\release\splax.exe build --target windows-single
.\target\release\splax.exe build --target web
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
