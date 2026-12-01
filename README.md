# CodeClaw Engine

Agent-native **Pixel Gaussian Splat** game engine built in **Rust + WebGPU (`wgpu 24`) + `hecs` ECS + `egui_dock`**, featuring a unified **6-material WGSL MLS-MPM** GPU physics engine and dual-mode per-module CLI / localhost HTTP JSON-RPC 2.0 IPC.

Inspired by [`shapeshift-labs-ink-studio`](https://github.com/siliconjungle/shapeshift-labs-ink-studio) and PhysGaussian.

## Architecture (14-Member Cargo Workspace)

- **Headless Core & Data (Zero `wgpu` / `egui` deps)**
  - `crates/engine-core` — Camera (Perspective & Orthographic/Isometric), Endesga-32 / OKLab palettes & 4-step color ramps, `FixedTimestep`, `DirtyFlags`.
  - `crates/engine-splat` — 64-byte (`4 × vec4<f32>`) `SplatGpu` layout, analytic SDF/CSG primitives, SDF-to-Splat baker, 8×4 2D SDF Footprint Atlas.
  - `crates/engine-ecs` — `hecs`-backed `GameWorld`, cycle-safe `Parent`/`Children` hierarchy propagation, `O(N)` snapshot cloning, MPM/Cloth/ForceField components.
  - `crates/engine-scene` — `.ron`/`.json` `SceneDoc` (backward-compatible with Ink Studio `SceneScript`), analytic SDF raycast & AABB spatial queries, built-in presets (`floating_island`, `retro_monolith`, `footprint_showcase`, `mpm_playground`).
  - `crates/engine-assets` — `.splat`, binary `.ply`, raw 16-float `.bin`/`.ink` loaders & RON/JSON hot-reloader.
  - `crates/engine-command` — Unified `CommandBus` (Undo/Redo, slider coalescing, named Checkpoints/Rollback, atomic batches) & `schemars` JSON Schema introspection.
- **WebGPU Compute & Rendering**
  - `crates/engine-gpu` — `GpuContext` & two-tier `GpuSplatPool` (`rest_splats_buf` + `live_splats_buf` for O(1) Edit↔Play rollback).
  - `crates/engine-physics-mpm` — Pure core WGSL fixed-point atomic MLS-MPM solver (zero float-atomic extensions) writing zero-copy into `live_splats_buf`: **Elastic (Fixed Corotated)**, **Weakly-Compressible Fluid**, **Drucker-Prager Sand**, **Stomakhin Snow**, **Dynamic Rigid Bodies (Müller Shape Matching)**, **Kinematic Rigid Bodies**, and **Unified Cloth (MPM 2-way grid coupling + Jacobi-XPBD + tearing + 4-neighbor normal reconstruction)**, plus ForceFields & Coulomb SDF colliders.
  - `crates/engine-render` — 4-pass Pixel-GS pipeline (`project_splats` → 8-pass WGSL `radix_sort` → `splat_raster` 3-MRT → `pixel_resolve` with live sun, 1px outlines, dithering & color ramps), GPU pixel picking, 8-angle turnaround contact sheets, 4-pass diagnostic exports & PNG regression diff.
- **Runtime, Studio & Binaries**
  - `crates/engine-runtime` — `EngineHost` (`Edit ↔ Play ↔ Pause ↔ Step ↔ Stop`) + embedded `127.0.0.1:0` Bearer-token HTTP JSON-RPC 2.0 `IpcServer` (zero `egui` deps).
  - `crates/engine-editor` — `egui_dock` 5-pane IDE (`Viewport`, `Hierarchy`, `Inspector`, `Style & Palette`, `Console & History`) + Play-mode interactive tools (`Pick`, `Radial Blast`, `Throw Jelly`, `Throw Crate`).
  - `apps/studio` (`claw-studio`) — Full desktop visual editor.
  - `apps/player` (`claw-player`) — Standalone zero-editor game runtime (starts directly in Play mode).
  - `apps/cli` (`claw`) — Agent-native dual-mode CLI (`--json`, offline headless GPU & live `--attach auto`).

## Quick Start

```powershell
# Run full workspace test suite (CPU + headless GPU Radix Sort + 6-material MPM + IPC)
cargo test --workspace

# Build all 3 release binaries (claw-studio.exe, claw-player.exe, claw.exe)
cargo build --release --workspace

# 1. Launch multi-pane Studio IDE on the 6-material MPM playground
.\target\release\claw-studio.exe .\scenes\mpm_playground.ron

# 2. Launch standalone zero-editor Player runtime
.\target\release\claw-player.exe .\scenes\mpm_playground.ron

# 3. Offline Agent CLI: schema introspection, headless MPM stepping & heatmaps
.\target\release\claw.exe --json schema dump --target commands
.\target\release\claw.exe --json --scene .\scenes\mpm_playground.ron physics step --frames 35 --out-png mpm_t35.png
.\target\release\claw.exe --json --scene .\scenes\mpm_playground.ron physics step --frames 35 --pass mpm-vel --out-png mpm_vel.png

# 4. Live attach to a running Studio or Player instance via HTTP JSON-RPC 2.0
.\target\release\claw.exe --json instances list
.\target\release\claw.exe --json --attach auto physics step --frames 20 --impulse-y 6.0 --out-png live_blast.png
.\target\release\claw.exe --json --attach auto runtime stop
```

## Studio Controls

- **LMB Drag**: Orbit | **RMB / MMB Drag**: Pan | **Scroll**: Zoom | **LMB Click**: Pick Entity (Edit) / Active Play Tool (Play)
- **`Ctrl+Z` / `Ctrl+Shift+Z`**: Undo / Redo | **`R`**: Frame scene
- **Drag & Drop**: Drop `.ron`, `.json`, `.splat`, `.ply`, or `.bin` files directly onto the Studio window
