# Pixel-GS

Desktop **Pixel Gaussian Splat** renderer built with **Rust + WebGPU (`wgpu`) + `winit` + `egui`**, inspired by [`shapeshift-labs-ink-studio`](https://github.com/siliconjungle/shapeshift-labs-ink-studio).

## Features

- **Unified 64-Byte (`16 × f32`) Splat Buffer**: GPU-aligned layout packing 3D position, density, symmetric 3×3 covariance, sRGB color + Ink Studio color ramp ID, semantic `kind_id`, 2D SDF footprint ID + seed, surface normal, and GPU procedural animation parameters.
- **SDF-to-Splat Baker & RON/JSON Hot-Reload**: Sculpt scenes declaratively with SDF primitives, CSG operations, and particle emitters in `.ron` / `.json` files (`scenes/`), with live file watching and auto re-bake.
- **Full-GPU WebGPU Compute + Render Pipeline**:
  1. `shaders/project_splats.wgsl` — GPU animation, frustum culling, Perspective & Orthographic/Isometric 3D→2D covariance projection, pixel-grid snapping, indirect draw counting.
  2. `shaders/radix_sort.wgsl` — Pure-WGSL 2-pass 8-bit LSD GPU Radix Sort (plus toggleable CPU Counting Sort for comparison).
  3. `shaders/splat_raster.wgsl` — Low-res virtual canvas 3-MRT rasterization (Color/Alpha, Normal/KindID, Depth/RampID) with a procedural 8×4 **2D SDF Footprint Tile Atlas** and Bayer alpha-cutout dithering.
  4. `shaders/pixel_resolve.wgsl` — Live Sun relighting, 1px Depth/Normal/Kind outlines, Bayer 4×4 / 8×8 / Checker / Diagonal / Blue-Noise dithering, Ink Studio 4-step Color Ramps & OKLab nearest-palette resolve.
- **Asset Interop & Export**: Import `.ron`, `.json`, standard 3DGS `.splat` / binary `.ply`, and raw 16-float buffers (`.bin`/`.f32`/`.ink`); export 1:1 native virtual-resolution or upscaled PNG screenshots.

## Quick Start

```powershell
# Build & run tests (includes headless GPU Radix Sort & full-pipeline render tests)
cargo test
cargo build --release

# Launch interactive desktop studio
.\target\release\pixel-gs.exe

# Launch with live hot-reload on a RON or JSON scene script
.\target\release\pixel-gs.exe scenes\floating_island.ron
.\target\release\pixel-gs.exe scenes\retro_monolith.json

# Headless CLI PNG render
.\target\release\pixel-gs.exe --scene scenes\floating_island.ron --headless-render render.png --scale 3 --time 1.2
```

## Controls

- **LMB Drag**: Orbit | **RMB / MMB Drag**: Pan | **Scroll**: Zoom
- **`1` / `2`**: Isometric (Orthographic) / Perspective camera
- **`Space`**: Pause / Resume GPU animation | **`R`**: Frame scene | **`Tab`**: Toggle Inspector
- **Drag & Drop**: Drop `.ron`, `.json`, `.splat`, `.ply`, or `.bin` directly onto the window
