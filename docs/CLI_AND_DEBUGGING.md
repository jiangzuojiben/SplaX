# SplaX Agent CLI & Render Debugging Guide

SplaX is built from the ground up as an **Agent-Native Engine**: every Studio inspection, scene mutation, physics step, render diagnostic, and profiling query works identically via the `splax` CLI in both **Offline Headless GPU** mode and **Live Attach (`--attach auto`)** mode over localhost HTTP JSON-RPC 2.0.

---

## 1. Dual-Mode `splax` CLI Quick Reference

```powershell
# Schema Introspection (for AI agents & automation tooling)
splax --json schema dump --target commands

# Discover running Studio / Player instances (127.0.0.1 ephemeral port + Bearer token)
splax --json instances list

# Offline Headless GPU Rendering
splax --preset pbr_lighting_showcase render shot --pass final --out shot.png
splax --preset pbr_lighting_showcase render shot --pass direct-lighting --out direct.png
splax --preset pbr_lighting_showcase render turn --angles 8 --cols 4 --out turnaround.png
splax --preset pbr_lighting_showcase render passes --out-dir passes_out

# 3x3 Labeled Render Debug Contact Sheets (lighting | material | gi)
splax --preset floating_island render debug-sheet --sheet-preset lighting --out sheet_lighting.png
splax --preset floating_island render debug-sheet --sheet-preset material --out sheet_material.png
splax --preset floating_island render debug-sheet --sheet-preset gi --out sheet_gi.png

# Film + Game Cinematic Lighting & DI Color Grading Tools
splax --attach auto lighting lookdev-rig spawn
splax --attach auto lighting audit --hero HeroStoneArch
splax --attach auto lighting rig save --id courtyard_dusk --name "Courtyard Dusk Master"
splax --attach auto lighting rig list
splax --attach auto color scopes --out scopes.png
splax --attach auto color audit
splax --attach auto color lut export --path show_grade_33.cube --title "ShowMasterGrade"

# Scene HLOD Baking (incremental content-hashed proxy generation)
splax scene build-hlod --scene scenes/bistro_showcase.ron --out-dir assets/hlod/bistro --cell-size 64 --switch-distance 120 --layers 2 --out-scene scenes/bistro_showcase.ron

# Quantitative PNG Regression Diff (RMSE, PSNR, changed pixel %, bounding box)
splax --json render diff baseline.png candidate.png --out-diff diff.png --max-rmse 0.01

# Asset Conversion, PBR/GStex Baking, Dirty-Mesh Repair, .skp Whitebox, RGB-D & MagicaVoxel Import
splax asset convert scene.gltf --out scene_gstex.spxg2 --oct12-normals --bake-gstex --gstex-dim 512 --material-weight 0=2.0 --coverage-floor 0.25 --blend-cutoff 0.5
splax asset convert blockout.skp --out blockout.spz
splax asset convert dirty_mesh.glb --out clean.spxg2 --fix-winding --recompute-normals
splax asset depth-to-splat --rgb photo.png --depth depth.png --normal-map normals.png --semantic-mask mask.png --out diorama.spz
splax --scene my_scene.ron --in-place asset import castle.vox --as-destructible --link-vox

# Offline Deterministic Clip + Synchronized 48 kHz WAV Capture (v0.6.4)
splax --scene my_scene.ron render record clip --play --fps 24 --frames 72 --audio-wav clip.wav --out clip.mp4

# Asset Packaging Analysis, Tree-Shaking, Multi-Pak Chunking & Social Publishing (v0.7.4)
splax --json pack analyze --target web --chunk-by-scene
splax build --target web --dry-run --report dist/pack_report.json
splax build --target web --chunk-by-scene --auto-bake-splats
splax build --target xhs-minitool
splax build --target bilibili-minigame
splax build --target bilibili-h5

# Live Attach Commands (Studio / Player)
splax --json --attach auto render stats
splax --json --attach auto debug cvar set r.debug_view indirect_lighting
splax --json --attach auto log summary --top-k 10
splax --json --attach auto render record start --out clip.gif --fps 20 --max-duration 3.0
splax --json --attach auto render record clip --play --fps 24 --frames 72 --audio-wav clip.wav --out clip.mp4
```

---

## 2. 49 Categorized Render Debug Views

All 49 `DebugView` modes are accessible via:
- **Studio Viewport**: UE5-style 6-category **`View Mode ▾`** menu + hotkeys (`Alt+1` Final, `Alt+2` BaseColor, `Alt+3` DirectLighting, `Alt+4` IndirectLighting, `Alt+5` LightingOnly, `Alt+6` Normals)
- **Studio `Render Debugger` Panel**: `Window → Render Debugger`
- **CVar**: `r.debug_view <name>` (accepts canonical names & aliases such as `direct`, `indirect`, `unlit`, `vct`, `ev`, `nan`)
- **CLI**: `splax render shot --pass <kebab-name>`

| Category | Views (`DebugView` IDs) | RenderGraph Auto-Culling (Single Mode) |
| :--- | :--- | :--- |
| **Composite & Output** | `Final(0)`, `RawSplats(1)`, `PreTonemapHdr(38)`, `Bloom(39)` | Full chain / Bloom-only chain |
| **Direct Lighting** | `DirectLighting(18)`, `DirectDiffuse(19)`, `DirectSpecular(20)`, `Shadows(7)`, `ShadowCascades(21)`, `LightComplexity(22)` | Culls Hi-Z, Hybrid AO, GI/SSR |
| **Indirect & GI** | `IndirectLighting(23)`, `IndirectGi(9)`, `Reflections(10)`, `SkyIbl(24)`, `SurfelVct(25)` *(v0.7.5: `NEAR GI (SSIL)`)*, `WorldRc(42)` *(4-level sparse Clipmap World RC, aliases `ssrc`/`ssgi`)*, `Ssr(27)`, `Ao(8)` *(2DGS SSILVB)*, `BentNormals(28)` | `Ao`/`BentNormals` cull Froxel, Direct PBR, GI/SSR |
| **Lookdev** | `Clay(17)`, `LightingOnly(29)`, `DetailLighting(30)` | Neutral lighting & normal-detail verification |
| **G-Buffer & Material** | `BaseColor(31)`, `Normals(2)`, `Roughness(32)`, `Metallic(33)`, `MaterialAo(34)`, `Emissive(35)`, `ShadingModel(36)`, `PbrValidator(37)`, `Depth(3)`, `KindId(4)` | **Auto-culls all 5 lighting/AO/GI passes** (except `Emissive`) |
| **Diagnostics & Volume** | `FalseColorExposure(40)`, `NanInfDetector(41)`, `MpmVelocity(5)`, `MpmStress(6)`, `VolumeSegments(11)`..`VolSplatOverdraw(16)`, `WaterDepth(43)`..`WaterReflection(46)`, `ChemistryField(47)`, `LodLevel(48)`, `HlodClusters(49)` | 6-stop EV meter (`ev_bias`), NaN/Inf magenta alert, MPM, volumetric, water, 8-state chemistry & LOD/HLOD cluster overlays |

---

## 3. Studio `Render Debugger` Features

- **10 Real-Time Lighting Show Flags & LOD/HLOD Controls**: Independently toggle `Direct Sun`, `Local Lights`, `Sky IBL`, `Near GI (SSIL)` (`Surfel VCT` flag), `World RC`, `SSR`, `SSILVB AO` (`Hybrid AO` flag), `Emissive`, `Bloom`, and `Volumetrics` — plus 1-click **`All On`**, **`Direct Only`**, and **`Indirect Only`** isolation presets, and live GPU Cluster-Tree LOD / HLOD settings (`lod_bias`, `pixel_error_threshold`, `forced_lod`, `hlod_enabled`, `hlod_preview_in_edit`).
- **Material & Exposure Overrides**: Neutral 18% mid-grey albedo override, forced roughness (`0.04..1.0`), forced metallic (`0.0..1.0`), and False Color EV Bias (`-4..+4 EV`, gated to `FalseColorExposure` mode).
- **Dedicated `Graphics Settings` & Mode-Gated Studio Panels** *(v0.6.1–v0.7.0)*: `Graphics Settings` (`Window → Scene & Lookdev → Graphics Settings`) centralizes 1-click platform/style profiles (`Desktop Realistic (PBR + RT)` with `rt_glossy_reflections = true` / `max_roughness = 0.38`, `Stylized Pixel`, `Painterly Oil`, `WebGPU / Mobile Balanced` with `rt_glossy_reflections = false`), Cluster-BVH Glossy RT Reflections, MegaLights ReSTIR DI, 2DGS Visibility Buffer, experimental 32B Compact Static Splats, and PBR/GI/Upscaler controls; `Style`, `Environment`, `Post-Process`, and `World Settings` dynamically gate controls to the active `StylizationPipelineMode`, paired with a quick Viewport `Cam ▾` camera/preset menu.
- **Single-Frame GPU Compare Modes**:
  - **Split-Screen A/B**: Left half renders pixel-exact `Final Lit`, right half renders any selected `DebugView`, with an interactive draggable vertical divider handle directly in the Studio Viewport.
  - **2×2 Quad Overview**: Zero double-rasterization 4-quadrant live viewport with 3 presets (`Lighting`, `Material`, `GI Breakdown`) and corner badges.
- **Viewport Overlays**: Automatic bottom-left color-ramp legends for heatmap/validator modes (`FalseColorExposure`, `ShadowCascades`, `LightComplexity`, `PbrValidator`, `ShadingModel`, `NanInfDetector`) and bottom-right `Debug Overrides Active [Reset]` warning pill.

---

## 4. Structured Logging, CVars & Profiling (`engine-debug`)

- **LogHub (`user://logs/splax.jsonl`)**: Structured JSONL logs with category filtering, deduplicated `splax log summary`, and `splax log assert` CI checks.
- **Built-in CVars**: `log.level`, `log.file_enabled`, `r.debug_view`, `r.pixel_scale`, `r.style_preset`, `debug.draw`, `prof.enabled`, `sim.pause`.
- **Profiler & Trace Export**: Live per-stage microsecond breakdown (`Input`, `ScriptAndGas`, `Gameplay`, `Render`) with Chrome Tracing JSON export (`splax debug trace-export`).

---

## 5. Agentic 3D Modeling CLI, Read-Only Visual Inspectors & Stdio MCP

Grounded in `arXiv:2611.01860v1` (see [AGENT_MODELING_SKILL.md](./AGENT_MODELING_SKILL.md) and [API_REFERENCE.md](./API_REFERENCE.md#9-agentic-3d-建模管线stdio-mcp-server-与三层记忆接口)), SplaX provides dedicated read-only observers, a declarative spatial layout solver, a 6-family deterministic scene verifier, a 6-stage stateful pipeline harness, and a standard Stdio MCP Server:

```powershell
# 1. Compact structural SceneStateGraph & 6-check deterministic verification
splax --preset modeling_showcase inspect state-graph
splax --preset modeling_showcase verify --checks all

# 2. Read-only visual inspection (zero MainCamera mutation)
splax --preset modeling_showcase inspect entity-sheet --entity HeroStoneArch --out arch_4view.png --isolate
splax --preset modeling_showcase inspect id-map --out scene_id_map.png --width 720 --height 420
splax --preset modeling_showcase inspect health
splax inspect compare --before before.png --after after.png --out diff_triptych.png

# 3. Declarative relational layout solving (automatically respects human locks in .splax/runs/active.json)
splax --scene my_scene.ron --in-place layout solve --constraints constraints.json --locked 1,2

# 4. Stateful 6-stage pipeline harness, human locks, spatial pins & 3-tier memory
splax pipeline init --goal "Mediterranean stone archway courtyard" --req "Hero arch grounded"
splax pipeline lock-entity 2
splax pipeline pin-add --entity 2 --note "Check keystone bevel alignment"
splax pipeline memory-search --query "floating support"

# 5. Extensible 2D Canvas Workflows, Sandboxed Luau PTC, Cinematic Lighting, DI Color Grading & Standalone Harness
splax workflow init --template modeling_strict --goal "Hero stone arch" --req "Grounded cleanly"
splax workflow init --template lighting_cinematic --goal "Warm dusk courtyard lighting" --req "Zero clipping on 18% Grey Ball"
splax workflow init --template color_grading_di --goal "Warm filmic dusk grade" --req "Balanced RGB parade & zero gamut clip"
splax workflow status
splax --scene my_scene.ron ptc run --code "return ptc.verify('integrity')" --dry-run
splax --attach auto lighting lookdev-rig spawn
splax --attach auto lighting audit
splax --attach auto lighting rig apply --id courtyard_dusk
splax --attach auto color scopes --out scopes.png
splax harness open --attach auto

# 6. Model-agnostic Stdio MCP Server (33 SSOT tools + 7 resources incl. splax://skill/lighting & splax://skill/color-grading; live Studio or offline headless with auto project-root VFS discovery)
splax --attach auto mcp serve
splax --scene my_scene.ron mcp serve
```

Launch the decoupled standalone **`splax-harness`** desktop window from SplaX Studio's top bar (**`Tools → Launch Agent Harness`**) or via `splax harness open --attach auto` for Unreal-Canvas 2D Node Workflows (`modeling_strict`, `gameplay_feature`, 6-stage `lighting_cinematic` with `CapabilityScope::LightingAuthor` geometry lock, Dailies Lighting QC thumbnails & Master Light Rigs, and 7-stage `color_grading_di` with broadcast Video Scopes & bidirectional `.cube` 3D LUT deck), real-time Live Monitor KPIs, Emergency `ReadOnly` Freeze toggle, Studio `LightingAuthor` scope badge sync, clickable `#EntityId` Studio deep-linking, 🔒 Human Entity Locks, and 3-tier memory search.
