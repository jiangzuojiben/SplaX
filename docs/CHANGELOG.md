# SplaX Engine changelog

## v0.7.13 — 2026-12-27

Changes since [v0.7.12](https://github.com/jiangzuojiben/SplaX/tree/v0.7.12).

- **64-Byte `ProjectedSplat`, Full-16-Bit 2-Pass Radix Sort & MXINT8 Block SH.** Compacted GPU `ProjectedSplat` from `112 B` to `64 B` (`-42.9%` projection bandwidth & VRAM) and upgraded the translucent player sort to a 2-pass full-16-bit radial depth + 32-bit `gid` KV radix sort (`-45%` sort pass time vs 4-pass with uniform 16-bit depth precision above `65,536` visible splats), while restoring full `vals_b` capacity for standalone 4-pass KV callers. Added `32`-splat MXINT8 block-quantized SH1–3 (`SplatShMxInt8`), closed-form scanline ellipse-tile binning, and O(N) evidence-guided pruning (`prune_refine.rs`).
- **Pure-Rust/WebGPU Differentiable 3DGS Optimizer (`engine-fit`, L2 Tooling Only).** Added `crates/engine-fit` (strictly excluded from `splax-player`, `splax-player-web`, and `splax-player-mobile`) and `splax asset reconstruct` with dynamic GPU prefix-sum tile-pair lists + 4-pass 2D-dispatched radix sort (zero `256`-splat foreground truncation), overflow-proof IEEE-754 `f32` CAS gradient accumulation, exact `∂Σ_2D/∂p_cam` & unsaturated `mip_comp` Jacobians, exact two-ring `20×20` `3×3` D-SSIM workgroup-boundary & image-border multiplicity adjoints, proportional Eq. (2) Fisher pruning, `3×3×3` local-probe selective child creation, optional progressive resolution, strict `--max-splats` enforcement, and honest post-export PSNR evaluation.
- **Renderer, HLOD & Asset Pipeline Reliability Fixes.** Tightened coplanar visibility depth tie-breaking in `splat_2dgs.wgsl` to a `0..1023`-ULP 32-bit avalanche hash (eliminating `2 cm` surface inversion while preserving balanced coplanar stability), added missing `workgroupBarrier` in `tile_splat_forward.wgsl`, resolved the Clap `--scene` conflict on `splax scene build-hlod` / `bake-splats`, hashed `refine_iters` into HLOD incremental caches (skipping refinement & preserving bit-identical `.spxg2` files on cache hits), preserved Oct12 normals through HLOD proxy polish, fixed non-centered principal point `(cx, cy)` unprojection, and sampled RGB-D adaptive child motion masks at child pixel coordinates.

Luau scripts and existing scenes need no migration for this patch.

## v0.7.12 — 2026-12-24

Changes since [v0.7.11](https://github.com/jiangzuojiben/SplaX/tree/v0.7.11).

- **Terrain Clipmap & Water Shoreline Alignment.** Aligned `terrain_clipmap.wgsl` and `water_splats.wgsl` height/normal texture sampling to half-texel vertex centers (`(uv * (dims - 1) + 0.5) / dims`), switched mip selection from ring heuristics to world-step / texel-density `log2(span) + morph`, and replaced filtered `biome_flow_tex` lookup in `terrain_clipmap.wgsl` with discrete mip-0 nearest-vertex `textureLoad` to prevent interpolated biome IDs along boundaries.
- **Odd-Dimension Polyphase Terrain Mip Downsampling.** Upgraded `terrain_field_mip.wgsl` with area-conserving 3-tap polyphase axis filtering (`build_axis_taps`) for odd grid dimensions (e.g., `193 -> 96`) alongside even 2-tap filtering, preserving border rows/columns and linear ramps while sampling discrete center biome IDs. Added 5 GPU regression tests across `engine-gpu` (`terrain_clipmap` & `water_splats`).
- **WebGPU (Chromium Tint) WGSL Compatibility.** Parenthesized the comparison operands inside `select((h < fade_a), (h >= (1.0 - fade_a)), fade_sign != 0u)` in `project_splats_clustered.wgsl` so strict WGSL template-list parsing in Chromium Dawn/Tint no longer rejects the clustered projection compute pipeline.

Luau scripts and existing scenes need no migration for this patch.

## v0.7.11 — 2026-12-24

Changes since [v0.7.10](https://github.com/jiangzuojiben/SplaX/tree/v0.7.10).

- **Pure 4-Level World 3D RC Clipmap GI (Surface Cache Removal).** Removed Near-Field Surface Cache (`surface_cache.*`), half-resolution SH À-Trous reconstruction (`wrc_reconstruct.*`), `gi_invalidation.rs`, and `INSTANCE_FLAG_DYNAMIC_SURFACE` (-7,503 net lines across 25 files), restoring deterministic 32-ray Fibonacci hemisphere integration with single-pass `cs_wrc_bake_atlas`, 64 B/probe SH, and deadband hysteresis locking (`alpha = 0.75`). Removed the hard history-reset branch on smooth light updates so animated local lights (e.g., Sponza candles) converge smoothly without flicker (`sponza_showcase.ron` Final steady-state `MAE = 0.00013`, `P4 = 0.0000%`).
- **Preserved Static-Freeze Character `NO_GI` & Pixel-Local Direct Shadow Denoising.** Retained v0.7.10's automatic `NO_GI` classification for non-emissive skinned characters, lock-free per-instance `GpuSplatPool` dirty versioning (`BvhPrepareResult`), and pixel-local `rt_shadow_denoise.wgsl` gating—allowing pure World 3D RC to stay statically frozen during skeletal idle breathing while keeping sunlit ground penumbrae rock-steady (`stoat-atelier` 96-frame steady-state background Indirect MAE `0.00076`, Direct MAE `0.02607`, Final MAE `0.01834`, beating both Surface Cache and raw pre-Surface-Cache baselines).
- **Cleaned Up Config & Render Debug Views.** Removed the 4 Surface-Cache-only `LightingSettings` fields (`gi_atrous_iterations`, `gi_bounce_alloc_enabled`, `gi_quality_preset`, `gi_emissive_mis_enabled`), `GiQualityPreset`, and 6 GI diagnostic `DebugView` variants (`50..=55`) across CLI, Studio `Render Debugger`, and bilingual i18n tables (`DebugView::ALL.len() == 50`, preserving `ShadowAdaptiveSpp = 56`). Existing RON/JSON scenes with legacy fields load seamlessly without migration.

Luau scripts and existing scenes need no migration for this patch.

## v0.7.10 — 2026-12-23

Changes since [v0.7.9](https://github.com/jiangzuojiben/SplaX/tree/v0.7.9).

- **Character vs. Static Scene GI Separation.** Added `INSTANCE_FLAG_DYNAMIC_SURFACE` (bit 14) and automatic GI role classification in `resolve_entity_gi_shadow_exclusions`: when `SplatAssetRefComp.exclude_from_gi` is `None` (Auto), non-emissive GPU-skinned characters (`SkeletonComp { skinned: true }`) default to GI `ReceiverOnly` (`NO_GI = true`, `NO_SHADOW = false`) so they receive smooth indoor GI and cast crisp direct shadows without polluting world-space GI ray traces; emissive skinned entities and explicit `exclude_from_gi: Some(false)` overrides remain GI casters.
- **Dynamic Geometry & Emissive GI Decoupling.** Added lock-free per-instance dynamic dirty versioning (`instance_dynamic_ver`) in `GpuSplatPool` and per-entity dirty tracking in `GpuSplatSkinner`, upgraded `ShadowBvhSystem::prepare_bvh` to return structured `BvhPrepareResult` (`static_topology_changed` / `shadow_casters_changed` / `gi_dynamic_casters_changed`, synced across multi-viewport `WorldFrameSnapshot`), and added O(materials) `compute_emissive_gi_signature` decoupled from `dynamic_shadow_ver`. Eliminated full-scene `Global Shock` invalidations on skeletal breathing and dynamic micro-motion—cutting `stoat-atelier` steady-state background Indirect Lighting MAE by **95.4%** on Desktop High (`0.32291 → 0.01479`, visibly changed pixels `0.928% → 0.004%`) and **94.9%** on Desktop Ultra (`0.42546 → 0.02161`).
- **Dynamic-Surface Patch Skip & Seamless Character Reconstruction.** Updated `cs_sc_alloc_visible` (`6/8 SB, 3/16 Tex`) to skip allocating persistent world-space Surface Cache patches on `NO_GI | DYNAMIC_SURFACE` pixels and `cs_wrc_reconstruct` (`6/8 SB, 5/16 Tex, 4/4 Storage Tex`) to reconstruct dynamic/character pixels uniformly through 3D volumetric World RC + SSIL, eliminating moving-character patch trails and foot-to-torso SC/WRC seams.
- **Pixel-Local Direct Shadow Denoising.** Gated `shadows_dynamic` on `shadow_casters_changed` (`!NO_SHADOW`) and updated `rt_shadow_denoise.wgsl` so local dynamic casters under a stationary sun keep distant static sunlit penumbrae locked at 64-frame temporal history (`temporal_blend_min = 0.015`) while only moving pixels or locally diverging shadows drop to 12-frame fast response—cutting `stoat-atelier` Direct Lighting background MAE by **70.3%** (`0.08771 → 0.02607`).

Luau scripts and existing scenes need no migration for this patch.

## v0.7.9 — 2026-12-23

Changes since [v0.7.8](https://github.com/jiangzuojiben/SplaX/tree/v0.7.8).

- **Near-Field Surface Cache & Flicker-Free GI.** Added dual-level toroidal Near-Field Surface Cache (`SC0`/`SC1`), half-resolution SH À-Trous denoising, Emissive cluster MIS, and cross-platform GI quality tiers (`Mobile`, `WebGpu`, `DesktopHigh`, `DesktopUltra`). Replaced global binary GI history wipes with persistent-ID (`stable_id`) baseline tracking, scene-AABB culling, spatially-scoped `Smooth`/`Shock` invalidation spheres, priority shock-drain scheduling, convergence self-gating, and deterministic distance-culled local-light bounce evaluation—cutting Sponza continuous candlelight flicker by >92% while eliminating post-sun-off lighting residuals.
- **GPU Cluster-Tree LOD, HLOD & Per-Material `AlphaMode`.** Added SPXG v2 hierarchical cluster-tree LOD, GPU instance culling, indirect cluster-tree cut/scatter, `LodGroupComp` / `HlodMemberComp` scene HLOD baking (`splax scene build-hlod`), and deterministic per-material `AlphaMode` (`Auto` / `Opaque` / `Mask` / `BayerDither` / `Translucent`).
- **BVH, Shadows & Coplanar Stability.** Upgraded Cluster-BVH TLAS to 16-bin SAH with tighter sub-cluster AABBs, added history-variance adaptive RT shadow ray counts with SPP heatmap debug view, stabilized coplanar visibility depth tie-breaking, and constrained coplanar GStex UV/material seam ellipses with normal prefiltering.
- **Studio `Scene` / `Game` Tabs.** Renamed Studio's main `Viewport` and `RunTime` dock tabs to `Scene` and `Game` (bilingual `en_us` / `zh_cn`) while preserving full backward compatibility with saved `.splax/studio_layout.ron` layouts.

Luau scripts and existing scenes need no migration for this patch.

## v0.7.8 — 2026-12-21

Changes since [v0.7.7](https://github.com/jiangzuojiben/SplaX/tree/v0.7.7) in [PR #4](https://github.com/jiangzuojiben/SplaX/pull/4).

- **Android.** Regenerate the Gradle export to pick up the aligned Kotlin libraries, AndroidX theme and GameActivity dependency. The player waits for focus before cold GPU setup and synchronizes software Vulkan submissions before presentation.
- **iOS.** The Metal simulator now uses CPU sorting and direct draws on the same game scene. Physical device builds retain indirect rendering. See the [packaging guide](BUILD_AND_PACKAGING.md) for simulator rendering limits.
- **WebGPU.** Fixed WGSL validation and radix scan bounds, isolated SSAA dispatch arguments from writable storage, and corrected fallback detection when the browser lacks a usable WebGPU entry point.
- **Verification.** Release tags now run the mobile simulators and browser checks. The smoke tests check actual scene pixels as well as runtime telemetry. Linux captures a Lavapipe render. The [six-platform run](https://github.com/jiangzuojiben/SplaX/actions/runs/50827631174) verified the code before the version bump.

Luau scripts and existing scenes need no migration for this patch.

## v0.7.7 — 2026-12-21

Changes since v0.7.6 (`2877072`) from `cacb9d4`.

- **Native Luau SDK.** The generated types now describe the named particle burst with an optional radius, scalar X/Z movement and the optional `CharacterState` snapshot. The native bridge also accepts the previous position-first burst and vector movement calls. The Web sidecar does not expose these calls.
- **Play mode.** Spawning or expiring a particle burst could erase painted splats. Non-MPM pool rebuilds now restore surviving entities’ active `DynamicSplatComp` points and counts up to their new capacities. A pending rest-to-live copy runs before same-frame script patches. Replacing the scene clears the previous bindings, and Stop restores Edit state.

Run `splax script types --project <project>` to refresh IDE declarations. See the [scripting guide](SCRIPTING_GUIDE.md) for migration examples and the [API reference](API_REFERENCE.md) for argument limits and state fields.
