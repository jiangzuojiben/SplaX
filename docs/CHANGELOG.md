# SplaX Engine changelog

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
