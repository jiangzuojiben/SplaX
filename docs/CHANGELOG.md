# SplaX Engine changelog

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
