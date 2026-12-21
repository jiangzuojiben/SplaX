# SplaX Engine changelog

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
