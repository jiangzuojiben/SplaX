# SplaX Engine changelog

## v0.7.7 — 2026-12-21

Changes since v0.7.6 (`2877072`) from `cacb9d4`.

- **Native Luau SDK.** The generated types now describe the named particle burst with an optional radius, scalar X/Z movement and the optional `CharacterState` snapshot. The native bridge also accepts the previous position-first burst and vector movement calls. The Web sidecar does not expose these calls.
- **Play mode.** Spawning or expiring a particle burst could erase painted splats. Non-MPM pool rebuilds now restore surviving entities’ active `DynamicSplatComp` points and counts up to their new capacities. A pending rest-to-live copy runs before same-frame script patches. Replacing the scene clears the previous bindings, and Stop restores Edit state.

Run `splax script types --project <project>` to refresh IDE declarations. See the [scripting guide](SCRIPTING_GUIDE.md) for migration examples and the [API reference](API_REFERENCE.md) for argument limits and state fields.
