# SplaX

## Code Review Rules

Review the changed behavior and its callers. Apply the relevant checks below.
Prioritize regressions introduced by this PR. For each finding, identify the
changed line, a concrete trigger, and the consequence for a player, author, or
tool. Suggest a small reproduction or regression test where useful. Skip style
preferences, speculative optimizations, and duplicate reports of the same bug.

- **Rust safety and reliability.** Check ownership across FFI and callbacks,
  thread shutdown, lock ordering, and error paths. Look for panics on malformed
  assets and handles or resources left live after a failed load.
- **Engine boundaries.** Follow [the dependency contracts](docs/ARCHITECTURE.md).
  Keep `engine-ecs` dependent only on `engine-core` among engine crates. Keep
  scripting optional in `engine-runtime`, graphics out of headless layers, and
  editor and sample dependencies out of shipping players. Check feature flags
  and transitive dependencies as well as imports.
- **ECS.** Trace entity references across despawn, ID reuse, scene replacement,
  and deferred commands. Check component removal, update order, and stale
  references retained in snapshots or scripts.
- **GPU and WGSL.** Compare Rust buffer sizes, alignment, strides and binding
  types with their shader declarations. Check dispatch bounds, pass ordering,
  resource lifetimes after resize, and reads of uninitialized or aliased data.
- **Luau.** Preserve sandbox limits and the snapshot/command boundary. Compare
  `ctx.*` arguments, return values and errors across the native bridge, Web
  sidecar, generated declarations, and existing scripts. A matching declaration
  file alone cannot detect a change in the native implementation.
- **Scenes and editor state.** Check that existing RON and JSON scenes load,
  new fields have compatible defaults, and round trips preserve component
  data. Verify that stopping Play restores Edit state and undo/redo remains
  consistent after a failed command.
- **Platform compatibility.** Check conditional compilation, paths, device
  limits and blocking calls across desktop, browser WebGPU, Android and iOS.
  A Linux host build cannot exercise target-specific branches.
- **Frame cost.** Check for new allocations, synchronous GPU readbacks,
  repeated shader or pipeline creation, and repeated world scans in hot paths.
  Identify the call frequency and data size that make a regression significant.

See [PR checks and review](docs/PR_REVIEW.md) for the CPU test scope and
the separate platform validation workflow.
