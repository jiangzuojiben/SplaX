# SplaX Luau Scripting & SDK Guide

SplaX runs sandboxed **Luau** scripts (`res://scripts/**/*.luau`) through a deferred-command bridge (`engine-script`). Core engine systems never depend on scripts. Scripts shared by **Desktop/Mobile (`mlua-native`)** and **WebGPU browsers (`web-luau-sidecar`)** must use APIs available on both bridges.

---

## 1. Script Architecture & Lifecycles

Scripts live under `scripts/` (accessed via `res://scripts/...`) and return a module table `M`:

```lua
--!strict
local M = {}

function M.on_ready(ctx)
    ctx.log("Entity #" .. tostring(ctx.owner) .. " initialized")
end

function M.on_physics_tick(ctx, dt)
    -- Fixed-timestep gameplay logic (60 Hz default)
end

function M.on_frame(ctx, dt)
    -- Variable render-frame hook (visual polish / HUD)
end

function M.on_late_frame(ctx, dt)
    -- Post-physics/post-KCC hook ideal for zero-lag Luau third-person cameras
end

function M.on_trigger_enter(ctx, other_id, trigger_id) end
function M.on_trigger_stay(ctx, other_id, trigger_id, dt) end
function M.on_trigger_exit(ctx, other_id, trigger_id) end
function M.on_ui_click(ctx, node_id) end
function M.on_destroy(ctx) end

return M
```

### Supported Script Roles
1. **Entity Behaviors (`ScriptComp`)**: Attached to entities via `script_path` (e.g. `"behaviors/patrol"`) with typed `params` map.
2. **Global Autoloads**: Configured in `splax.project.ron` under `autoloads`; persist across `ctx.scene.load(uri)` transitions while receiving `on_scene_changing` / `on_scene_loaded`.
3. **Gameplay Abilities (`AbilityDef.script_module`)**: Coroutine-capable Luau modules with `ctx.commit_ability()` and async `ctx.task.*` (wait delay, montage event, wait gameplay event).
4. **Gameplay Cue Handlers**: Registered cue modules reacting to `on_active` / `while_active` / `executed` / `removed` cues.
5. **Editor Hooks (`scripts/editor/*.luau`)**: Studio-only authoring helpers executed in `EditorScriptHost` (for example, [scene_doc_sync.luau](../scripts/editor/scene_doc_sync.luau) demonstrates syncing related Markdown docs in `Asset Viewer` when switching scenes).

---

## 2. Luau SDK API Surface (`ctx.*`)

The complete strict type definition file lives at [scripts/types/splax.d.luau](../scripts/types/splax.d.luau) and is automatically kept in sync with `engine_script::generate_luau_type_stubs()`.

| Namespace | Key Capabilities |
| :--- | :--- |
| `ctx.world` | Transform (`get_pos`, `set_pos`, `translate`, `set_rot`, `set_scale`), hierarchy (`get_parent`, `get_children`, `set_parent`), tags, active & batch group toggling (`set_active`, `set_group_active`), custom data, spatial queries (`raycast`, `sphere_cast`, `probe_spring_arm`, `query_radius`, `overlap_sphere`), runtime color/emissive/light overrides, `spawn_prefab`, `spawn_entity`, `spawn_particle_burst` (native), `despawn` |
| `ctx.char` (native) | Queue `move` or `teleport`, read the controller snapshot with `state`, `is_grounded` or `velocity` |
| `ctx.input` | Enhanced Input `action_state(name)`, `is_action_triggered(name)`, `action_axis2d(name)`, `add_context` / `remove_context`, `begin_rebind` / `save_overrides` / `reset_overrides`, `play_rumble`, high-refresh cursor capture (`set_cursor_locked`, `is_cursor_locked`, `arm_cursor_capture_on_next_click`, `was_cursor_capture_clicked`), plus raw key/mouse polling |
| `ctx.gas` | `apply_effect`, `activate_ability`, `cancel_abilities_with_tags`, `get_attribute`, `has_tag`, `send_event`, `cue` |
| `ctx.physics` | MLS-MPM radial/directional impulses (`apply_impulse`, `apply_fluid_impulse`) |
| `ctx.anim` | `set_float`, `set_bool`, `set_trigger`, `play_montage`, `set_ik_target`, `set_aim_target`, `set_bone_pose` / `clear_bone_pose`, bone world-space queries |
| `ctx.contact` | L1 Material Contact Matrix (`emit`, `preview`, `resolve_surface`, `mount_matrix`, `unmount_matrix`, `set_rule`, `set_surface_parent`, Play-scoped with deterministic `Stop` rollback) |
| `ctx.terrain` / `ctx.chem` / `ctx.destruct` | Terrain height sampling, craters, trails; 5-element chemistry injection (`fire`, `water`, `oil`, `frost`, `electricity`); demolition blasts, `probe_material` & `probe_material_info` (255-slot `DestructMaterialInfo` palette/physics query) |
| `ctx.vfx` / `ctx.wind` / `ctx.paint` | Spawn/stop VFX recipes, toggle ribbon trails; wind global velocity/guiding/impulses; runtime splat decal stamping |
| `ctx.camera` / `ctx.sequence` | Virtual camera priority/blend/shake/trauma/dolly, `set_virtual_pose` (`CameraBodyMode::External`) & `set_move_basis_yaw`; Level Sequencer `play`, `pause`, `stop`, `seek` |
| `ctx.audio` | Wwise-semantic `post_event`, `play_file`, `stop_playing`, `set_rtpc`, `set_switch`, `set_state`, `post_trigger`, `load_bank`, `set_bus`, live bus peak telemetry |
| `ctx.ui` / `ctx.scene` / `ctx.bus` / `ctx.storage` | Retained pixel UI text/progress/visibility updates & click polling; runtime scene transitions; decoupled topic pub/sub bus (bridged to C-ABI native plugins); `user://` JSON save/load |
| `ctx.render` | Declarative custom RenderGraph control (`load_graph`, `set_enabled`, `set_param`) over Splat-First `.rgraph.ron` passes, zero-rebake `apply_lighting_preset(uri_or_table)` (`LightingAtmospherePreset` supporting `lighting` PCSS/cookies, `volumetric_fog.start_distance`, `post.upscaler_mode` / TAA / FSR 1.0 & 2 / `post.dof` PhysicalLens & TiltShift), plus runtime LOD/HLOD control (`set_lod_bias`, `set_forced_lod`, `set_hlod_enabled`) |
| `ctx.texture` | Runtime `DynamicTexturePool` slot authoring (`create`, `upload_rgba8`, `draw_text_grid`) for directional & `SpotLightComp` Gobo/cookie projections, textured/video LTC Area Lights (`RectLightComp.texture_uri` via `LightTextureArray`), native `GlyphAscii` custom atlases, & custom WGSL bindings (`dyn://<slot>`, per-frame `upload_rgba8` budget warns `>256×256` and rejects `>512×512` pixels) |
| `ctx.splat` | Frame-0 deterministic GPU splat patching (`update_range` up to `16,384` points/frame with anisotropic quaternion `rot`, `footprint`, `outline_group_id`, `ramp_id`, and `mat_slot` indexing `MaterialPaletteComp`, plus `set_active_count(entity, count)`) with `Stop` rollback; offline `splax scene bake-splats` and `.spz`/`.ply` preserve multi-material `.matslot.bin` palettes and SH1–3 coefficients |
| `ctx.debug` | 3D debug draw (`line`, `sphere`, `box`, `arrow`, `text`), CVar get/set, console command dispatch, scoped profiler markers |

---

### Native particle bursts and character movement in v0.7.7

Refresh the generated declarations with `splax script types --project <project>`. Use these forms for typed scripts. The Web sidecar does not expose `ctx.char` or `ctx.world.spawn_particle_burst`.

```luau
-- Inside a native gameplay callback, on a jump request
local state = ctx.char.state(ctx.owner)
if state and state.grounded then
    ctx.char.move(ctx.owner, 0.5, -0.25, true, false)
    local pos = ctx.world.get_pos(ctx.owner)
    if pos then
        ctx.world.spawn_particle_burst("JumpDust", pos, {255, 180, 90}, 16, 0.5, 0.25)
    end
end
```

- `ctx.char.state(entity) -> CharacterState?` returns `nil` without a controller snapshot. Read `grounded`, `ground_entity`, `vx`, `vy`, `vz`, horizontal `speed`, `coyote_timer` and `jump_buffer_timer` from the snapshot. A queued move takes effect after the callback.
- `ctx.char.move(entity, dx, dz, jump?, sprint?)` clamps each axis to [-1, 1]. Both flags default to false. The old `move(entity, {dx, dz}, jump?, sprint?)` still works at runtime.
- `ctx.world.spawn_particle_burst(name, pos, color, count?, radius?, ttl?)` takes a lifetime in seconds. The old `spawn_particle_burst(pos, color, count?, ttl?)` uses the name `ParticleBurst` and radius 0.6. Its fourth argument is still the lifetime.

When painting with `ctx.splat.update_range`, set the active prefix with `ctx.splat.set_active_count`. A particle spawn or expiry can rebuild the non-MPM Play pool. Surviving entities retain their active points up to the new capacity, including writes made on the spawn frame. Stop restores the Edit scene.

---

## 3. Native `mlua` vs. WebGPU WASM Sidecar & Script-Free Builds

| Target / Build Mode | Cargo Feature | Script Engine |
| :--- | :--- | :--- |
| Desktop Studio / Player / CLI | `engine-runtime` default (`scripting`, `mlua-native`) | Vendored C++20 Luau VM (`mlua 0.10`) with memory & instruction-count sandbox |
| Android / iOS Mobile Player | `mlua-native` | Vendored C++20 Luau VM compiled via NDK / Xcode C++ |
| WebGPU Browser Player (`wasm32`) | `web-luau-sidecar` | Browser `luau_vm.wasm` sidecar or hardened ES transpiler VM via `templates/web_shell/luau_bridge.js` JSON snapshot bridge (atomic heap budgeting, shared upvalue cells & local cycle collection) |
| Pure Script-Free Rust Runtime | `engine-runtime --no-default-features` | Zero `engine-script`, zero `mlua` in Cargo dependency graph (`crate::script_shim` null backend) |

---

## 4. LSP Setup & Verification Workflow

```powershell
# 1. Regenerate `.splax/types/splax.d.luau` and `.luaurc` for luau-lsp / VS Code
splax script types

# 2. Syntax-check + SSOT SDK symbol validation (`splax.d.luau`) for all `.luau` scripts
splax script check

# 3. Execute headless `*_test.luau` unit tests or multi-frame 60Hz scene playtests
splax script test
splax --scene scenes/gas_arena.ron script test --frames 60

# 4. Run one-shot L2.5 Sandboxed Luau Authoring PTC (`ptc.*`) in an atomic transaction
#    (also permitted under `CapabilityScope::LightingAuthor` with strict per-entity geometry protection in `EngineStatePtcHost`)
splax --scene my_scene.ron ptc run --code "return ptc.verify('integrity')" --dry-run

# 5. Hot-reload scripts on a live Studio / Player instance
splax --attach auto script reload
```
