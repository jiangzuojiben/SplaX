# Dual-Viewport Architecture & Studio RunTime Window Guide

SplaX Studio supports simultaneous, independent **Scene (`Viewport`)** and **RunTime (`RunTime`)** viewports powered by a 3-tier multi-viewport rendering architecture (`Device → World → Viewport`).

---

## 1. Architecture Overview

### Three-Tier GPU Ownership (`engine-render`)

| Tier | Scope | Owned Resources |
| :--- | :--- | :--- |
| **Tier 1: Device** | Immutable for renderer lifetime | Compiled `wgpu` pipelines, bind-group layouts, static LUTs, samplers, `zero_rgba16f_tex` / dummy fallbacks |
| **Tier 2: World** | Updated **once** per world frame | `GpuSplatPool`, Cluster-BVH TLAS & `BucketSurfel8B`, Option 2B World RC Clipmap (`wrc_targets`), 3D `DynamicVolumePool` fluid/MPM sim, GPU terrain/water dispatch, `DynamicTexturePool` |
| **Tier 3: Viewport** | Isolated per `ViewportId` | `TransientResourcePool`, `BindGroupCache`, TAA/FSR2 & Painterly 4.0 history pairs, `ShadowViewTargets`, lazy `MegaLightsViewTargets` / `RtGlossyViewTargets`, per-view Auto-Exposure buffer, `ExtractedTargets` + `scene_epoch` + `entity_ids`, per-view `.rgraph.ron` persistent pairs, per-view UI overlay batch, and saved debug-resolve uniforms |

- **Zero Cross-Viewport Pollution**: Resizing `RunTime` or viewing a different angle never resets `Scene`'s TAA/FSR2, Painterly, shadow, or auto-exposure history, nor overwrites `Scene`'s RT5 picking buffer (even when both panes have identical dimensions).
- **Automatic Idle Reclamation**: Non-primary viewports (`Runtime`, `SubCamera`, `Custom`) are automatically evicted after `120` idle world frames (`VIEWPORT_IDLE_EVICT_FRAMES`), releasing their transient textures and cached bind groups; `SplatRenderer::release_viewport(id)` can also reclaim them immediately.

### World-Frame Execution Order (`engine-runtime` & `splax-studio`)

1. **UI Layout & Resize First**: Studio runs `egui_ctx.run` before rendering so visibility (`scene_visible`, `runtime_visible`) and target dimensions are known up front. `EditorViewport::ensure_size` updates textures in-place (bumping `generation`) before rendering, preventing single-frame black flashes on resize or first open.
2. **World Producers Once (`begin_render_frame`)**: Runs dirty sync, Stage 2 Luau/GAS ticks, Stage 3 skeletal animation, Stage 3b cinematics/`CameraBrain`/VFX, Stage 7 physics, GPU terrain/water, Cluster-BVH build, and a single 3D fluid/MPM simulation step, then submits `world_enc` **before** any consumer reads it.
3. **RTT Sub-Cameras**: Any active in-world `CameraComp` with `render_target: Some("dyn://<slot>")` renders in an isolated `ViewportId::SubCamera(hash)` submission against the freshly updated world, followed by `refresh_dirty_light_textures`.
4. **Anchor-First Visible Viewports (`encode_viewport_render`)**:
   - Exactly **one** visible viewport acts as the GI/profiling anchor per frame (`Runtime` during Play or Runtime-only; `Primary` during Edit).
   - The anchor renders first, updating Option 2B World RC Clipmap and publishing post-flip `wrc_ping` + bounds to `WorldFrameSnapshot` so the secondary viewport reads valid GI without double-stepping.
   - Each viewport updates its own underwater meniscus uniform (`sync_water_view_camera`), renders its own UI overlay batch, and submits its own `CommandEncoder`.
5. **World Finalize (`end_render_frame`)**: Snapshots `prev_instances_buf` **once** per world frame (keeping motion vectors accurate for every viewport), evicts idle non-primary viewports, and closes the frame profiler once.
6. **Zero-Visible-Viewport Path (`step_frame_without_viewports`)**: When neither pane is visible, pending ticks and world simulation still step (or discard transient fluid impulses when paused), preventing unbounded queue growth.

---

## 2. Dual-Camera Separation (`editor_camera` vs `play_camera`)

- **`Scene` (`ViewportId::Primary`) → `EngineHost::editor_camera()`**:
  - Controlled by free editor orbit/pan/zoom (`state.camera`) and Gizmos/brushes.
  - Never hijacked by `CameraBrainRuntime`, `CameraComp`, `ScriptCameraAction`, or `camera_shake` while in Play mode.
- **`RunTime` (`ViewportId::Runtime`) → `EngineHost::play_camera()`**:
  - Resolution priority:
    1. Edit Sequencer scrub preview camera (when scrubbing a `SequencerComp`).
    2. Live `CameraBrainRuntime::current_pose` in Play, or read-only `evaluate_camera_brain_preview` in Edit (supporting `Fixed`, `FollowTarget`, `DollyOnSpline`, `LookAtTarget`, and `SpringArm` without mutating runtime brain state).
    3. Active primary `CameraComp` entity.
    4. Isolated `play_fallback_camera` (written by script fallback camera actions and Play `ctx.scene.load` transitions without mutating `state.camera`), falling back to `state.camera`.
- **Standalone Players (`splax-player`, `splax-player-web`)**: Continue calling `encode_render_to_view` + `effective_camera()`, preserving free-orbit camera control even when a scene contains a static primary `CameraComp`.

---

## 3. Using the Studio `RunTime` Window

- **Docking & Split View**: Both `Viewport` (Scene) and `RunTime` are included in all Studio workspace presets. Drag `RunTime` beside `Viewport` to edit the scene on one side while watching live game camera framing, HUD, and Play simulation on the other.
- **Layout Persistence**: `.splax/studio_layout.ron` uses `schema_version: 2`. Legacy v1 layouts auto-inject `RunTime` once beside `Viewport`; closing `RunTime` in v2 is preserved across restarts (re-open anytime from `Window -> Core Level Editor -> RunTime`).
- **Transport & Shortcuts**:
  - Press **`F5`** (or click **Play / Stop** in the `RunTime` header bar) to start/stop Play mode. Starting Play automatically focuses `RunTime` (and maximizes it when **Max on Play** is enabled, restoring your dock layout on Stop).
  - Use **Pause** and **Step** to advance deterministic fixed ticks while inspecting the live scene in `Scene`.
- **Header Controls**:
  - **Aspect Ratio**: `Free Aspect`, `16:9`, `16:10`, `4:3`, `9:16 (Portrait)`, `1:1` with automatic dark letterboxing.
  - **Max on Play**: Temporarily maximizes `RunTime` during Play and restores your workspace on Stop.
  - **Mute**: Toggles the `Master` audio bus via `CommandBus`.
  - **Stats**: Compact translucent FPS, frame-time, physical resolution, and active Play camera overlay.
  - **Play Cam Badge**: Shows the active `VirtualCameraComp` or `CameraComp` name (or amber fallback indicator when none exists).
- **Input Focus & HUD Coordinates**:
  - Gameplay keyboard and mouse inputs are forwarded **only while `RunTime` is focused** (indicated by a green border in Play mode) or during active Enhanced Input key rebinding.
  - Clicking outside `RunTime` or switching OS window focus immediately blurs `RunTime` and releases all held keys/buttons.
  - Pointer positions inside `RunTime` are mapped to **physical letterbox-local coordinates** matching `UiCanvasComp` HUD hit-testing.
- **Scene Picking under FSR2**: Clicking in `Scene` records normalized `(u, v)` coordinates mapped directly to the rendered RT5 G-Buffer extent via `pick_virtual_uv_for(ViewportId::Primary, ..., Some(host.scene_epoch))`, remaining accurate under FSR2 render scaling and immune to stale entity IDs after despawn or Play/Stop transitions.
- **Live Screen Recording**: Recording automatically selects `RunTime` when visible in Play (or when `RunTime` is the sole visible pane), `Primary` otherwise, and skips capture when neither pane renders—restoring the selected viewport's exact camera clipping planes, style/lighting uniforms, and HUD before resolving.
