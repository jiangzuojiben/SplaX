# SplaX Build, WebGPU & Production Packaging Guide

SplaX supports two distinct production packaging pipelines:
1. **Engine SDK Distribution (`cargo xtask`)**: Builds and verifies redistributable engine binaries, C-ABI/Luau SDK headers, and prebuilt cross-platform Export Templates (`dist/engine/`).
2. **Game Project Export (`splax build`)**: Packages a game project's assets/scenes/scripts into an encrypted/indexed `.spak` archive and emits ready-to-ship executables or web/mobile bundles.

---

## 1. Engine SDK Distribution (`cargo xtask`)

```powershell
# Build a specific Export Template (windows-x64 | linux-x64 | macos-arm64 | web-webgpu | android-arm64 | ios-arm64)
cargo run --release -p xtask -- build-template --target windows-x64 --profile release --out-dir dist/templates
cargo run --release -p xtask -- build-template --target web-webgpu --profile wasm-shipping --out-dir dist/templates

# Assemble a complete redistributable Engine SDK (`dist/engine/`)
# Produces: bin/ (splax, splax-studio, splax-harness, splax-player), sdk/ (splax.d.luau, C-ABI headers), templates/ + SHA-256 manifests
cargo run --release -p xtask -- dist-engine --out-dir dist/engine

# Desktop-only fast SDK assembly (skips wasm-bindgen/wasm-opt step)
cargo run --release -p xtask -- dist-engine --skip-web --out-dir dist/engine

# Verify SHA-256 digests of every staged export template
cargo run --release -p xtask -- verify-templates --dir dist/engine/splax-0.7.2/templates
```

### Cargo Release Profiles (`Cargo.toml`)
- `release`: `opt-level = 3`, `lto = "thin"` — fast Studio/CLI/desktop iteration builds.
- `shipping`: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"` — minimal native/mobile player binaries.
- `wasm-shipping`: `opt-level = "z"`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"` — smallest WebGPU `.wasm` download size.

---

## 2. Game Project Packaging (`splax build`)

Game projects declare build presets in `export_presets.ron` (auto-initialized via Studio `Build & Export → Init export_presets.ron` or `splax build init`).

```powershell
# Pack project assets (`scenes/`, `scripts/`, `assets/`, `splax.project.ron`) into `game.spak`
splax project pack --out dist/game.spak

# Export ready-to-run builds for all 5 targets
splax build --target windows         # Standalone folder: <game>.exe + game.spak
splax build --target windows-single  # Self-contained single EXE (embedded .spak tail)
splax build --target web             # WebGPU WASM bundle: index.html + boot.js + luau_bridge.js + .wasm + game.spak
splax build --target android         # Gradle / GameActivity + Vulkan + Oboe project scaffold
splax build --target ios             # Xcode / UIKit + Metal + CoreAudio project scaffold
```

---

## 3. WebGPU Browser Deployment

`apps/player-web` (`splax-player-web`) compiles cleanly to `wasm32-unknown-unknown` with `wgpu/webgpu` and `engine-runtime/web-luau-sidecar` (zero `egui`, zero `engine-samples`, zero desktop IPC):

```powershell
# Verify WASM compilation
cargo check -p splax-player-web --target wasm32-unknown-unknown

# Local test server (serves exported WebGPU bundle)
# Any static HTTP server on localhost works; HTTPS is required on non-localhost origins for navigator.gpu!
python -m http.server 8080 --directory dist/web
```

### WebGPU & Splat-First Production Checklist
- **Shader & RenderGraph Contracts**: All engine WGSL shaders (including Deferred PBR with `64×64×2` GGX LTC LUT + `512×512×16` `LightTextureArray`, using `7/8` storage buffers and `13/16` sampled textures) and project `.rgraph.ron` / `.wgsl` passes (`splax doctor --strict` preflight validated) enforce `maxStorageBuffersPerShaderStage ≤ 8`, `maxSampledTexturesPerShaderStage ≤ 16`, workgroup size `<= 256`, 16-byte uniform alignment, `ParamBuf <= 16 KB` (`4 KB` warning), and mandatory upstream 3D texture bindings on post hooks (`ReplaceStylize` removed; native `StylizedHdrToPixel`, `PainterlyImpasto`, `GlyphAscii`, and `None` built into the engine).
- **Offline Splat Baking**: Convert heavy `ProceduralSdfComp`/`CsgGroupComp` scenes (`splax scene bake-splats --scene ... --out-dir ... --format spz --group-by tag`) or Luau `on_ready` generators (`splax asset bake-script --script ... --out ...spz`) into pre-baked compressed `.spz`/`.splat` assets prior to `splax pack` / `splax build`.
- **Prefabs & Scene Validation**: `splax doctor --strict` and `splax scene validate` validate `PrefabRefComp` URIs, catch ghost components / missing `res://` refs / NaN transforms, flag custom-pass scenes lacking 3DGS geometry, and flag scenes with `>500` unbaked SDF entities.
- **VFS-First External Assets**: `splaxpak` shipping archives bundle external `.glb`/`.ply`/`.vox` (including `VoxelRecipe::AssetRef` destructibles)/`.cvol`, shaders, and frames via `AssetByteSource`, loading without raw disk files.
- **Fonts**: Bundled `SmileySans-Oblique.woff2` lives under `templates/web_shell/fonts/` for zero external CDN dependency.
- **Audio, Video & Input**: Browser WebAudio unlocks on first user gesture; `VideoSourceComp::WebVideoElement` syncs `<video>` elements via `copyExternalImageToTexture` and marks `DynamicTexturePool` dirty (`mark_content_dirty`) to live-update mipmapped `LightTextureArray` for textured/video LTC Area Lights and Spot Gobo projections; Gamepad API and Touch Virtual Controls (`engine-input/src/touch.rs`) activate automatically.
- **Luau Sidecar**: Build `luau_vm.wasm` via `cargo run -p xtask -- build-luau-wasm` and place next to `luau_bridge.js` for full browser Luau `LuauWebRuntime` execution.

---

## 4. Mobile Portability (Android & iOS)

`apps/player-mobile` (`splax_player_mobile`) builds as `cdylib` (Android JNI / `GameActivity`) and `staticlib` (iOS Xcode / `UIKit`) using `wgpu` Vulkan / Metal, native Oboe / CoreAudio, and native vendored Luau (`mlua-native`). Templates under `templates/mobile/android/` and `templates/mobile/ios/` are instantiated automatically by `splax build --target android|ios`.

---

## 5. Production Security & Shipping Hardening

Configure shipping flags in `splax.project.ron`:
- `is_shipping` (`SplaxPakVfs`): Read-only `.spak` virtual filesystem prevents tampering with bundled scenes/scripts.
- `debug.allow_cheats_in_shipping = false`: Automatically locks cheat CVars and prevents unauthorized runtime debug overrides in shipping builds.
- `debug.log_to_file` & `debug.max_log_file_mb`: Controls rotating `user://logs/splax.jsonl` retention.
- **Zero-Editor Guarantee**: Automated gate test `workspace_engine_script_boundary_and_stub_sync_gate` verifies `splax-player`, `splax-player-web`, and `splax-player-mobile` never link `egui`, `engine-editor`, `engine-samples`, or `ureq`.
