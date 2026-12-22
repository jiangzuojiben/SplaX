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

# Android template with custom ABI list (default: arm64-v8a; include x86_64 for emulator testing)
cargo run --release -p xtask -- build-template --target android-arm64 --profile shipping --android-abis arm64-v8a --out-dir dist/templates

# iOS template with dual-slice XCFramework (physical arm64 + Apple Silicon Simulator, macOS host required)
cargo run --release -p xtask -- build-template --target ios-arm64 --profile shipping --include-ios-sim --out-dir dist/templates

# Assemble a complete redistributable Engine SDK (`dist/engine/`)
# Produces: bin/ (splax, splax-studio, splax-harness, splax-player), sdk/ (splax.d.luau, C-ABI headers), templates/ + SHA-256 manifests
cargo run --release -p xtask -- dist-engine --out-dir dist/engine

# Desktop-only fast SDK assembly (skips wasm-bindgen/wasm-opt step)
cargo run --release -p xtask -- dist-engine --skip-web --out-dir dist/engine

# Verify SHA-256 digests of every staged export template
cargo run --release -p xtask -- verify-templates --dir dist/engine/splax-0.7.8/templates
```

### Cargo Release Profiles (`Cargo.toml`)
- `release`: `opt-level = 3`, `lto = false`, `incremental = true`, `codegen-units = 64` — fast Studio/CLI/desktop iteration builds.
- `shipping`: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"` — minimal native/mobile player binaries.
- `wasm-shipping`: `opt-level = "z"`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"` — smallest WebGPU `.wasm` download size.

---

## 2. Game Project Packaging (`splax build`)

Game projects declare build presets in `export_presets.ron` (auto-initialized via Studio `Build & Export → Init export_presets.ron` or `splax build init`).

```powershell
# Pack project assets (`scenes/`, `scripts/`, `assets/`, `splax.project.ron`) into `game.spak`
splax project pack --out dist/game.spak

# Export ready-to-run builds for Desktop, Web, Social MiniTools/MiniGames, and Mobile
splax build --target windows            # Standalone folder: <game>.exe + game.splaxpak
splax build --target windows-single     # Self-contained single EXE (embedded .splaxpak tail)
splax build --target linux              # Standalone folder: <game> (+x) + game.splaxpak
splax build --target macos              # macOS .app bundle: <game>.app/Contents/{MacOS,Resources/game.splaxpak,Info.plist}
splax build --target web                # WebGPU WASM bundle: index.html + boot_config.js + boot.js + .wasm + game.splaxpak
splax build --target xhs-minitool       # Xiaohongshu Builder Hub offline `.zip` (SPXLITE + WebGL2 + AOT Luau JS + CSP audit)
splax build --target bilibili-minigame  # Bilibili Mini Game (`game.json` HighPerformance+ WebGL2 + `game.js` + `bl_adapter.js` + AOT Luau JS)
splax build --target bilibili-h5        # Bilibili Interactive H5 / Live Room WebGPU + `bili_live_bridge.js` + WebGL2 Lite fallback
splax build --target android            # Gradle / GameActivity (SplaXGameActivity) + Vulkan + Oboe + jniLibs
splax build --target ios                # XcodeGen (project.yml) + UIKit/Metal + AVAudioSession + XCFramework/.a
```

### Asset Culling (Tree-Shaking), Cooking & Multi-Pak Chunking (L1–L3)
`splax build` enables dependency-graph tree-shaking (`PackMode::ReachableFromRoots`) by default:
- **L1 Dependency Culling & Fast Packing**: Crawls roots (`splax.project.ron`, `startup_scene`, `entry_scenes`, `autoloads`, `cue_handlers`, `force_include_globs`) across scenes, prefabs, splat GStex sidecars, VFX, RenderGraphs/WGSL, audio, and Luau `require`/`res://` refs; strips unreferenced files, `scripts/editor/**`, `*.d.luau`, and non-target native `plugins/<os>-<arch>/**`; skips redundant Zlib on pre-compressed formats (`.png`/`.webp`/`.ogg`/`.spz`/`.spxg2`/`.woff2`); deduplicates identical SHA-256 payloads (zero format break); and caches cooked chunks under `.splax/cook_cache/`.
- **L2 Platform Texture Cooking & Optional Auto-Bake SDFs**: Web and Mobile presets cap packed PNG/JPEG textures to `max_texture_dim = Some(1024)` without modifying disk sources; passing `--auto-bake-splats` bakes unbaked `ProceduralSdfComp` scenes into compressed `.spz` purely inside the packed archive.
- **L3 Multi-Pak Chunking**: Pass `--chunk-by-scene` (or set `chunk_strategy: ByScene` in `export_presets.ron`) to promote shared assets into `game.splaxpak` and split exclusive non-startup scene assets into `chunks/chunk_<scene>.splaxpak` + `chunks.manifest.json`. `SplaxPakVfs::open` auto-mounts `preload: true` chunks and supports on-demand mounting via `mount_pak_file` / `mount_pak_bytes`.

```powershell
# Inspect dependency graph, culled assets, reference chains, dynamic-path warnings, and L3 chunks
splax --json pack analyze --target web --chunk-by-scene --top 20 --out pack_report.json

# Dry-run build report (writes no binaries or archives)
splax build --target web --dry-run --report build_report.json

# Build with L3 multi-pak chunks + in-memory SDF auto-baking (or fall back to full dir via --pack-mode all)
splax build --target web --chunk-by-scene --auto-bake-splats --report build_report.json
splax build --target windows --pack-mode all --no-cache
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

### Xiaohongshu MiniTool & Bilibili Web/MiniGame Publishing
Because Xiaohongshu Builder Hub enforces strict offline sandboxing (ZIP ≤ 10 MiB, recommended ≤ 2 MiB, zero inline `<script>`, zero `eval`/`new Function`, zero network `fetch`, WebGL/Canvas2D instead of WebGPU) and Bilibili Mini Game uses WebGL 2.0 (`androidHighPerformance+`/`iOSHighPerformance+`) with a DOM-less `bl` runtime, SplaX provides three dedicated social targets:

- **`splax build --target xhs-minitool`**: Bakes the startup scene into compact 20 B/splat `SPXL` v1 (`scene_data.js`), ahead-of-time transpiles project `.luau` scripts into strict-CSP static JS (`luau_aot_bundle.js`, zero `eval` / zero `new Function`), bundles the zero-dependency WebGL2/Canvas2D 3DGS player (`splax_lite_webgl.js`) + `window.xhs` Storage bridge (`xhs_bridge.js`), runs the built-in static compliance auditor, and emits `<Game>_xhs_minitool.zip` ready for Builder Hub upload.
- **`splax build --target bilibili-minigame`**: Emits `game.json` (with `androidHighPerformance+` / `iOSHighPerformance+`), `game.js`, `bl_adapter.js`, `scene_data.js`, `luau_aot_bundle.js`, and `README_DEPLOY.md` ready for `bili-sgame-cli serve` / `upload`.
- **`splax build --target bilibili-h5`**: Exports the full SplaX WebGPU bundle with external `boot_config.js` (zero inline script), `bili_live_bridge.js` (Bilibili Live Open Platform danmaku/gift WebSocket bridge + `?demo=1` local simulator), and automatic `SplaXLite` WebGL2 fallback when opened in WebViews without `navigator.gpu`.
- **Device-free sandbox testing**: `node tools/ci/verify_platforms_web.mjs --xhs <dir> --bili-mini <dir> --bili-h5 <dir>` verifies strict CSP (`connect-src 'none'`), Mock `window.xhs`, Mock `window.bl`, and WebGPU-less fallback rendering in headless Playwright Chromium.

---

## 4. Mobile Portability (Android & iOS)

`apps/player-mobile` (`splax_player_mobile`) builds as `cdylib` (Android `android_main` / `GameActivity` + Vulkan + Oboe `oboe-shared-stdcxx`) and `staticlib` / `XCFramework` (iOS `splax_ios_start` / `UIKit` + Metal + CoreAudio `AVAudioSession`) with native vendored Luau (`mlua-native`). Templates under `templates/mobile/android/` and `templates/mobile/ios/` are instantiated automatically by `splax build --target android|ios`.

### Local Windows Android Setup Helper
To build Android `.so` libraries and debug APKs locally on Windows:
```powershell
# Inspect environment / install Rust Android targets & cargo-ndk
.\tools\setup_android_windows.ps1 -InstallTools

# Compile arm64-v8a template (requires Android NDK r26+)
.\tools\setup_android_windows.ps1 -BuildTemplate -Abis "arm64-v8a"

# Export Gradle project and assemble app-debug.apk (requires JDK 17 + Gradle 8.7+)
.\tools\setup_android_windows.ps1 -BuildTemplate -BuildApk -Abis "arm64-v8a"
```

### iOS XcodeGen Build (macOS / CI)
```bash
splax build --target ios --out-dir dist/ios
cd dist/ios
xcodegen generate
xcodebuild -project <Game>.xcodeproj -scheme <Game> -sdk iphonesimulator CODE_SIGNING_ALLOWED=YES CODE_SIGN_IDENTITY=- ENABLE_DEBUG_DYLIB=NO build
```

---

## 5. Device-Free Multi-Platform CI & Verification

In **Actions → Multi-Platform Build & Verify → Run workflow**, choose one platform.
The default is `linux`. Other choices are `windows`, `webgpu`, `android`, `macos` and `ios`.
Manual runs for different platforms can run concurrently. Set `source_ref` to a commit SHA to test
that source with the workflow from the selected branch.

```bash
gh workflow run multiplatform-build-verify.yml -f platform=android
gh workflow run multiplatform-build-verify.yml -f platform=ios -f run_emulators=false
```

Android, iOS and WebGPU run their smoke checks by default. Clear `run_emulators` to skip
the emulator, simulator or browser job. Android then assembles an arm64 APK instead of
the x86_64 emulator APK. Desktop checks still run when their platform is selected.

Only pushing a stable release tag such as `v0.7.8` (numeric `vMAJOR.MINOR.PATCH`) runs all
six platforms and all smoke checks. Branch pushes and prerelease tags such as `v0.8.0-rc.1`
do not trigger this workflow. Pull requests use the separate PR checks workflow.

### Retry a smoke check

If the build passed, use **Re-run failed jobs** or `gh run rerun RUN_ID --failed` within
seven days. The smoke job downloads its `android-smoke-inputs`, `ios-smoke-inputs` or
`webgpu-smoke-inputs` archive from the same run. Each contains the APK, simulator app
or Web exports plus the matching verification scripts. A smoke retry skips compilation.
For changed code or expired inputs, start a new run for that platform.

### Platform checks and outputs

- **Windows (`windows-latest`)**: Builds `windows-x86_64` template and verifies both folder & single-EXE exports.
- **Linux** builds the x86_64 player and renders a 320×200 floating island with Lavapipe.
- **WebGPU** builds WASM and the Luau sidecar. Playwright uses SwiftShader for both the WebGPU device and Chromium compositor. The verifier waits for GPU completion and checks the scene image. Separate checks cover Xiaohongshu, Bilibili Mini Game and the Bilibili H5 fallback.
- **Android** builds the arm64-v8a template and a separate x86_64 debug APK. The API 34 AOSP emulator uses KVM and Lavapipe Vulkan. It must report readiness and five presented frames, remain alive and show the scene without an app ANR. The exported Gradle project uses Kotlin BOM 1.8.22 and GameActivity 4.4.0 to match the native glue in android-activity 0.6.1.
- **macOS and iOS** verify the .app layout and build a dual-slice XCFramework and simulator app. The simulator uses Metal with CPU sorting and direct draws because indirect execution is unavailable. This profile uses sky lighting, disables edge supersampling and substitutes pixel shading for impasto. Physical iOS builds keep the GPU-driven renderer. The simulator must report a presented frame and show the scene.
- **Unified templates** are published after all release checks pass in the `splax-templates-all` artifact. Extract it into `dist/`, run `(cd dist/templates && sha256sum -c ../SHA256SUMS.txt)`, then run `cargo run --release -p xtask -- verify-templates --dir dist/templates`.

The Android, iOS and WebGPU checks use `tools/ci/verify_scene.py` with Pillow 12.1 or later to check for the blank project's cyan hero and ground. Inspect the PNGs as well. These checks do not measure frame rate or validate safe areas on physical devices.

Before store submission, you can optionally upload CI-built APKs to Firebase Test Lab or signed iOS archives to TestFlight for physical-GPU sign-off.

---

## 6. Production Security & Shipping Hardening

Configure shipping flags in `splax.project.ron`:
- `is_shipping` (`SplaxPakVfs`): Read-only `.spak` virtual filesystem prevents tampering with bundled scenes/scripts.
- `debug.allow_cheats_in_shipping = false`: Automatically locks cheat CVars and prevents unauthorized runtime debug overrides in shipping builds.
- `debug.log_to_file` & `debug.max_log_file_mb`: Controls rotating `user://logs/splax.jsonl` retention.
- **Zero-Editor Guarantee**: Automated gate test `workspace_engine_script_boundary_and_stub_sync_gate` verifies `splax-player`, `splax-player-web`, and `splax-player-mobile` never link `egui`, `engine-editor`, `engine-samples`, or `ureq`.
