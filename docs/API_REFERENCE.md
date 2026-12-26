# SplaX Engine v0.7.13 接口参考文档 (API Reference)

> **适用版本**：SplaX Engine `v0.7.13`（涵盖 `v0.4.0`–`v0.7.13` 全部公开接口演进）
> **定位**：本文档面向游戏项目开发者、脚本作者、工具链开发者及 Coding Agent，汇总 SplaX Engine 当前版本的全部外部与跨层公开接口，所有签名、字段与限制均与引擎源码一一对应。
> **关联文档**：[ARCHITECTURE.md](./ARCHITECTURE.md) · [DUAL_VIEWPORT_RUNTIME_GUIDE.md](./DUAL_VIEWPORT_RUNTIME_GUIDE.md) · [I18N_GUIDE.md](./I18N_GUIDE.md) · [SCRIPTING_GUIDE.md](./SCRIPTING_GUIDE.md) · [CLI_AND_DEBUGGING.md](./CLI_AND_DEBUGGING.md) · [AGENT_MODELING_SKILL.md](./AGENT_MODELING_SKILL.md) · [BUILD_AND_PACKAGING.md](./BUILD_AND_PACKAGING.md)

---

## 目录

1. [概览与接口分层](#1-概览与接口分层)
2. [Luau 脚本 SDK (`ctx.*`)](#2-luau-脚本-sdk-ctx)
3. [声明式 RenderGraph (`.rgraph.ron`) 与渲染设置接口](#3-声明式-rendergraph-rgraphron-与渲染设置接口)
4. [ECS 场景 Schema v1 与 66 个注册组件](#4-ecs-场景-schema-v1-与-66-个注册组件)
5. [JSON-RPC 2.0 / OpenRPC 1.3.2 实时控制接口](#5-json-rpc-20--openrpc-132-实时控制接口)
6. [类型化命令与查询总线 (`engine-command`)](#6-类型化命令与查询总线-engine-command)
7. [`splax` CLI 与 `cargo xtask` 命令接口](#7-splax-cli-与-cargo-xtask-命令接口)
8. [原生 C-ABI 扩展接口](#8-原生-c-abi-扩展接口)
9. [Agentic 3D 建模管线、Stdio MCP Server 与三层记忆接口](#9-agentic-3d-建模管线stdio-mcp-server-与三层记忆接口)

---

## 1. 概览与接口分层

SplaX Engine 是一个围绕 **3D Gaussian Splatting (3DGS)**、**World-Space 3D Radiance Cascades 全局光照** 与 **正交风格化渲染管线** 构建的双模引擎（Studio 编辑器 + Player 运行时 + Headless CLI + Stdio MCP Server），对外暴露八大核心接口面：

| 接口层 | 目标使用者 | 载体 / 协议 | 权威源码位置 |
| --- | --- | --- | --- |
| **Luau 脚本 SDK** | 游戏逻辑、UI、粒子/着色控制、编辑器扩展 | 沙箱 Luau VM (`ctx.*` / 32 个命名空间) | [`scripts/types/splax.d.luau`](../scripts/types/splax.d.luau) |
| **声明式 RenderGraph & 渲染配置** | 后处理、风格化扩展、物理光照与 GI 调优 | `.rgraph.ron` / `RenderSettings` / WGSL | [`crates/engine-render-config/src/render_settings.rs`](../crates/engine-render-config/src/render_settings.rs) · [`render_ext.rs`](../crates/engine-render-config/src/render_ext.rs) |
| **ECS 场景 Schema v1** | 场景编辑、Prefab 复用、离线烘焙 | `.ron` / `.json` (`SceneDoc`, `PrefabBundle`, 66 组件) | [`crates/engine-ecs/src/registry.rs`](../crates/engine-ecs/src/registry.rs) · [`engine-scene/src/plugins.rs`](../crates/engine-scene/src/plugins.rs) |
| **JSON-RPC 2.0 / OpenRPC 1.3.2** | 编辑器外挂、独立 Harness、Coding Agent | `http://127.0.0.1:<port>/rpc` + Bearer Token (111 方法) | [`crates/engine-runtime/src/rpc.rs`](../crates/engine-runtime/src/rpc.rs) |
| **命令与查询总线** | Studio UI、CLI、PTC、Replay 共享语义层 | `EngineCommand` / `EngineQuery` / `ToolRegistry` (Serde JSON) | [`crates/engine-command/src/command.rs`](../crates/engine-command/src/command.rs) · [`tool_registry.rs`](../crates/engine-command/src/tool_registry.rs) |
| **双模 CLI & 构建编排** | CI/CD、离线资产烘焙、发布打包 | `splax` (57 个子命令) + `cargo xtask` (4 个子命令) | [`apps/cli/src/main.rs`](../apps/cli/src/main.rs) · [`agent_cmds.rs`](../apps/cli/src/agent_cmds.rs) |
| **Stdio MCP、Luau PTC & 独立 Agent Harness** | 外部 LLM/VLM Agent、Unreal-Canvas 2D 工作流与人机协同 | `splax mcp serve` (33 工具 + 7 资源) · `splax-harness` · `.splax/runs/`、`.splax/workflows/` & `.splax/memory/light_rigs/` | [`apps/cli/src/mcp_server.rs`](../apps/cli/src/mcp_server.rs) · [`apps/harness/`](../apps/harness/src/main.rs) · [`crates/engine-pipeline/`](../crates/engine-pipeline/src/lib.rs) |
| **原生 C-ABI 扩展** | 第三方中间件（Wwise、Netcode、SDK 扩展） | C99 头文件 + 动态库 (`.dll`/`.so`/`.dylib`) | [`native/plugin_capi/splax_plugin_capi.h`](../native/plugin_capi/splax_plugin_capi.h) |

> [!NOTE]
> **v0.4.0 → v0.7.13 主要接口演进速览**：
> - **全局光照与阴影**：以 **World-Space 3D Radiance Cascades + 4 级 Surfel Clipmap 全场景远景 GI** 替代旧版 2.5D SSRC / SSGI（`GiTier::WorldRcVctSsr`、`DebugView::WorldRc`、`RenderShowFlags.world_rc`）；以确定性 **Voxel Cone AO (VCAO)** 与 **Soft Vogel PCF / PCSS + 方向光 Cookie** 替代 Contact Shadow & Bitmask GTAO，并支持阴影动静分离缓存。
> - **GPU-Driven 3DGS 与超分/景深**：新增 O(W×H) 5×5 屏幕空间联合双边法线滤波（v0.7.2 移除旧版 `ObjectEwa` 成为唯一默认法线滤波）、`EdgeSupersampleMode`（边缘 2×2 超采样）、`UpscalerMode`（TAA / FSR 1.0 / FSR 2）、`DepthOfFieldSettings`（物理薄透镜 + 移轴）、`VolumetricFogSettings.start_distance`、`sh_max_degree`/`sh_strength`（SH 1-3 阶球谐）以及 254 色 `32³` Oklab Shortlist LUT 调色板。
> - **多材质、程序化建模与流式容器**：新增 `MaterialPaletteComp`（单实体最高 2048 槽 PBR 材质）、4 个程序化建模组件（`VegetationComp` / `GeoFormComp` / `ArchBuildComp` / `CableAndClothComp`）；升级 `MAX_IMPORT_SPLATS = 10_000_000`、**SPXG v1 / v2**（分层粗到细流式块）容器、DDS 纹理烘焙及 `engine.render_stats` GPU 硬件时间戳剖析。
> - **v0.6.1 增量更新**：新增 `StylizationPipelineMode::None` 原始 HDR PBR 直通与双轨抗锯齿/双边光照升采样、Studio 风格/环境/后处理/世界设置面板重组与视口 `Cam` 菜单、3DGS 法线朝向与脏网格修复及离线 VFS 诊断、**Painterly 3.0**（`Oil`/`Impasto`/`Watercolor` 媒介、ETF 结构张量滤波与 3 层 3D 锚定笔触播种）以及 **Destructible Voxels 2.0**（255 槽 `VoxelPalette`、SPXV LZ4 稀疏砖块压缩、外部 `.vox` `AssetRef` 热重载与 `ctx.destruct.probe_material_info()`）。
> - **v0.6.2 增量更新**：
>   - **统一 Agent-Native Harness、L2.5 沙箱 Luau PTC 与独立 `splax-harness` 桌面端**：SSOT `ToolRegistry`（v0.6.2 初版引入，v0.6.3 扩至 29 个 MCP 工具 + 6 个 MCP 资源）、`ValidationMode::Strict` + `AgentDiagnostic`（`did_you_mean` / `minimal_example`）、RFC-7396 原子 `merge_components` 补丁、L2.5 沙箱 Luau Authoring PTC（`splax ptc run` / `engine.ptc_run` / `splax_ptc_luau`）、可扩展 2D 画布工作流引擎（`splax workflow` / `engine.harness_workflow` / `splax_workflow_*`）与与 Studio 解耦的独立 **`splax-harness`** 桌面端（Unreal-Canvas 风格 2D 节点画布 + Live Monitor + 紧急 `ReadOnly` 冻结 + `#EntityId` 深链聚焦）。
>   - **Niagara 风格模块化 VFX 2.0 与零拷贝 GPU Compute VFX**：新增 `VfxSystemAsset`（`System → Emitter[] → Spawn/Init/Update/Renderer`）、双轨 `SimTarget::{Cpu, GpuCompute}`（`GpuVfxSim` 4/8 Storage Buffers 零拷贝直写 `live_splats_buf` 与 `motion_delta_buf`）、`prewarm_time`、`BoxWrapVolume` 无缝循环、每粒子 3D 拖尾（`ParticleTrailRenderer`）及 `VfxEmitterComp` 的 `preview_in_edit` / `user_params` / `sim_target_override`。
>   - **GPU 语义多模微动、逐对象自定义法线贴图与纯 Splat 管线净化**：新增 `SemanticMotionComp`（16 槽 / 7 种物理微动原语 `GpuSemanticMotion`，写入精确 `gbuf_velocity` 运动矢量并保持 `SplatGpu` 严格 64 字节）、`CustomNormalMapComp`（`ObjectSpace`/`TangentSpace` + `PlanarCamera`/`BoxPlanar`/`Triplanar` 投影、`depth-to-splat --normal-map --semantic-mask`）、`diorama_micro_motion_lab` 实验室场景，并移除旧版三角面 `TexturedSurfaceComp` 以贯彻纯粹 3DGS 管线。
> - **v0.6.3 增量更新**：
>   - **Punctual Light 全链路性能优化 & 生产级 LTC 面光源**：`MAX_LOCAL_LIGHTS` 扩至 `1024`、`MAX_AREA_LIGHTS = 128`、`MAX_LOCAL_SHADOW_SLOTS = 96`；解耦 CSM 与动态 `BuddyShadowAtlas`（512/256/128 分级滞回缓存 + 点光视锥单面剔除 + 局部透视 Shadow Cluster LOD）；`16×9×24` 两级共享内存 Tile Froxel 剔除与逐像素 `SurfaceViewCache` 提升；完整支持 `Rect`（含 Barn Doors）/ `Disk` / `Tube` 解析 LTC 与 Atlas PCSS + Surfel Voxel Cone 双轨软阴影。
>   - **演播厅级光照升级（纹理/视频面光源、可见发光体与 Spot Gobo）**：新增 `512×512×16` 线性空间 10 级 GPU Mipmap `LightTextureArray`、`RectLightComp` 扩展 `texture_uri` / `texture_uv_scale` / `visible_to_camera` / `camera_visibility_scale` / `softbox_vignette`（支持同实体 `VideoSourceComp` 自动联动、流式 `ffmpeg` 管道、UI RTT、虚拟相机与 Web `<video>` 实时更新）、`area_light_vis_pass` 直接可见发光面渲染、`SpotLightComp` 新增 `cookie_uri` / `cookie_rotation_deg`（表面与体积雾同步投射）及非方形面光阴影视锥宽高比自适应，并集成 Film+Game 电影级布光工作流与 Lookdev QC 门禁。
>   - **Film + Game 电影级分层打光工作流、`LightingAuthor` 几何防线与 Lookdev QC**：新增 `CapabilityScope::LightingAuthor`（在 `CommandBus` 与 `EngineStatePtcHost` 沙箱 Luau PTC 中双重保护几何体，仅放行 5 类光源、`splax_lookdev_probe` 标定球、`RenderSettings`、`Camera` 与检查点）；`ToolRegistry` 扩至 **29 个 MCP 工具 + 6 个 MCP 资源**（新增 `splax_lighting_audit`、`splax_lighting_lookdev_rig`、`splax_lighting_rig_preset`、`splax_render_debug_sheet` 与 `splax://skill/lighting`），OpenRPC 扩至 **105** 个方法，CLI 扩至 **56** 个子命令（`splax lighting lookdev-rig|audit|rig`）；内置 6 阶段 `lighting_cinematic` 工作流、风格无关 `LightingQcReport`（`evaluate_lighting_qc`）及跨镜头复用的 `MasterLightRigPreset`（`.splax/memory/light_rigs/<id>.lightrig.json`）。
> - **v0.6.4 补丁更新**：
>   - **确定性离线音频录制（`--audio-wav`）修复**：`AudioDriver` 新增 `pause()`（`CpalAudioDriver` 原子静音门控 + `mixer.lock()` 同步屏障）与 `AudioEngine::begin_offline_capture()` / `end_offline_capture()` 作用域管理，在 `record_clip_deterministic`（`engine.render_record_clip`）与 `render_sequence_offline`（`splax seq render`）期间暂停实时声卡回调并禁止非硬件驱动在 `tick_frame` 中重复步进，彻底消除 `--attach auto` 下的 ~2.35× 音频加速、非硬件模式 2.0× 双重混音及 24 Hz 帧边界断层，同时采用累计采样点计数消除非整数帧率/采样率漂移。
>   - **无头 CLI 录屏与调试图集路由修复**：修复 `apps/cli` 离线路由守卫导致的 `splax render record clip --scene ...` 与 `splax render debug-sheet` panic；新增 `EngineHost::new_with_project_and_audio_mode`，无头 CLI 录制与序列渲染默认使用确定性 `48,000 Hz` `AudioDriverMode::Null` 驱动并自动解析场景所属工程上下文。
> - **v0.7.0 大版本更新（动态可重光照实时渲染 PBR Splat 管线 P0–P2 + 水体/大世界地形 + Graphics Settings 面板）**：
>   - **P0 物理着色与材质底座**：逐 Splat 8-bit 连续 PBR 侧带（`pbr_sideband_eval.wgsl`）、12+12-bit 八面体法线（`--oct12-normals`）、纹理梯度各向异性烘焙与 Toksvig LOD 粗糙度膨胀、`GeometricNormal` / `ShadingNormal` 分离（`split_shading_normal`）、Kaplanyan 屏幕空间高光抗锯齿（`specular_aa_strength`）与 HDRI Octahedral PMREM IBL（`env_pmrem_gen.wgsl`）。
>   - **P1 2DGS Visibility Buffer 与 GStex 纹理化 Splat**：实现精确 2DGS 射线-切平面求交 + 单 Pass 4B/px `R32Uint` Visibility Buffer + 零 Overdraw 7-MRT Resolve（v0.7.2 移除旧版 `LegacyEarlyZ` 成为唯一统一光栅管线）、**GStex** 逐 Splat 切平面 UV 偏导与 Mipmap Albedo/Normal/ORM 2D 纹理阵列（SPXG v2 全量/流式 + CLI `--bake-gstex` / `--gstex-dim`）。
>   - **P2 光泽光追反射、动态增量 BVH、ReSTIR DI 与 32B 静态压缩**：新增共享 Cluster-BVH 半分辨率 1-spp GGX VNDF 光泽光追反射（`rt_glossy_trace.wgsl` / `rt_glossy_denoise.wgsl` 虚拟反射点时序 + 2-Pass À-Trous + 4 层高光合成）、动态 Cluster $O(D \log N)$ 增量 TLAS Refit 与脏叶 GPU 微树调度、MegaLights **ReSTIR DI** 时空水塘复用（`megalights_restir_reuse.wgsl`，Temporal `M ≤ 20` + 1-Pass 4 邻域无偏 MIS）以及 32 字节静态紧凑 Splat 投影（`SplatCompact32B` / `project_splats_compact32.wgsl`）。
>   - **Splat 原生水体与大世界分区地形**：集成 `engine-water`（3 级海洋 FFT、MPM 瀑布、湿润岸线与水下折射/苛性效果）与 `STERR1` World Partition 分块地形及 DirtyRect Clipmap。
>   - **平台预设策略与 Studio `Graphics Settings` 面板**：桌面写实预设默认开启 `rt_glossy_reflections = true`（`rt_glossy_max_roughness = 0.38`）与 `restir_di_enabled = true`；风格化 / WebGPU / 移动端预设与运行时护栏自动保持 `rt_glossy_reflections = false`（走免费 Hi-Z SSR + VCT + HDRI PMREM）与 `use_compact_32b_static = false`；Studio 新增可停靠 **`Graphics Settings`** 面板（`EditorTab::GraphicsSettings`）。
> - **v0.7.1 补丁更新**：
>   - **Play 模式动态刚体碎块（`DebrisIsland`）`VoxelPalette` 色彩与材质同步修复**：`EngineHost` 新增 `play_baked_materials` 运行时烘焙材质基线追踪（覆盖 `enter_play`、`rebuild_play_gpu_world`、非 MPM 重建、`apply_play_terrain_crater_inner` 与 `transition_play_scene`），修复 `play_material_override` 将 Play 态动态生成实体（`DebrisIsland`、`spawn_entity`、`spawn_prefab` 等）误判为覆写并强制置位 `INSTANCE_FLAG_TINT_OVERRIDE`、导致爆破碎块在触发 `ctx.world.spawn_entity` / `ctx.volume.spawn_smoke` / `set_transform` + `set_light` / Sequencer 同步后退化为纯灰白 `RGB(220, 214, 204)` 的问题；同时区分颜色变更与仅透明度/元数据变更，避免误覆写多色调色板，在 MPM Play 同步中完整保留 `GpuInstance` 不可变特性位（Volumetric / CrispNormals / NoShadow / Oct12 / PbrSideband），并使脱落 `DebrisIsland` 继承父实体 `PixelMaterialComp`（强制 `tint_override = false`）以保持 PBR 粗糙度与风格化属性一致。
> - **v0.7.2 补丁更新**：
>   - **彻底清理 Legacy 渲染路径并统一至 2DGS Visibility Buffer + Screen Bilateral 单一管线**：完全移除旧版 2-Pass Early-Z / 直接 7-MRT 光栅器（`SplatRasterMode::LegacyEarlyZ`、`splat_depth_prepass.wgsl`、`splat_raster.wgsl`）与旧版 O(N) Object-Space EWA 法线滤波（`NormalFilterMode::ObjectEwa`、`splat_normal_ewa_accum.wgsl`、`splat_normal_ewa_resolve.wgsl`），净删 2,400+ 行冗余着色器与管线代码；为 `splat_vis_pass.wgsl` 补齐细长高斯解析单元覆盖率（`eval_elongated_gaussian_cell_cov`）；清理 `Graphics Settings` 与 `World Settings` 过时切换项；旧 `.ron`/`.json` 场景中遗留的 `raster_mode` / `normal_filter_mode` 字段反序列化时保持 100% 静默兼容。
> - **v0.7.3 补丁更新**：
>   - **Painterly 3.0 日漫赛璐璐手绘笔触（`PainterlyMedium::AnimeCel`）**：在既有 3DGS 原生 Painterly 3.0 笔触管线下新增 `AnimeCel` 媒介与 `Anime Cel` 一键预设（支持 `painterly_anime_cel` / `anime_cel` / `anime` / `manga`）；扩展 `PainterlyUniform` 至 368 字节，新增 5 个向后兼容参数（`anime_cel_steps`、`anime_cel_softness`、`anime_rim_strength`、`anime_shadow_hatch`、`anime_shadow_tint_srgb`）；实现感知对数赛璐璐底涂与冷紫暗部色偏、非对称尖头马克笔 SDF 笔触、硬边逆光轮廓光带、屏幕稳定 45° 暗部轻排线及光影感知压感融色 G 笔勾线（色トレス），并全链路接入 Studio `Style` 面板、CommandBus、`r.style_preset` CVar 与 CLI `--style-preset`。
>   - **Cluster-BVH RT 方向光阴影参数闭环与时域稳定性加固**：扩容 `RtShadowUniform` 至 112 字节透传 `shadow_bias`（`t_min`）与 `shadow_alpha_cutoff`，完善 `DirectionalLightComp` 对 `RenderSettings.lighting` 偏移与半影参数的覆写优先级及 `pcss_light_size == 0.0` 确定性硬射线退化；升级 `rt_shadow_trace.wgsl` 与 `rt_shadow_denoise.wgsl`（5×5 空间矩、TAA/FSR2 抖动邻域保护、低掠射角粗采样平板防自阴影穿帮与缓慢旋转太阳抗拖影），同步更新 Studio `Environment` / `DirectionalLight` 检查器 UI 并补充 2 项对抗级 GPU 回归测试。
> - **v0.7.4 补丁更新（全平台部署 + 小红书/B站 Web 发布 + L1–L3 资源打包剔除与分包）**：
>   - **桌面/WebGPU/移动端全平台部署与无真机 CI 闭环**：补全 `engine-vfs` 跨平台 `user://` 路径与 macOS `.app/Contents/Resources/game.splaxpak` 发现、`engine-gpu` 适配器限额安全钳位与软件回退、`engine-audio` Android `oboe-shared-stdcxx`、`apps/player-mobile` Android `android_main` (`SplaXGameActivity` + NDK `AssetManager` + `libc++_shared.so`) 与 iOS `AVAudioSession` + XcodeGen (`project.yml.tmpl`)；新增 `cargo xtask` `--rust-target` / `--android-abis` / `--include-ios-sim`（双架构 `XCFramework`）与纯 Rust `build-luau-wasm`，配套 Windows 本地 Android 辅助脚本及 `.github/workflows/multiplatform-build-verify.yml`（手动选择单个平台，推送 `v主版本.次版本.补丁号` 正式标签时运行全部 6 个平台及模拟器/Playwright 验证）。
>   - **小红书 Builder Hub 小工具与 B站小游戏/互动 H5 发布 + 编译期 Luau → 静态 JS AOT 转译**：新增 `--target xhs-minitool`、`--target bilibili-minigame`、`--target bilibili-h5` 与 Studio 一键导出入口；实现编译期 Luau → 严格模式静态 JS AOT 转译器（`engine-script::aot_js`，零 `eval` / 零 `new Function`）、20 B/splat `SPXL` v1 离线烘焙器（`scene_data.js`）、零依赖纯 JS WebGL2/Canvas2D 渲染壳（`splax_lite_webgl.js`，同时作为 WebGPU 缺失时的自动降级）、小红书离线合规审计与 ZIP 打包器（≤10 MiB / 零内联脚本 / 零网络请求）以及无头沙箱回归脚本 `tools/ci/verify_platforms_web.mjs`。
>   - **L1–L3 资源打包剔除（Tree-Shaking）、平台烘焙与多包 Chunking**：`splax build` 默认启用可达依赖图裁剪（`PackMode::ReachableFromRoots`，支持 `--pack-mode all` 回退），自动剔除未引用资产、编辑器脚本与跨平台原生插件，并在小红书/B站 AOT 转译前裁剪不可达 Luau 模块；`SPLXPAK2` 新增 SHA-256 零格式破坏去重、预压缩格式 Zlib 绕过、内容哈希增量烘焙缓存（`.splax/cook_cache/`）、Web/移动端纹理尺寸上限降采（默认 `1024`）及 `--auto-bake-splats` 内存 SDF 烘焙；新增 `--chunk-by-scene` 多包分片（`game.splaxpak` 共享底座 + `chunks/chunk_<scene>.splaxpak` + `chunks.manifest.json`）与 `SplaxPakVfs` 运行时多包挂载，配套 `splax pack analyze`、`splax build --dry-run` 与 `--report`。
> - **v0.7.5 补丁更新（Option 2B Splat-Native 大尺度 GI + Painterly 4.0 + Chemistry Lab Luau 交互）**：
>   - **Option 2B Splat-Native 大尺度 GI 管线（彻底退役 `25.71 MiB` `surfel_vol`）**：
>     - *Phase 0 大世界止血*：新增 `INSTANCE_FLAG_NO_GI` 与天穹/远景装饰物包围盒隔离（根治天穹自转导致的每帧 GI 重置）、平滑前景相机锚点与全管线 ~25 个 Shader 清理 `900.0 / 1000.0` 深度哨兵（支持 `far = 1600 m+`）。
>     - *Phase 1 KD-Split + `BucketSurfel8B`*：`chunk_lod.rs` 新烘焙与旧 `.spxg2` 加载流式均支持最长轴中位 **KD-Split (`C2_KdSplit_256`)**（平均叶重叠降 `~3×`，`rt_dir_shadow` 提速 `~1.7–1.9×`）；`shadow_bvh_build.wgsl` 升级 2D 派发与各向同性 Morton 并在 `10.75 KB ≤ 16 KB` WebGPU LDS 内预烘焙 8B **`BucketSurfel8B`** 卡片（完整支持 `PER_SPLAT_MAT` 多材质自发光），同时解耦 `NO_SHADOW` 与 `NO_GI`。
>     - *Phase 2 Tier 0 确定性 2DGS SSILVB*：新增 `ssilvb_contact.wgsl`（置于 `deferred_pbr_pass` 之后复用 `direct_hdr`），提供像素级接触遮挡与 `< 1.2 m` 近场色溢，严格通过 White Furnace 能量守恒、`0.15 m` 薄墙隔绝与风格化零闪烁验证（`final_temporal_mae_255 < 0.1`）。
>     - *Phase 3 & 4 Tier 1/2 4 级稀疏滚动 Clipmap World RC + 下游迁移*：65,536 持久探针池 + 2 级 LRU 环形滚动 + Chebyshev 深度矩 + 零 `raw_splats` `BucketSurfel8B` 探针离散光追（`C0–C1 surf8` + `C2–C3/Far Field mac64`）与 `wrc_clipmap_sh` 3D 图集；`vol_splat_shade` 将 14 槽 `vol_shadow_slots` 迁入 Uniform 释放 SB 给 `bvh_nodes`，`volfog_inject`、`volume_raymarch`、`rt_glossy_trace` 全量迁移至 `wrc_clipmap_sh` / `sub_surfel_cards`，彻底删除 `surfel_gi.wgsl`、`common/surfel_clipmap.wgsl`、`hybrid_ao.wgsl`，`gi_ssr_composite` 纹理槽降至 **`14/16 Tex`**。
>   - **Painterly 4.0 多媒介 3DGS 笔触引擎**：新增零资产程序化 `brush_atlas`（`128×128×32`, 5 mips）与周期 `paper_atlas`（`256×256×4`, 5 mips），将 `painterly_{bg,splat,resolve}` 拆分为 4 条 WebGPU-Core 媒介专用管线（`Oil`/`Impasto`/`Watercolor`/`AnimeCel`），`PainterlyUniform` 扩至 `384 B` 并前置到 FullRes FFT Bloom 之前。
>   - **Chemistry & Destruct Lab 交互升级**：新增 `chemistry_destruct_lab` 交互式 Luau 行为脚本与 `out.wind_actions` 接入。
> - **v0.7.6 补丁更新（41-Crate 解耦升级 + 双视口 RunTime + 独立 L1 `engine-contact` + DQS 程序化骨骼 + 双语 i18n + 关卡白盒工具集 + 加固 Web Luau 沙箱）**：
>   - **架构解耦与边界门禁**：拆分 L0.5 `engine-render-config` 与独立零 ECS L1 `engine-contact`（工作区扩至 41 成员）；`workspace_engine_script_boundary_and_stub_sync_gate` 升级至全 41 成员 `cargo tree --target all` + 4 个 Player 发行目标依赖闭包检查 + `cargo metadata` i18n 门禁 + 强制 `luau_bridge.js` ES 语法与行为单测门禁。
>   - **3DGS 资产、空间查询与骨骼/接触系统**：新增 SketchUp `.skp` 白盒编解码与导入管线（`engine-assets`）；新增大尺度自适应相机裁剪平面与 `CommandBus::document_revision`；新增子树 AABB / 排除列表射线与 `0.005 m` 精细自适应 SDF 烘焙；升级 `engine-anim` 三阶段程序化姿态管线与 224B `SkinBonePairGpu` DQS/LBS 蒙皮（输出渲染提交态 `motion_delta`）；新增 `ctx.contact.*` 跨端接触矩阵 API（`BRIDGE_FEAT_CONTACT = 1 << 21`，Play/Stop 确定性回滚默认接触层）。
>   - **双视口 RunTime 与解耦第三人称 3C**：实现 `Device → World → Viewport` 三层多视口架构与 Studio 独立 `RunTime` 窗口（`editor_camera` / `play_camera` 严格分离，见 [DUAL_VIEWPORT_RUNTIME_GUIDE.md](./DUAL_VIEWPORT_RUNTIME_GUIDE.md)）；移除旧内置 `SpringArmConfig`，通过 `CameraBodyMode::External` + `ctx.camera.set_virtual_pose` / `set_move_basis_yaw` + 高刷自由鼠标环视（`set_cursor_locked` / `arm_cursor_capture_on_next_click`）+ 多射线 `ctx.world.probe_spring_arm` + `on_late_frame` 实现纯 Luau 第三人称相机，配套可停靠 `Character 3C Tuner` 面板与共享工程 3C 预设配置。
>   - **全量双语 UI 与关卡白盒工作台**：落地 L0/L4 表驱动 `zh_cn`（默认）/ `en_us` 双语 UI（5 模块 3,756 对称键，覆盖 `splax-studio`、`engine-editor` 与独立 `splax-harness`，含 CJK 字体回退与 `syn 2` AST 门禁，见 [I18N_GUIDE.md](./I18N_GUIDE.md)）；新增极简启动闪屏与发行版控制台隐藏、19 个关卡矢量图标与 `.splax/layouts/*.ron` 命名布局管理、多场景 `Scene List` 与防未保存丢失守卫、可折叠 `Place Actors`（含 11 个参数化白盒模板）、视口关卡工具轨 + `Shift+WASD` 漫游 + RayStamp 笔刷放置、以及运行时 `GM Console` 与模块化 Gizmos/Handles。
>   - **Web Luau 沙箱与 `splaxpak` 加固**：修复 `luau_bridge.js` 全链路沙箱边界（二阶段原子持久事务与失败回滚、共享 Upvalue Cell 引用计数守恒、字符串与桥表按对象实付临时额度溯源、替换边感知的 256 节点 Bacon-Rajan 局部环试删、规范 `1..n` 数组下标同步及 JS 保留字转义），同步补全 RON 注释/原始字符串解析与 `shipping_overrides.hot_reload` 双向打包支持。
> - **[v0.7.7 补丁](CHANGELOG.md)** 更新了原生粒子爆发、角色移动和角色状态的类型声明，兼容旧简写，并修复了 Play 模式下非 MPM 池重建导致动态 Splat 消失的问题。
> - **[v0.7.8 补丁](CHANGELOG.md)** 修复 Android 导出和启动、iOS 模拟器 Metal 绘制及浏览器 WebGPU 兼容问题。
> - **[v0.7.9 补丁](CHANGELOG.md)** 新增近场 Surface Cache（`SC0`/`SC1`）、SH À-Trous 滤波、Emissive MIS、跨平台 GI 质量档位与基于持久 `stable_id` 的空间分级 GI 失效/收敛自门控（根治连续调光闪烁与关灯残影）；升级 16-bin SAH TLAS 与方差自适应阴影射线数；修复共面可见性深度打破与 GStex 接缝法线预滤波；将 Studio 主视口页签正式统一命名为 `Scene` 与 `Game`。
> - **[v0.7.10 补丁](CHANGELOG.md)** 实现角色与静态场景的 GI 分层机制：新增 `INSTANCE_FLAG_DYNAMIC_SURFACE`（bit 14），非自发光蒙皮角色在 `exclude_from_gi: None` 时自动归类为 GI `ReceiverOnly`（保留清晰直接阴影，自发光与显式 `Some(false)` 维持 Caster）；引入实例级无锁动态脏版本、结构化 `BvhPrepareResult` 与 O(M) 解耦自发光签名 `compute_emissive_gi_signature`，彻底消除骨骼微动触发的全场景 `Global Shock`；`cs_sc_alloc_visible` 跳过动态/角色像素持久化 Surface Cache 分配并由 `cs_wrc_reconstruct` 统一走 3D World RC + SSIL 重建；`rt_shadow_denoise.wgsl` 升级像素级局部动态门控以消除静止地面阴影抖动。
> - **[v0.7.11 补丁](CHANGELOG.md)** 回退移除近场 Surface Cache、SH À-Trous 重建与空间 `gi_invalidation` 路径，回归纯 4 级稀疏滚动 World 3D RC Clipmap GI（确定性 32-ray Fibonacci 半球积分 + 死区迟滞锁 + 移除平滑调光历史硬复位）；完整保留非自发光蒙皮角色默认 `NO_GI` 静态冻结、每实例 `BvhPrepareResult` 增量 refit 与逐像素直接阴影降噪门控，以及 SAH TLAS、自适应阴影 SPP 与 `Scene`/`Game` 标签页；移除 4 个 Surface Cache 专属 `LightingSettings` 字段（旧 RON/JSON 场景静默兼容）与 6 个 GI 诊断调试视图（`DebugView::ALL` 为 50 项，保留 `ShadowAdaptiveSpp = 56`）。
> - **[v0.7.12 补丁](CHANGELOG.md)** 修复 GPU 地形 Clipmap（`terrain_clipmap.wgsl`）与水面采样地形（`water_splats.wgsl`）的半纹素顶点 UV 对齐、基于步长/密度的 Mip 选择与离散 Biome 零插值读取，升级 `terrain_field_mip.wgsl` 为支持奇数尺寸的面积守恒 3-tap 多相降采样（新增 5 项 GPU 回归测试），并修复 `project_splats_clustered.wgsl` 在浏览器 WebGPU（Chromium Tint）下 `select()` 比较表达式被误解析为模板列表的语法问题。
> - **[v0.7.13 补丁](CHANGELOG.md)** 落地 InstantGS 启发渲染与离线重建优化：将 `ProjectedSplat` 压缩至 `64 B`（`f16x2` 协方差/颜色/法线压缩）、升级播放器透明排序为全量 16 位径向深度 + 32 位 ID 两趟 KV 排序（过 65,536 零精度跌落，四趟排序同步补齐大容量 `vals_b`）、引入 MXINT8 分块 SH1–3 量化与证据引导裁剪、新增纯 Rust/WebGPU L2 可微 3DGS 优化器 `engine-fit`（动态前缀和配对列表 + 无限长度分段光栅 + IEEE-754 `f32` CAS 梯度归约 + 精确协方差-位置 Jacobian + 两圈 `20×20` 3×3 D-SSIM + 按比例 Fisher 裁剪与 3×3×3 局部探针分裂，严格排除在三端播放器之外）、新增 `splax asset reconstruct` 并修复 `scene build-hlod --scene` Clap 冲突、增量缓存命中防重写、Oct12 法线保留、共面深度决胜（0..1023 ULP 雪崩哈希）及 RGB-D 子点运动掩码采样。
> - **近期主线增强（GPU Cluster-Tree LOD / HLOD、逐材质 `AlphaMode` 与电影级 DI 调色工作流）**：
>   - **多级 GPU Cluster-Tree LOD、实例剔除与场景 HLOD 管线**：新增 SPXG v2 分层 LOD 烘焙与矩匹配降采（保留协方差能量与 PBR 侧带）、GPU 实例剔除（`instance_cull.wgsl`）、间接 Cluster-Tree Cut 剔除/分发（`cluster_cull_indirect*.wgsl`）、`LodGroupComp` / `HlodMemberComp` ECS 组件（注册组件扩至 **66** 个）、`LodSettings`、`DebugView::{LodLevel, HlodClusters}`（调试视图扩至 **49** 个）、离线增量场景 HLOD 烘焙命令 `splax scene build-hlod`、`engine.render_stats` `gpu_pool` 显存明细与 `ctx.render.{set_lod_bias, set_forced_lod, set_hlod_enabled}`。
>   - **确定性逐材质 `AlphaMode` 与统一径向排序半透明**：`MaterialComp` 新增 `alpha_mode`（`Auto` / `Opaque` / `Mask` / `BayerDither` / `Translucent`）与 `alpha_cutoff`，移除旧版全局 `stochastic_alpha` / `bayer_alpha_dither` / `VolSplatBlendMode` 与 `vol_splat_stochastic.wgsl`；`splax asset convert` 新增 `--material-weight`、`--coverage-floor`、`--blend-cutoff`。
>   - **电影级 DI 调色工作流与 MCP/OpenRPC 扩展**：新增 7 阶段 `color_grading_di` 工作流、`splax color scopes|audit|lut|look` 子命令（CLI 扩至 **57** 个）、4 个调色 MCP 工具 + `splax://skill/color-grading`（MCP 扩至 **33 工具 + 7 资源**）及 4 个调色 OpenRPC 方法 + 2 个接触矩阵 OpenRPC 方法（OpenRPC 扩至 **111** 个）。

---

## 2. Luau 脚本 SDK (`ctx.*`)

可通过 `splax script types` 在项目中生成/刷新 `.splax/types/splax.d.luau` 与 `.luaurc`，为 Luau LSP 提供精确类型补全。

### 2.1 基础类型与核心结构体

```luau
export type Vec2 = { number }
export type Vec3 = { number }
export type ColorRgb = { number }
export type ColorRgba = { number }
export type EntityId = number
export type PlayingId = number
export type TimerId = number
export type BusHandle = number

export type TransformTable = {
    pos: Vec3?,
    rot_deg: Vec3?,
    scale: Vec3?,
}

export type RaycastHit = {
    entity: EntityId?,
    pos: Vec3,
    normal: Vec3,
    distance: number,
}

export type InputEvent = {
    kind: "key_down" | "key_up" | "mouse_down" | "mouse_up",
    key: string,
    mouse_pos: Vec2?,
}

export type InputActionState = {
    event: "None" | "Started" | "Ongoing" | "Triggered" | "Completed" | "Canceled",
    triggered: boolean,
    started: boolean,
    ongoing: boolean,
    completed: boolean,
    canceled: boolean,
    value: number,
    vec2: Vec2,
    vec3: Vec3,
    elapsed_ongoing: number,
    elapsed_triggered: number,
    buffered: boolean,
    buffer_remaining: number,
}

export type InputActionEvent = {
    player_index: number,
    action: string,
    event: "Started" | "Ongoing" | "Triggered" | "Completed" | "Canceled",
    value: number,
    vec2: Vec2,
    vec3: Vec3,
    elapsed_ongoing: number,
    elapsed_triggered: number,
}

export type SplineSample = {
    pos: Vec3,
    tangent: Vec3,
    normal: Vec3,
    binormal: Vec3,
    rot_deg: Vec3,
    distance: number,
    t: number,
    radius: number,
    width: number,
    bank_deg: number,
}

export type DynamicSplatPoint = {
    pos: Vec3,
    scale: Vec3?,
    rot: { number }?,           -- v0.3.0 新增：四元数旋转 {x, y, z, w}
    color: ColorRgb?,
    opacity: number?,
    normal: Vec3?,
    footprint: number?,         -- v0.3.0 新增：FootprintShape ID (0..7)
    outline_group_id: number?,  -- v0.3.0 新增：描边分组 ID
    ramp_id: number?,           -- v0.3.0 新增：色阶 ID
    mat_slot: number?,          -- v0.4.0 新增：逐 Splat 材质槽索引 (0..=2047，配合 MaterialPaletteComp)
}

export type WindSample = {
    vx: number,
    vy: number,
    vz: number,
    speed: number,
    turbulence: number,
    gust: number,
}
```

### 2.2 `ScriptContext` 顶层字段与内置工具函数

每个生命周期回调都会接收 `ctx: ScriptContext`：

| 字段 / 方法 | 类型 / 签名 | 说明 |
| --- | --- | --- |
| `owner` | `EntityId` | 当前挂载脚本的实体 ID |
| `target` | `EntityId?` | GAS 技能目标实体（可选） |
| `dt` | `number` | 当前步长（秒） |
| `sim_time` | `number` | 累计仿真时间（秒） |
| `params` | `{ [string]: any }` | 实体组件上配置的脚本参数表 |
| `self_state` | `{ [string]: any }` | 实体私有持久化状态表（热重载保留） |
| `game_state` | `{ [string]: any }` | 全局跨脚本共享状态表 |
| `log` | `(msg: string) -> ()` | Info 级别日志 |
| `log_debug` | `(msg: string) -> ()` | Debug 级别日志 |
| `log_trace` | `(msg: string) -> ()` | Trace 级别日志 |
| `warn` | `(msg: string) -> ()` | Warn 级别日志 |
| `error` | `(msg: string) -> ()` | Error 级别日志 |
| `cue` | `(tag: string, opts: { [string]: any }?) -> ()` | 触发 Gameplay Cue（通知 Autoload `on_gameplay_cue`） |
| `commit_ability` | `() -> boolean` | 在 GAS 技能脚本中提交冷却与消耗 |

### 2.3 32 个 `ctx.*` 命名空间参考

#### 1) `ctx.world` (`WorldApi`) — 实体、变换、空间查询与动态生成
- `get_pos(entity: EntityId) -> Vec3?` / `set_pos(entity: EntityId, pos: Vec3)`
- `get_rot(entity: EntityId) -> Vec3?` / `set_rot(entity: EntityId, rot_deg: Vec3)`
- `get_scale(entity: EntityId) -> Vec3?` / `set_scale(entity: EntityId, scale: Vec3)`
- `set_transform(entity: EntityId, tr: TransformTable)` / `translate(entity: EntityId, delta: Vec3)`
- `get_name(entity: EntityId) -> string?`
- `is_active(entity: EntityId) -> boolean` / `set_active(entity: EntityId, active: boolean)`
- `set_group_active(tag: string, active: boolean)` *(v0.3.0 新增：零延迟批处理切换带指定 Tag 实体组显隐，适用于切镜头/切场景)*
- `get_tags(entity: EntityId) -> { string }` / `add_tag(entity: EntityId, tag: string)` / `remove_tag(entity: EntityId, tag: string)`
- `get_parent(entity: EntityId) -> EntityId?` / `get_children(entity: EntityId) -> { EntityId }` / `set_parent(entity: EntityId, parent: EntityId?)`
- `get_custom(entity: EntityId, key: string) -> any` / `set_custom(entity: EntityId, key: string, value: any)`
- `find_by_name(name: string) -> EntityId?` / `find_by_tag(tag: string) -> { EntityId }`
- `query_radius(center: Vec3, radius: number, exclude: EntityId?) -> { EntityId }`
- `overlap_sphere(center: Vec3, radius: number, exclude: EntityId?) -> { EntityId }`
- `raycast(origin: Vec3, dir: Vec3, max_dist: number) -> RaycastHit?`
- `set_color(entity: EntityId, color: ColorRgb, ramp_id: number?)`
- `flash_color(entity: EntityId, color: ColorRgb, duration: number, ramp_id: number?)`
- `set_emissive(entity: EntityId, intensity: number?, color: Vec3?)`
- `set_light(entity: EntityId, intensity: number?, color: Vec3?, enabled: boolean?)`
- `spawn_prefab(uri: string, overrides: { pos: Vec3?, rot_deg: Vec3?, scale: Vec3?, name: string?, ttl: number? }?)`
- `spawn_entity(blueprint: { [string]: any }, ttl: number?)`
- `spawn_vfx_sphere(pos: Vec3, radius: number, color: ColorRgb, ttl: number?)`
- `spawn_particle_burst(name: string, pos: Vec3, color: ColorRgb, count: number?, radius: number?, ttl: number?) -> ()`。原生桥排队生成带 `cue_vfx` 标签的实体。粒子数默认 64，限制为 4–1024。半径默认 0.6，限制为 0.1–8。指定的存活时间限制为 0.02–60 秒。
  - 兼容 `spawn_particle_burst(pos, color, count?, ttl?)`，默认名称为 `ParticleBurst`，第四个参数为存活时间。Web 侧桥未提供该接口。
- `despawn(entity: EntityId)`

#### 2) `ctx.input` (`InputApi` & `EnhancedInputPlayerApi`) — 键鼠与增强输入系统
`ctx.input` 继承 `EnhancedInputPlayerApi`（默认 Player 0），也可通过 `ctx.input.player(index)` 访问多玩家上下文：
- **EnhancedInputPlayerApi**：
  - `action(name: string) -> InputActionState`
  - `action_vec2(name: string) -> Vec2` / `action_vec3(name: string) -> Vec3` / `action_axis1d(name: string) -> number`
  - `action_triggered(name: string) -> boolean` / `action_started(name: string) -> boolean` / `action_ongoing(name: string) -> boolean` / `action_completed(name: string) -> boolean` / `action_canceled(name: string) -> boolean`
  - `action_elapsed(name: string) -> number` / `consume_buffered(name: string) -> boolean`
  - `add_context(context: string, priority: number?)` / `remove_context(context: string)` / `clear_contexts()`
  - `active_contexts() -> { { name: string, priority: number } }` / `active_scheme() -> string` / `binding_display(action: string) -> string`
  - `begin_rebind(context: string, action: string, mapping_index: number?, timeout_sec: number?)` / `cancel_rebind()`
  - `rebind_status() -> { state: string, context: string?, action: string?, mapping_index: number?, key: string?, conflict_count: number?, timeout_sec: number? }`
  - `save_overrides()` / `reset_overrides()`
  - `rumble(low_freq: number, high_freq: number, duration_sec: number)` / `stop_rumble()`
- **Raw & Screen Input (`InputApi` 扩展)**：
  - `is_pressed(key: string) -> boolean` / `just_pressed(key: string) -> boolean` / `just_released(key: string) -> boolean`
  - `is_action_pressed(action: string) -> boolean` / `action_just_pressed(action: string) -> boolean` / `action_axis(neg_action: string, pos_action: string) -> number`
  - `mouse_pos() -> Vec2` / `mouse_delta() -> Vec2`
  - `mouse_pressed(button: number | string) -> boolean` / `mouse_just_pressed(button: number | string) -> boolean` / `mouse_wheel() -> number`
  - `set_cursor_locked(locked: boolean)`
  - `screen_to_world_ray(x: number, y: number) -> { origin: Vec3, dir: Vec3 }`
  - `player(index: number) -> EnhancedInputPlayerApi`

#### 3) `ctx.camera` (`CameraApi`) — 主相机、虚拟相机与混合
- `get_pos() -> Vec3`
- `set_pose(pos: Vec3, rot_deg: Vec3?, entity: EntityId?)`
- `look_at(target: Vec3, entity: EntityId?)`
- `set_fov(fov_deg: number, entity: EntityId?)`
- `set_active(entity: EntityId)`
- `shake(amplitude: number, duration: number, frequency: number?)`
- `world_to_screen(world_pos: Vec3) -> Vec2?`
- `set_virtual_priority(entity: EntityId, priority: number)`
- `blend_to(entity: EntityId, duration: number?, easing: string?)`
- `add_trauma(amount: number)`
- `set_dolly(entity: EntityId, path_t: number)`

#### 4) `ctx.sequence` (`SequenceApi`) — 关卡定序器控制
- `play(entity: EntityId)` / `pause(entity: EntityId)` / `stop(entity: EntityId)`
- `seek(entity: EntityId, time: number)`
- `is_playing(entity: EntityId) -> boolean` / `time(entity: EntityId) -> number`

#### 5) `ctx.ui` (`UiApi`) — 像素 UI 画布 (`UiCanvasComp`)
- `set_text(node_id: string, text: string, canvas_entity: EntityId?)`
- `set_visible(node_id: string, visible: boolean, canvas_entity: EntityId?)`
- `set_progress(node_id: string, value: number, canvas_entity: EntityId?)`
- `set_color(node_id: string, colors: { bg: ColorRgba?, text: ColorRgba?, fill: ColorRgba? }, canvas_entity: EntityId?)`
- `create_node(parent_id: string?, node_spec: { [string]: any }, canvas_entity: EntityId?)`
- `remove_node(node_id: string, canvas_entity: EntityId?)`
- `was_clicked(node_id: string) -> boolean`
- `inspect(canvas_entity: EntityId?) -> { [string]: any }?`

#### 6) `ctx.scene` (`SceneApi`) — 场景切换
- `load(uri: string)` / `reload()` / `current() -> string`

#### 7) `ctx.storage` (`StorageApi`) — 沙箱 `user://` 持久化存档
- `save_json(key: string, data: any) -> boolean` / `load_json(key: string) -> any`
- `exists(key: string) -> boolean` / `delete(key: string) -> boolean` / `list(prefix: string?) -> { string }`

#### 8) `ctx.data` (`DataApi`) — 只读 `res://` 数据表加载
- `load_json(res_uri: string) -> any` / `load_ron(res_uri: string) -> any`

#### 9) `ctx.bus` (`BusApi`) — 跨脚本事件总线
- `emit(topic: string, payload: any?)`
- `on(topic: string, handler: (payload: any) -> ()) -> BusHandle`
- `off(handle: BusHandle)`

#### 10) `ctx.timer` (`TimerApi`) — 定时器
- `after(delay_sec: number, callback: () -> ()) -> TimerId`
- `every(interval_sec: number, callback: () -> ()) -> TimerId`
- `cancel(id: TimerId)`

#### 11) `ctx.gas` (`GasApi`) — Gameplay Ability System (GAS)
- `get_attr(entity: EntityId, attr: string) -> number?` / `set_base_attr(entity: EntityId, attr: string, value: number)`
- `has_tag(entity: EntityId, tag: string) -> boolean` / `get_active_tags(entity: EntityId) -> { string }`
- `add_tag(entity: EntityId, tag: string)` / `remove_tag(entity: EntityId, tag: string)`
- `apply_effect(target: EntityId, effect: { [string]: any }, set_by_caller: { [string]: number }?)`
- `try_activate(entity: EntityId, ability_id: string, target: EntityId?)`
- `grant_ability(entity: EntityId, ability: { [string]: any })` / `revoke_ability(entity: EntityId, ability_id: string)`
- `get_cooldown(entity: EntityId, ability_id: string) -> number` / `can_activate(entity: EntityId, ability_id: string) -> boolean`
- `cancel_with_tags(entity: EntityId, tags: { string })`
- `send_event(tag: string, target: EntityId?, magnitude: number?, payload: any?)`

#### 12) `ctx.audio` (`AudioApi`) — 原生音频混合器与 Wwise 桥接
- `post_event(event_name: string, entity: EntityId?, pos: Vec3?) -> PlayingId`
- `play_file(res_uri: string, opts: { entity: EntityId?, pos: Vec3?, volume: number?, looping: boolean? }?) -> PlayingId`
- `stop_playing(playing_id: PlayingId, transition_ms: number?)` / `stop_entity(entity: EntityId)` / `stop_all()`
- `set_rtpc(name: string, value: number, entity: EntityId?)`
- `set_switch(group: string, state: string, entity: EntityId)` / `set_state(group: string, state: string)`
- `post_trigger(trigger: string, entity: EntityId?)` / `load_bank(bank_name: string)`
- `set_bus(bus_name: string, opts: { volume_db: number?, mute: boolean?, solo: boolean?, bypass_fx: boolean? })`
- `backend_kind() -> string` / `get_bus_peak_db(bus_name: string) -> number`

#### 13) `ctx.anim` (`AnimApi`) — 骨骼动画、状态机与插槽
- `play(entity: EntityId, clip_or_state: string, crossfade: number?)`
- `play_layer(entity: EntityId, layer_name: string, clip_name: string, opts: { [string]: any }?)` / `stop_layer(entity: EntityId, layer_name: string)`
- `set_param(entity: EntityId, name: string, value: number | boolean)`
- `set_ik_target(entity: EntityId, ik_name: string, world_pos: Vec3, weight: number?, enabled: boolean?)`
- `set_quantize_fps(entity: EntityId, fps: number?)` / `squash_stretch(entity: EntityId, scale_y: number, duration: number?)`
- `get_bone_pos(entity: EntityId, bone_name: string) -> Vec3?` / `get_socket_pos(entity: EntityId, socket_name: string) -> Vec3?`
- `attach_to_socket(entity: EntityId, target_skeleton: EntityId, socket_name: string)` / `detach_socket(entity: EntityId)`

#### 14) `ctx.char` (`CharApi`) — 运动学角色控制器
- `move(entity: EntityId, dx: number, dz: number, jump: boolean?, sprint: boolean?) -> ()`。两个输入轴分别限制在 [-1, 1]，跳跃与冲刺默认均为 `false`。原生桥兼容 `move(entity, {dx, dz}, jump?, sprint?)`。
- `state(entity: EntityId) -> CharacterState?` 读取本帧角色快照，无快照时返回 `nil`。同一回调中刚提交的移动命令不会立即改变快照。Web 侧桥未提供 `ctx.char`。
  - `CharacterState` 包含 `grounded: boolean`、速度分量 `vx, vy, vz: number`、水平速率 `speed: number`、脚下实体 `ground_entity: EntityId?` 和计时器 `coyote_timer, jump_buffer_timer: number`。
- `teleport(entity: EntityId, pos: Vec3)`
- `is_grounded(entity: EntityId) -> boolean` / `velocity(entity: EntityId) -> Vec3?`

#### 15) `ctx.nav` (`NavApi`) — 2.5D 分层导航
- `set_destination(entity: EntityId, pos: Vec3)`
- `follow_entity(entity: EntityId, target: EntityId, repath_dist: number?)`
- `set_patrol(entity: EntityId, waypoints: { Vec3 }, loop_patrol: boolean?, wait_seconds: number?)`
- `stop(entity: EntityId)` / `status(entity: EntityId) -> string`

#### 16) `ctx.terrain` (`TerrainApi`) — 地形采样、弹坑与轨迹
- `sample_height(x: number, z: number) -> number?` / `sample_biome(x: number, z: number) -> string?` / `is_underwater(x: number, z: number) -> boolean`
- `stamp_crater(x: number, z: number, radius: number, depth: number)`
- `add_trail(x: number, z: number, channel: string, radius: number, strength: number)`

#### 17) `ctx.chem` (`ChemApi`) — 环境元素化学场
- `inject(x: number, z: number, radius: number, element: string, strength: number)`
- `inject_fire(x: number, z: number, radius: number, strength: number?)` / `inject_water(...)` / `inject_ice(...)` / `inject_electricity(...)`
- `sample(x: number, z: number) -> { [string]: number }?`

#### 18) `ctx.destruct` (`DestructApi`) — 体素破坏
- `blast(pos: Vec3, radius: number, power: number, entity: EntityId?)`
- `probe_material(entity: EntityId, world_pos: Vec3) -> string?`
- `probe_material_info(entity: EntityId, world_pos: Vec3) -> DestructMaterialInfo?` *(v0.6.1 新增：返回 255 槽材质 `id`/`name`/`base_kind`/`color`/`inner_color`/硬度/密度/燃点/导电/可熔与爆炸参数)*

#### 19) `ctx.paint` (`PaintApi`) — 表面非破坏性贴花
- `stamp_decal(entity: EntityId, world_pos: Vec3, radius: number, color: ColorRgb, roughness: number?, metallic: number?)`

#### 20) `ctx.sprite` (`SpriteApi`) — 2D 精灵挤出动画帧
- `set_frame(entity: EntityId, frame_index: number)`

#### 21) `ctx.pcg` (`PcgApi`) — PCG 世界图编译
- `compile(entity: EntityId)`

#### 22) `ctx.physics` (`PhysicsApi`) — MLS-MPM 物理冲量
- `apply_impulse(pos: Vec3, impulse: Vec3, radius: number)`

#### 23) `ctx.volume` (`VolumeApi`) — 稀疏体积与流体控制
- `set_density(entity: EntityId, density_scale: number)`
- `set_emissive(entity: EntityId, color: { number }, intensity: number)`
- `set_blackbody(entity: EntityId, temp_k: number, intensity: number)`
- `add_fluid_impulse(pos: Vec3, dir: Vec3, radius: number, strength: number)`
- `sample_density(pos: Vec3) -> number`
- `raycast_transmittance(from: Vec3, to: Vec3) -> (number, number, EntityId?)`
- `spawn_smoke(name: string, pos: Vec3, scale: Vec3?, density: number?, ttl: number?)`

#### 24) `ctx.spline` (`SplineApi`) — 参数化 3D 样条
- `length(entity: EntityId) -> number` / `point_count(entity: EntityId) -> number`
- `sample(entity: EntityId, dist_or_t: number, normalized: boolean?) -> SplineSample?`
- `closest_point(entity: EntityId, world_pos: Vec3) -> { pos: Vec3, distance: number, t: number, dist_sq: number, tangent: Vec3 }?`
- `set_point(entity: EntityId, index_1based: number, pos: Vec3, radius: number?, width: number?)` / `add_point(entity: EntityId, pos: Vec3, radius: number?, width: number?)`
- `set_follower(entity: EntityId, opts: { speed: number?, distance: number?, enabled: boolean? })`

#### 25) `ctx.curve` (`CurveApi`) — 缓动与关键帧曲线求值
- `eval(easing_or_keys: string | { x1: number, y1: number, x2: number, y2: number } | { { time: number, value: number } }, t: number) -> number`

#### 26) `ctx.vfx` (`VfxApi`) — 粒子配方与刀光拖尾
- `spawn(recipe: string, pos: Vec3, opts: { normal: Vec3?, scale: number? }?)`
- `stop(handle: number)`
- `set_ribbon_emitting(entity: EntityId, emitting: boolean)`

#### 27) `ctx.contact` (`ContactApi`) — 物理材质接触响应矩阵
- `emit(opts: { pos: Vec3, normal: Vec3?, surface_a: string?, surface_b: string?, entity_a: EntityId?, entity_b: EntityId?, kind: string?, impulse: number?, player_index: number? })`

#### 28) `ctx.wind` (`WindApi`) — 统一 3D 风场
- `sample(x: number, y: number, z: number) -> WindSample`
- `set_global(dx: number, dy: number, dz: number, speed: number)`
- `set_guiding_target(x: number, y: number, z: number, weight: number?)` / `clear_guiding_target()`
- `add_impulse(x: number, y: number, z: number, dx: number, dy: number, dz: number, strength: number, radius: number?, ttl: number?)`

#### 29) `ctx.render` (`RenderApi`) — RenderGraph、光照预设与 LOD/HLOD 控制
- `load_graph(uri: string)`
- `set_enabled(name: string, enabled: boolean)`
- `set_param(graph: string, buffer: string, values: { number })`
- `apply_lighting_preset(uri_or_table: string | { [string]: any })` *(v0.3.0 新增：支持传入 `.light.ron`/`.json` VFS URI 或内联表，热切换光影、色调、后处理、雾效与 `GlyphAsciiSettings` 而**不触发 Splat 几何重建**)*
- `set_lod_bias(bias: number)` — 设置全局 GPU Cluster-Tree LOD 细节偏移（`> 1.0` 更精细，`< 1.0` 更粗略，钳位 `0.1..=4.0`）
- `set_forced_lod(level: number?)` — 强制锁定全局 LOD 级别（`0..=3`），传 `nil` 恢复自动选择
- `set_hlod_enabled(enabled: boolean)` — 运行时开关场景级 HLOD 代理切换

#### 30) `ctx.texture` (`TextureApi`) — 动态纹理池 (`DynamicTexturePool`)
- `create(name: string, width: number, height: number, format: string?)`
  - 可选 `format` 字符串：`rgba8` / `rgba8_srgb`、`rgba8_unorm` / `rgba8_linear`、`rgba16f` / `hdr`、`r8`、`r32f`
- `upload_rgba8(name: string, width: number, height: number, data: string | { number }, srgb: boolean?)`
  - **预算约束**：单帧总上传推荐 ≤ `256×256` 像素（软告警），硬上限 `512×512 = 262,144` 像素（见第 3 节）。
- `draw_text_grid(name: string, cols: number, rows: number, text_or_lines: string | { string }, fg: ColorRgba?, bg: ColorRgba?)`

#### 31) `ctx.splat` (`SplatApi`) — 动态 Splat 增量写回
- `update_range(entity: EntityId, offset: number, points: { DynamicSplatPoint })`
- `set_active_count(entity: EntityId, count: number)` *(v0.3.0 新增：O(1) 切换动态 Splat 池的激活绘制点数，避免频繁增删或整批重传)*

Play 模式下，粒子生成或到期触发非 MPM 池重建时，仍有 `DynamicSplatComp` 绑定的实体按新容量保留已激活的点和数量。同帧先完成待处理的静态池到实时池复制，再应用脚本写入。切换场景清空旧绑定，Stop 恢复 Edit 状态。

#### 32) `ctx.debug` (`DebugApi`) — 3D 调试绘制、CVar、性能探针与断言
- `draw_line(start: Vec3, end_pos: Vec3, color: ColorRgba?, duration: number?)`
- `draw_ray(origin: Vec3, dir: Vec3, length: number, color: ColorRgba?, duration: number?)`
- `draw_arrow(start: Vec3, end_pos: Vec3, color: ColorRgba?, duration: number?)`
- `draw_box(center: Vec3, half_extents: Vec3, color: ColorRgba?, duration: number?)`
- `draw_sphere(center: Vec3, radius: number, color: ColorRgba?, duration: number?)`
- `draw_capsule(center: Vec3, radius: number, half_height: number, color: ColorRgba?, duration: number?)`
- `draw_axes(origin: Vec3, size: number?, duration: number?)`
- `draw_text_3d(pos: Vec3, text: string, color: ColorRgba?, duration: number?)`
- `clear_draw()`
- `cvar_get(name: string) -> string?` / `cvar_set(name: string, value: boolean | number | string)` / `exec(command_line: string)`
- `profile_begin(name: string)` / `profile_end(name: string?)`
- `stats() -> { fps_avg: number, frame_ms_avg: number, frame_ms_p50: number, frame_ms_p95: number, frame_ms_p99: number, frame_ms_max: number, sample_count: number }`
- `log(level: "trace" | "debug" | "info" | "warn" | "error", msg: string, fields: { [string]: any }?, code: string?)`
- `assert(cond: boolean, msg: string?) -> boolean`

### 2.4 生命周期与编辑器脚本接口

#### 实体行为脚本 (`EntityBehavior` — 15 个钩子)
- 树生命周期：`on_enter_tree(ctx, self)`、`on_ready(ctx, self)`、`on_init(ctx, self)`、`on_reload(ctx, self)`、`on_exit_tree(ctx, self)`、`on_destroy(ctx, self)`
- 更新步进：`on_physics_tick(ctx, self, dt)`、`on_tick(ctx, dt)`、`on_frame(ctx, self, dt)`
- 输入响应：`on_input(ctx, self, event) -> boolean?`、`on_action(ctx, self, event) -> boolean?`、`on_unhandled_input(ctx, self, event)`
- 触发器：`on_trigger_enter(ctx, other_id, trigger_id)`、`on_trigger_stay(ctx, other_id, trigger_id, dt)`、`on_trigger_exit(ctx, other_id, trigger_id)`

#### 全局常驻单例 (`AutoloadSingleton` — 8 个钩子，跨 `ctx.scene.load` 保持状态)
- `on_ready(ctx, self)`、`on_physics_tick(ctx, self, dt)`
- `on_scene_changing(ctx, self, next_uri)`、`on_scene_loaded(ctx, self, scene_uri)`
- `on_gameplay_cue(ctx, self, cue)`、`on_audio_cue(ctx, self, event_name)`
- `on_chemistry_reaction(ctx, self, info)`、`on_destruct_fracture(ctx, self, info)`

#### Studio 编辑器扩展 (`scripts/editor/*.luau` — `EditorScriptModule` & `EditorHookApi`)
- 模块钩子：`on_scene_loaded(editor: EditorHookApi, scene_uri: string)`、`related_assets(editor: EditorHookApi, rel_path: string) -> { RelatedAssetLink }?`
- `EditorHookApi` (9 个方法)：`open_asset(rel_path, focus?)`、`replace_viewer_asset(old_rel, new_rel, focus?)`、`load_scene(uri)`、`active_viewer_asset() -> string?`、`open_viewer_assets() -> { string }`、`is_viewer_open() -> boolean`、`current_scene() -> string`、`asset_exists(uri_or_rel) -> boolean`、`log(message)`

---

## 3. 声明式 RenderGraph (`.rgraph.ron`) 与渲染设置接口

### 3.1 `CustomRenderGraphSpec` 结构 (`.rgraph.ron`)

项目可通过 `CustomRenderPassComp` 组件、`.rgraph.ron` 资产、`ctx.render.load_graph` 或 Native ABI v2 注册多通道 WGSL 渲染图：

- **`CustomRenderGraphSpec`**：`name: String`、`hook: CustomRenderHook`、`enabled: bool` (默认 `true`)、`priority: i32`、`textures: Vec<CustomTexDesc>`、`buffers: Vec<CustomBufDesc>`、`passes: Vec<CustomPassDesc>`
- **`CustomTexDesc`**：`name: String`、`size: CustomTexSize` (`virtual` | `virtual_div(u32)` | `output` | `fixed(u32, u32)`)、`format: DynamicTextureFormat` (`rgba8_unorm_srgb` | `rgba8_unorm` | `rgba16_float` | `r8_unorm` | `r32_float`)、`persistent: bool` (启用双缓冲历史帧，允许绑定 `local_prev_tex`)
- **`CustomBufDesc`**：`name: String`、`kind: CustomBufKind` (`uniform` | `storage`)、`size_bytes: u32` (默认 `64`)、`initial_floats: Vec<f32>`
- **`CustomPassDesc`**：`id: String`、`kind: CustomPassKind` (`fullscreen_fragment` 或 `compute { workgroup_mode: CustomWorkgroupMode }`)、`shader_uri: String` (`res://shaders/...wgsl`)、`inline_wgsl: Option<String>`、`entry_point: String` (默认 `"main"`)、`bindings: Vec<CustomBindingRef>` (`@group(0) @binding(i)`)、`color_targets: Vec<CustomBindingRef>` (`@location(0..N)`)
- **`CustomWorkgroupMode`**：`texture_tiles8x8` (默认)、`texture_tiles16x16`、`active_splats64`、`fixed(u32, u32, u32)`

### 3.2 7 个标准注入点 (`CustomRenderHook`)

> [!IMPORTANT]
> **`replace_stylize` (`CustomRenderHook::ReplaceStylize`) 已在 SplaX v0.3.0 正式移除。** 引擎强制执行 **Splat-First** 架构契约：自定义 RenderGraph 不能丢弃主 3DGS 光栅与光照通道；风格化切换应使用内置 `StylizationPipelineMode` 并搭配下方钩子做增量后期增强。

| Hook (`snake_case`) | 管线位置与典型用途 |
| --- | --- |
| `pre_splat_compute` | `project_splats` 之前；允许绑定并修改 `active_splats` 缓冲（GPU 级点云形变/位移） |
| `after_geometry` | G-Buffer 3DGS Splat 光栅化之后、延迟光照之前 |
| `after_lighting` | 延迟 PBR + GI + 体积散射写入 `scene_hdr` 之后、风格化解析之前 |
| `after_stylize` | *(默认值)* `stylized_virtual` 生成之后，Bloom 之前 |
| `before_bloom` | Bloom 通道之前（精确控制光学 Bloom 对自定义效果的响应） |
| `after_bloom` | Bloom 通道之后、最终合成之前（适合定向/遮罩色差、扫描线拉丝等） |
| `after_final_composite` | 输出分辨率 (`output_view`) 最终后合成之后 |

### 3.3 13 种资源绑定引用 (`CustomBindingRef`)

- 引擎统一参数：`engine_frame_uniform` (48B `CustomFrameUniform`)、`engine_camera_uniform` (`cam`)
- 引擎只读纹理：`engine_tex("<name>")` — 支持 12 张上游纹理（`is_engine_3d_upstream_tex`）：
  `scene_hdr`、`stylized_virtual`、`bloom_tex`、`output_view`、`final_composite`、`gbuf_albedo`、`gbuf_normal`、`gbuf_depth`、`gbuf_pbr`、`gbuf_mat_kind`、`gbuf_instance`、`gbuf_velocity` *(v0.6.2 新增)*
- 引擎写入目标：`engine_target("<name>")`（如 `"scene_hdr"`、`"stylized_virtual"`、`"output_view"`）
- 项目局部纹理：`local_tex(name)`、`local_prev_tex(name)`（Ping-Pong 历史帧）、`local_target(name)`
- 动态池与参数：`dynamic_tex(name)`、`param_buf(name)`、`linear_sampler`、`nearest_sampler`
- 仅 `pre_splat_compute` 可用：`active_splats_read`、`active_splats_read_write`

### 3.4 Splat-First 校验规则与 WebGPU 预算常量

`CustomRenderGraphSpec::validate_splat_first_contract()` 及 `splax doctor --strict` 强制执行以下护栏：

| 常量 / 规则 | 数值 / 约束 | 说明 |
| --- | --- | --- |
| `CUSTOM_PARAM_BUF_WARN_BYTES` | `4,096` bytes (`1,024` floats) | `ParamBuf` 体积软告警阈值 |
| `CUSTOM_PARAM_BUF_MAX_BYTES` | `16,384` bytes (`4,096` floats) | `ParamBuf` 硬上限，禁止把 2D 查表/图集塞进 Uniform/Param 数组 |
| `SCRIPT_TEX_UPLOAD_WARN_PIXELS` | `256 × 256` (`65,536` px) | `ctx.texture.upload_rgba8` 软告警阈值 |
| `SCRIPT_TEX_UPLOAD_MAX_PIXELS` | `512 × 512` (`262,144` px) | `ctx.texture.upload_rgba8` 单帧硬预算上限 |
| 上游 3D 绑定强制要求 | 必须绑定至少 1 张 `gbuf_*` / `scene_hdr` / `stylized_virtual` 等（`pre_splat_compute` 除外） | 禁止与 3DGS 场景彻底脱钩的纯 2D Shadertoy 替代 |
| WebGPU Core 对齐约束 | Storage ≤ 8 个 / stage，Workgroup ≤ 256 线程 | 保障桌面 Vulkan/DX12/Metal 与 WebGPU 双端一致运行 |

### 3.5 风格化管线模式与核心渲染枚举

- **`StylizationPipelineMode`**：
  - `stylized_hdr_to_pixel` (`0`, 默认)：HDR 光照场景 → 色阶/Ordered Dither/描边像素化
  - `painterly_impasto` (`1`, alias `painterly`)：3DGS 原生 **Painterly 4.0** 管线（程序化 `brush_atlas`/`paper_atlas` + ETF 结构张量 + 3 层 3D 锚定可见表面笔触播种 + 4 条媒介专用渲染管线 `Oil`/`Impasto`/`Watercolor`/`AnimeCel` + Bloom 前置结算）
  - `glyph_ascii` (`2`, alias `glyph` / `ascii`, v0.3.0 新增)：3DGS 原生屏幕空间字符网格渲染（读取 `scene_hdr` + G-Buffer 深度/法线 + 可选自定义图集）
  - `none` (`3`, alias `none_pbr` / `raw_hdr`, v0.6.1 新增)：原始 HDR PBR 直通模式，跳过像素量化、轮廓描边与边缘超采样（`effective_pixel_scale() == 1`）
- **`GlyphAsciiSettings`** (`GlyphCharsetMode` & `GlyphColorMode`)：
  - `cell_size_px` (`4..=24`, 默认 `8`), `charset_mode`: `ascii_density` | `block_shade` | `botanical_glyph` | `custom_atlas`, `color_mode`: `quantized_splat_color` | `monochrome_tinted` | `terminal_duotone`, `fg_tint` *(sRGB `[0..1]^3`)*, `bg_color` *(sRGB `[0..1]^3`, 默认 `[0.03, 0.03, 0.035]`)*, `fg_boost` (`1.25`), `bg_mix` (`0.55`), `depth_edge_weight`, `jitter_stability`, `custom_atlas_slot`, `atlas_cols`, `atlas_rows`
- **`PainterlySettings`**（含 Painterly 2.0 / 3.0 / **4.0** 能力，`PainterlyUniform` 384 字节）：
  - **Painterly 4.0 媒介与物理参数** *(v0.6.1 新增，v0.7.3 扩展 `AnimeCel`，v0.7.5 升级 4.0 专用管线)*：`medium: PainterlyMedium`（`oil` [雕塑感油画] | `impasto` [厚涂高浮雕] | `watercolor` [冷压水彩晕染] | `anime_cel` [日漫赛璐璐与尖头手绘笔触，别名 `anime`/`manga`/`cel`]）、`edge_overhang_px`（`0.0..=10.0`，受 Early-Z 深度保护约束的轮廓自然外溢像素上限）、`watercolor_edge_darkening`（`0.0..=1.0`，水彩干边颜料聚集）、`watercolor_granulation`（`0.0..=1.0`，冷压纸谷矿物颜料沉淀）、`watercolor_paper_reserve`（`0.0..=1.0`，高光留白呼吸感）
  - **日漫赛璐璐手绘笔触参数** *(v0.7.3 新增，对应一键 Preset `painterly_anime_cel` / `anime_cel` / `anime` / `manga`)*：`anime_cel_steps`（`2..=5`，默认 `3`，感知对数赛璐璐明暗色阶数）、`anime_cel_softness`（`0.02..=0.50`，默认 `0.14`，色阶交界柔和度）、`anime_rim_strength`（`0.0..=1.5`，默认 `0.55`，硬边逆光轮廓光带强度）、`anime_shadow_hatch`（`0.0..=1.0`，默认 `0.25`，暗部 45° 轻斜线排线强度）、`anime_shadow_tint_srgb`（默认 `[0.56, 0.62, 0.88]`，日系通透冷紫蓝暗部偏移）；配合非对称尖头马克笔 SDF 笔触与光影感知压感融色 G 笔勾线（色トレス）
  - 笔刷几何 (`brush_size`, `brush_length`, `brush_thinness`, `brush_roundness`, `brush_bend`, `brush_softness`)、刷毛与颜料 (`bristle_density`, `grain_strength`, `streak_length`, `edge_paint_load`, `paint_opacity`, `hue_variation`, `value_variation`, `saturation_boost`)、流向与景深自适应 (`flow_align_strength`, `depth_adaptive_enabled`, `depth_influence`, `detail_influence`, `min_size_mult`, `max_size_mult`)、浮雕光照与纸纹 (`relief_strength`, `impasto_specular`, `paper_strength`, `paper_scale`, `light_offset_xy`, `light_height`, `relief_light_mode`: `scene_sun` | `point2_d`, `relief_point_uv`)、手绘墨线与画廊纸边 (`ink_outline_*`, `frame_*`)、**Painterly 2.0**：`history_enabled`、`history_retention`、`motion_repaint_threshold`、`camera_reproject`、`mixbox_blend`（Kubelka-Munk 颜料混合）、`brush_zones: [PainterlyBrushZone; 4]`（4 分区 HSV 笔刷乘数）
- **逐材质像素与透明规则 (`PixelMaterialComp` / `MaterialComp`)**：
  - `AlphaMode`（确定性逐材质透明渲染模式，配合 `alpha_cutoff: f32` 默认 `0.5`）：`auto` (`0`, 默认：`opacity >= 0.90` 走不透明 2DGS VisBuffer，`< 0.90` 走统一径向排序前向半透明混合，含像素模式) | `opaque` (`1`) | `mask` (`2`, 硬裁剪 `alpha < alpha_cutoff`) | `bayer_dither` (`3`, 显式 4×4 Bayer 有序透明抖动) | `translucent` (`4`, 强制径向排序半透明混合)
  - `MaterialDitherRule`: `scene_default` (0) | `none` (1) | `bayer2x2` (2) | `bayer4x4` (3) | `blue_noise` (4)
  - `LitEdgeMode`: `off` (0) | `lit_side_warm` (1) | `all_warm` (2)
- **调色板与边缘抗锯齿 (`engine-core::palette` & `EdgeSupersampleMode`)** *(v0.5.0 升级)*：
  - 单调色板容量扩展至 **`MAX_PALETTE_COLORS = 254`**（`PALETTE_UNIFORM_SLOTS = 256` 对齐），内置 `32³` Oklab Shortlist LUT (`PALETTE_SHORTLIST_DIM = 32`) 实现 O(1) 精确最近双色查找与 64×64 蓝噪声抖动。
  - **`EdgeSupersampleMode`** (`RenderSettings.edge_supersample`)：`off` | `auto` *(默认：`pixel_scale > 1` 时自动解析为离散多数投票，`pixel_scale == 1` 时解析为 4× 覆盖率 AA)* | `edge_vote2x2` | `edge_coverage2x2` — 仅对可见轮廓/ID/深度边缘执行 2×2 超采样。
- **基础枚举**：
  - `FootprintShape` (8 种)：`SoftGaussian` (0), `HardDisc` (1), `Square` (2), `Diamond` (3), `Chip` (4), `Cross` (5), `Star` (6), `Wedge` (7)
  - `DitherMode` (6 种)：`none` (0), `bayer4x4` (1), `bayer8x8` (2), `checker` (3), `diagonal` (4), `blue_noise` (5)
  - `VideoSourceKind` (4 种)：`image_sequence`, `animated_image` (GIF/APNG), `ffmpeg_file` *(v0.6.3 升级为流式原始 RGBA 管道解码，`STREAM_VIDEO_DIM = 512`)*, `web_video_element` *(v0.6.3 同步触发 `mark_content_dirty` 实时刷新 `DynamicTexturePool` 与 `LightTextureArray`)*
  - `AreaLightShape` (3 种, v0.6.3 新增)：`rect` (`0`, 默认), `disk` (`1`), `tube` (`2`)
  - `AreaLightShadowMode` (4 种, v0.6.3 新增)：`auto` (`0`, 默认), `atlas_pcss` (`1`), `voxel_cone` (`2`), `none` (`3`)
  - `NormalMapSpace` (2 种, v0.6.2 新增)：`object_space` | `tangent_space`；`NormalMapProjection` (3 种)：`planar_camera` | `box_planar` | `triplanar`
  - `SemanticMotionKind` (8 种, v0.6.2 新增)：`static` (0), `curl_canopy` (1), `gust_wave` (2), `pendulum` (3), `radial_breath` (4), `hover_bob` (5), `axis_rotate` (6), `cloth_flutter` (7)（编码至 `SplatGpu` `anim_mode` 字节 `64..=79`，保持 64B 严格布局）
  - `LightingAtmospherePreset` (`.light.ron`/`.json`)：涵盖 `sun_azimuth_deg`, `sun_elevation_deg`, `sun_color_srgb`, `sun_intensity` *(v0.5.0 新增)*, `relight_strength`, `ambient_strength`, `background_srgb`, `pipeline_mode`, `lighting`, `color`, `post`, `volumetric_fog`, `glyph_ascii`
  - `DebugView`：**49 个调试视图**，覆盖 Final / RawSplats / Direct (Diffuse/Specular/ShadowCascades/LightComplexity) / Indirect (SkyIbl/SurfelVct/**`WorldRc = 42`** [替代旧版 `Ssgi`，兼容 RON/CLI 别名 `world_rc`/`world_3d_rc`/`wrc`/`rc`/`ssrc`/`ssgi`]/Ssr/Ao/BentNormals) / Lookdev (Clay/LightingOnly/DetailLighting) / GBuffer (BaseColor/Roughness/Metallic/MaterialAo/Emissive/ShadingModel/PbrValidator) / PostFX & Safety (PreTonemapHdr/Bloom/FalseColorExposure/NanInfDetector) 及 Volume/MPM/Water (`WaterDepth = 43`..`WaterReflection = 46`) / `ChemistryField = 47` / **`LodLevel = 48`** / **`HlodClusters = 49`** 视图。
  - `RenderShowFlags`：实时开关位掩码，v0.5.0 以 `world_rc` (`BIT_WORLD_RC = 1 << 10`，兼容别名 `ssrc`) 替代旧版 `ssgi`（bit `1 << 4` 保留）。

### 3.6 物理光照、World-Space 3D RC 全局光照与体积设置 *(v0.4.0–v0.6.3 升级)*

- **聚类局部光与解析 LTC 面光源管线** *(v0.6.3 升级)*：
  - 容量上限：`MAX_LOCAL_LIGHTS = 1024`、`MAX_AREA_LIGHTS = 128`、`MAX_LOCAL_SHADOW_TILES = 16`、`MAX_LOCAL_SHADOW_SLOTS = 96`。
  - **Cluster-BVH 光追阴影与 MegaLights** *(v0.7.0+ 替代旧版 CSM / BuddyShadowAtlas 光栅阴影图)*：方向光切换为 2 级 8-Splat Sub-Cluster BVH Ray-Gaussian 实时软阴影（`rt_dir_shadow_trace` + `rt_dir_shadow_temporal` + `rt_dir_shadow_atrous`），局部点/聚/面光使用 MegaLights 半分屏解耦光追与 ReSTIR DI，零光栅阴影图集；支持静/动态 Cluster 增量 Refit。
  - **16×9×24 共享内存双端 Froxel 聚类**：单 Froxel 最高 `64` 盏光源（点/聚光与 LTC 面光双向打包），配合 `SurfaceViewCache` 逐像素视角不变项提升与早期 `NoL` 背面剔除；内置 `64×64×2 Rgba16Float` GGX LTC LUT、`512×512×16` 10 级 GPU Mipmap `LightTextureArray`（服务纹理/流式视频 LTC 面光源与 Spot Gobo 投影）以及 `area_light_vis_pass` 直接可见发光体（严格控制在 WebGPU 默认 `7/8` Storage Buffers 与 `13/16` Sampled Textures 内）。

- **`GiTier` (3 档)**：
  - `sky_sh_only` (`0`)：仅 Sky SH + IBL 环境光
  - `surfel_vct` (`1`)：Sky SH/IBL + 各向异性 Surfel Clipmap VCT 多反弹漫反射 GI
  - `world_rc_vct_ssr` (`2`, 默认；兼容别名 `full_vct_ssgi_ssr` / `radiance_cascades`)：完整管线 — Sky SH/IBL + **4 级 Surfel Clipmap（含缓存全场景包围盒的远景 GI 与多速率低频静态冻结调度）** + **World-Space 3D Radiance Cascades（含时分片 Far World RC `16³×8²` Geomerics L1 SH）** + Hi-Z SSR
- **`ShadowFilterMode` (4 种)**：
  - `crisp_pixel_snapped` (`0`)：原生 1× 确定性硬射线（`tan_half = 0`，零随机抖动与时域混合） · `bayer_dithered` (`1`)：4×4 Bayer 有序抖动阴影（`pcss_light_size == 0.0` 时自动退化为确定性硬射线，适配 `pixel_scale > 1` 像素风格） · `smooth_pcf` (`2`, 默认：Cluster-BVH RT 软阴影 + 时空/À-Trous 降噪) · `pcss` (`3`：Cluster-BVH 接触硬化可变半影软阴影)
- **`LightingSettings` 核心字段**：
  - **Cluster-BVH RT 方向光阴影参数**：`shadows_enabled`, `shadow_filter`, `shadow_alpha_cutoff` (`0.35`，控制 Ray-Gaussian 遮挡命中透明度阈值), `shadow_bias` (`0.0025`，控制射线 `t_min` 偏移，按掠射角自适应缩放), `shadow_normal_bias` (`0.045`，控制射线起点法线偏移，按掠射角自适应缩放；实体 `DirectionalLightComp` 非默认值优先覆盖), `pcss_light_size` (`0.04`，控制方向光锥角半影宽度；设为 `0.0` 时关闭随机半影角扰动并退化为确定性硬射线), `shadow_tint` (`[1, 1, 1]`)
  - **旧版 CSM 兼容保留字段（Cluster-BVH RT 方向光下不生效）**：`shadow_resolution`、`pcss_min_penumbra_texels`、`pcss_max_penumbra_texels`、`voxel_soft_shadow_strength`（保留反序列化兼容）
  - **方向光 Cookie 投射** *(v0.4.0 新增)*：`dir_cookie_uri`, `dir_cookie_scale` (`[0.08, 0.08]`), `dir_cookie_scroll` (`[0.0, 0.0]`), `dir_cookie_rotation_deg` (`0.0`), `dir_cookie_strength` (`1.0`)
  - **确定性 Voxel Cone AO (VCAO)** *(v0.5.0 替代 Contact Shadow & Bitmask GTAO)*：`ao_enabled`, `ao_radius` (`1.25` m), `ao_intensity` (`0.75`), `ao_min_floor` (`0.28`)
  - **GI、光追反射与多光源 ReSTIR DI** *(v0.7.0 增强)*：`gi_tier`, `surfel_gi_intensity` (`1.0`), `ssr_intensity` (`0.75`), `ssr_max_roughness` (`0.45`), `gi_bounce_saturation` (`1.15`), `gi_diffuse_color_boost` (`1.25`), `sky_intensity` (`1.0`), `specular_aa_strength` (`0.5`), `split_shading_normal` (`true`), `rt_glossy_reflections` (`false`，桌面写实预设开启为 `true`), `rt_glossy_max_roughness` (`0.42`，桌面写实预设设为 `0.38`), `restir_di_enabled` (`true`)
- **`VolumetricFogSettings` & `VolumeSettings`**：
  - `VolumetricFogSettings` 新增 `start_distance`（前景无雾起始距离，米，默认 `0.0`）与 `start_fade_distance`（平滑淡入带宽，米，默认 `0.0`），配合 MBOIT 体积阴影与 Froxel 散射。
  - Track B 原生体积高斯与半透明 Splat 统一采用径向排序前向混合（`vol_splat_density_scale` 控制体积消光乘数，旧版 `vol_splat_blend_mode` 已移除）；`VolumeStylizeMode`：`scene_default` (`0`) | `pixelized` (`1`)。

### 3.7 后处理、超分 (`UpscalerMode`)、景深 (`DepthOfFieldSettings`)、LOD 与 3DGS 控制

- **`RenderSettings` 顶层新增字段** *(默认统一为 2DGS Visibility Buffer + 5×5 Screen Bilateral 法线滤波，旧场景中的 `raster_mode` / `normal_filter_mode` / `stochastic_alpha` / `bayer_alpha_dither` 字段在反序列化时自动静默忽略)*：
  - `use_compact_32b_static: bool`（默认 `false`，实验性 32B 静态紧凑 Splat 投影，节省 50% 静态显存）
  - `lod: LodSettings`（GPU Cluster-Tree LOD 与场景 HLOD 控制：`enabled`, `cluster_tree_lod`, `lod_bias` [`0.1..=4.0`, 默认 `1.0`], `pixel_error_threshold` [`0.25..=16.0`, 默认 `1.5`], `lod_density_mult` [`0.85`], `subpixel_cull_px` [`0.18`], `hysteresis` [`0.10`], `hlod_enabled`, `hlod_preview_in_edit`, `forced_lod: Option<u8>`）
  - `sh_max_degree: u8`（`0..=3`，默认 `3`）与 `sh_strength: f32`（`0.0..=2.0`，默认 `1.0`）— 控制 3DGS 高阶球谐视角相关色彩
  - `sun_intensity: f32`（默认 `1.0`）
  - `edge_supersample: EdgeSupersampleMode`（默认 `auto`）
- **`UpscalerMode`** (`PostProcessSettings.upscaler_mode`，4 种；v0.6.1 升级双轨抗锯齿与升采样)：
  - `Off` (`0`, 默认)：1.0× 原生分辨率，零抖动
  - `Taa` (`1`)：原生分辨率时域抗锯齿（动态 Halton(2,3) 子像素抖动、自动关闭抖动帧 `pixel_snap`、持久累积与亮度锁状态、防过冲 Catmull-Rom 与 YCoCg 邻域裁剪，且子相机渲染不污染主相机历史）
  - `Fsr1Spatial` (`2`)：AMD FidelityFX Super Resolution 1.0 空间 EASU 升采样 + 降噪感知 RCAS 锐化
  - `Fsr2Temporal` (`3`)：FSR 2 风格时域累积 + 逐像素速度重构 + Reactive Mask + 填充 Hi-Z 剔除 + EASU/RCAS 升采样；在像素化风格模式下自动采用零抖动原生 G-Buffer + 深度/法线/反照率联合双边光照升采样（`bilateral_lighting_upsample.wgsl`）
  - 关联参数：`render_scale` (`0.5..=1.0`，仅 FSR 生效)、`taa_blend_factor` (`0.90`)、`taa_variance_clamp_gamma` (`1.25`)、`taa_reactive_weight` (`0.50`)、`fsr_rcas_sharpness` (`0.25`)
- **`DepthOfFieldSettings`** (`PostProcessSettings.dof`，3-Pass 物理景深与移轴)：
  - `mode: DofMode`（`Off` | `PhysicalLens` | `TiltShift`）、`stage: DofStage`（`PreStylizeHdr` [默认，光学 HDR 散景] | `PostStylizeVirtual` [虚拟画布像素化后散景]）
  - 物理薄透镜参数：`focus_distance` (`8.0` m), `focal_length_mm` (`85.0`), `aperture_f_stop` (`2.8`), `sensor_height_mm` (`24.0`), `max_blur_radius_px` (`16.0`), `bokeh_blades` (`6`, `0`=圆形 / `5..=9`=多边形), `bokeh_highlight_boost` (`1.5`), `near_blur_scale` (`1.0`), `far_blur_scale` (`1.0`)
  - 移轴参数：`tilt_focus_center` (`[0.5, 0.5]`), `tilt_angle_deg` (`0.0`), `tilt_band_width` (`0.18`), `tilt_falloff` (`0.22`), `tilt_max_blur_px` (`14.0`)

---

## 4. ECS 场景 Schema v1 与 66 个注册组件

### 4.1 场景、Prefab 与 3DGS 容器格式

- **`SceneDoc`** (`SCENE_SCHEMA_VERSION = 1`)：字段包括 `schema_version`、`engine_version`、`meta: SceneMeta`、`render_settings: Option<RenderSettings>`、`editor_camera: Option<OrbitCamera>`、`volumetric_fog: Option<VolumetricFogSettings>`、`hlod_manifest_uri: Option<String>`、`entities: Vec<EntityBlueprint>`。
- **`PrefabBundle`** (`.prefab.ron` / `.prefab.json`)：支持单实体 `EntityBlueprint` 或多实体 `{ entities: Vec<EntityBlueprint> }`。通过 `PrefabRefComp` 实例化时，引擎会自动递归展开子实体并标记内置标签 `TRANSIENT_PREFAB_CHILD_TAG = "__splax_prefab_child"`；保存场景时自动过滤瞬态子实体，保持场景文件精简且支持 Prefab 联动更新。
- **支持的 3D / 3DGS 资产格式 (`AssetFormat`)**：`.ply`、`.compressed.ply`、`.spz` (Niantic SPZ v2/v3)、`.splat` (32B 标准高斯)、`.bin`/`.f32`/`.ink`/`.raw`（64B `SplatGpu` 原始格式，以及 **SPXG v1 / v2** 二进制容器）、`.glb`、`.gltf`、`.obj`、`.vox` (MagicaVoxel)、`.skp` (SketchUp 白盒几何，v0.7.6 新增)。导入硬上限由 5M 提升至 **`MAX_IMPORT_SPLATS = 10_000_000`**。
- **SPXG v1 / v2 容器、3DGS 法线规范化、脏网格修复与体素编解码**：
  - **SPXG v1 / v2**（Magic `"SPXG"`，支持明文与 gzip 压缩 `.bin` / `.spxg2`，512 MB 解压安全上限）：v1 封装完整 `WorldBuffer`（Morton Z-order、最高 `4096` 个材质表 `MaterialGpu`、SH 0–3 阶）；v2 支持分层粗到细（Coarse-First）分块流式加载与多级 Cluster-Tree LOD（矩匹配协方差/能量与 PBR 侧带降采）。
  - **glTF/GLB 烘焙、脏网格修复与 3DGS 法线朝向**：支持 **DDS 纹理原生解码**（含 BCn）、`max_texture_dim` (`64..=4096`, 默认 `1024`)、`adaptive_detail` (`0.0..=8.0`, 默认 `1.0`)、逐材质采样权重（`--material-weight INDEX=WEIGHT`）、低采样三角覆盖率保底（`--coverage-floor`）、glTF `BLEND` 转裁剪阈值（`--blend-cutoff`）、`bake_double_sided`（默认 `true`）与 `material_outline_groups`；导出 3DGS 时规范化最短局部轴 `+Z` 对齐 `+n_out`，解码 `.spz`/`.ply`/`.compressed.ply`/glTF 高斯时执行两阶段 `O(N)` 空间哈希法线朝向传播与平坦度去噪；修复镜像变换 glTF 绕序，支持脏网格预处理（`--fix-winding`、`--recompute-normals`、`--ignore-normal-map`）与有损格式导出告警。
  - **MagicaVoxel `.vox` 与 SPXV v1 稀疏体素**：`.vox` 破坏体导入支持完整 255 色 `VoxelPalette`、`MATL` 材质提示与 `SPXM` 自定义物理属性块，并可选择内联 **SPXV v1**（LZ4+Base64 稀疏 `8×8×8` 砖块）或外部 `VoxelRecipe::AssetRef` 链接热重载。

### 4.2 核心 L1 组件（`engine-ecs`，共 19 个）

| Schema Key (`type_id`) | 组件类型 | 分类 | 核心职责 |
| --- | --- | --- | --- |
| `splat_asset` | `SplatAssetRefComp` | Geometry | 引用外部 `.spz`/`.splat`/`.ply`/`.glb`/SPXG `.bin` 等 3DGS 资产 |
| `csg_group` | `CsgGroupComp` | Geometry | 分析型 SDF CSG 布尔组合组 |
| `particle_volume` | `ParticleVolumeComp` | Geometry | 程序化粒子体积分布 |
| `cloth` | `ClothSheetComp` | Physics | 基于物理的布料片模拟 |
| `anim` | `ProceduralAnimComp` | Animation | GPU 过程动画 (`WindSway`/`BobFloat`/`WaterFall`/`OrbitSwirl`/`PulseBreath`) |
| `mpm_body` | `MpmBodyComp` | Physics | 6 材质统一 WGSL MLS-MPM 物理体 |
| `force_field` | `ForceFieldComp` | Physics | 物理力场发射/吸引/涡流 |
| `directional_light` | `DirectionalLightComp` | Lighting | 方向光、Cluster-BVH RT 光追阴影（`shadow_bias`/`normal_bias` 非默认值优先覆盖 `RenderSettings.lighting`、`pcss_light_size` 控制半影锥角且 `0.0` 为确定性硬射线；旧版 `cascade_count` 字段保留用于场景兼容）与 Cookie 投射 (`cookie_uri`/`cookie_scale`/`cookie_scroll`/`cookie_rotation_deg`/`cookie_strength`) |
| `point_light` | `PointLightComp` | Lighting | 点光源 |
| `spot_light` | `SpotLightComp` | Lighting | 聚光灯；*(v0.6.3 升级)* 新增 `cookie_uri`（`dyn://<slot>` 或 VFS 图像/视频）与 `cookie_rotation_deg` Gobo 投影（同时调制表面 PBR 与 Froxel 体积雾） |
| `rect_light` | `RectLightComp` | Lighting | *(v0.6.3 升级为通用解析 LTC 面光源)* 支持 `shape` (`rect` [含 `barn_door_angle_deg`/`barn_door_length` 遮光叶] \| `disk` \| `tube` [`tube_radius`])、`two_sided`、`shadow_mode` (`auto` \| `atlas_pcss` \| `voxel_cone` \| `none`，宽幅面光阴影视锥宽高比自适应)、`voxel_shadow_strength`、`texture_uri` / `texture_uv_scale`（同实体挂载 `VideoSourceComp` 时自动绑定 `dyn://{target_slot}`，或直接引用图像/`.mp4` 经 `LightTextureArray` 预滤波采样）、`visible_to_camera` / `camera_visibility_scale`（`area_light_vis_pass` 直接可见发光面）与 `softbox_vignette` |
| `sky_light` | `SkyLightComp` | Lighting | 天空光与 IBL 环境照明 |
| `camera` | `CameraComp` | Camera | 场景相机组件 |
| `script` | `ScriptComp` | Scripting | 挂载 `.luau` 行为脚本与自定义 `params` |
| `custom_data` | `CustomDataComp` | Logic | 键值持久化自定义数据 |
| `prefab_ref` | `PrefabRefComp` | Scene | 引用外部 `.prefab.ron`，展开带 `__splax_prefab_child` |
| `collider_layer` | `ColliderLayerComp` | Physics | 物理碰撞层与过滤掩码 |
| `lod_group` | `LodGroupComp` | Rendering | 实体级多档 LOD 资产/屏幕尺寸切换配置与强制 LOD 覆盖 |
| `hlod_member` | `HlodMemberComp` | Scene | 标记实体参与场景级 HLOD 单元烘焙与远距代理替换策略 |

### 4.3 领域插件组件（17 个内置插件，共 47 个）

| 插件名 | Schema Key (`type_id`) | 组件类型 | 核心职责 |
| --- | --- | --- | --- |
| `splat` (14) | `sdf` | `ProceduralSdfComp` | 分析式 SDF 实体（支持 9 种 Domain Modifier） |
| | `material` | `PixelMaterialComp` | 色阶 `ramp_id`、自发光、`pixel_dither`、`lit_edge_mode` |
| | `material_palette` | `MaterialPaletteComp` | *(v0.4.0 新增)* 单实体 PBR 材质调色板（`entries: Vec<PixelMaterialComp>`，最多 `2048` 槽位，配合逐 Splat 11-bit `mat_slot` 或 `<file>.matslot.bin` 边车文件） |
| | `custom_normal_map` | `CustomNormalMapComp` | *(v0.6.2 新增)* 逐实体非破坏性自定义 RGB 法线贴图投影（`ObjectSpace`/`TangentSpace`、`PlanarCamera`/`BoxPlanar`/`Triplanar`、协方差最短轴对齐与锐利法线保护） |
| | `semantic_motion` | `SemanticMotionComp` | *(v0.6.2 新增)* 单实体 16 槽 GPU 语义多模微动控制器（`CurlCanopy`/`GustWave`/`Pendulum`/`RadialBreath`/`HoverBob`/`AxisRotate`/`ClothFlutter`，支持 Edit 实时预览并写入 `gbuf_velocity`） |
| | `splat_paint_layer` | `SplatPaintLayerComp` | 非破坏性笔刷/贴花涂装层 |
| | `sprite_extrude` | `SpriteExtrudeComp` | 2D 像素精灵 3D 挤出 |
| | `vegetation` | `VegetationComp` | *(v0.6.0 新增)* 程序化植物/树木（阔叶/松树/灌木/藤蔓）主干分支、树冠与风场响应 |
| | `geo_form` | `GeoFormComp` | *(v0.6.0 新增)* 程序化地貌与有机体（层岩、晶簇、Loft/Lathe/Superquadric 表面） |
| | `arch_build` | `ArchBuildComp` | *(v0.6.0 新增)* 参数化建筑模块（墙/拱门/楼梯/立柱/阳台等），内置 `compute_sockets()` 拼接插槽 |
| | `cable_cloth` | `CableAndClothComp` | *(v0.6.0 新增)* 悬链线绳索、灯串、遮阳篷与垂坠旗帜 |
| | `video_source` | `VideoSourceComp` | 序列帧/GIF/APNG/FFmpeg/WebVideo 解码至动态纹理槽 |
| | `custom_render_pass` | `CustomRenderPassComp` | 关联 `.rgraph.ron` 自定义 RenderGraph |
| | `dynamic_splat` | `DynamicSplatComp` | Luau / Native 可动态写入的 Splat 缓冲池 |
| `curve` (3) | `spline` | `SplineComp` | 三次样条曲线与平行传输标架 |
| | `spline_follower` | `SplineFollowerComp` | 沿样条运动与银行角跟随器 |
| | `spline_sweep` | `SplineSweepComp` | 沿样条扫掠生成几何 |
| `vfx` (3) | `vfx_emitter` | `VfxEmitterComp` | 数据驱动 `.vfx.ron` 与 *(v0.6.2 升级)* Niagara 风格模块化 `VfxSystemAsset`（`inline_system`、双轨 `SimTarget::{Cpu, GpuCompute}`、`preview_in_edit`、`user_params`、`BoxWrapVolume` 与每粒子 3D `ParticleTrailRenderer`） |
| | `ribbon_trail` | `RibbonTrailComp` | 3D 丝带/刀光拖尾 |
| | `surface_material` | `SurfaceMaterialComp` | 用于接触矩阵查表的表面材质标签 |
| `cinematics` (3) | `virtual_camera` | `VirtualCameraComp` | Cinemachine 风格虚拟相机 |
| | `camera_brain` | `CameraBrainComp` | 虚拟相机优先级仲裁、缓动混合与震动整合 |
| | `sequencer` | `SequencerComp` | 多轨嵌套关卡定序器 |
| `gas` (1) | `ability_system` | `AbilitySystemComp` | 属性集、Tags、GameplayEffects 与技能管理 |
| `anim` (3) | `skeleton` | `SkeletonComp` | 骨骼层级与蒙皮绑定 |
| | `anim_player` | `AnimPlayerComp` | 分层动画播放器、状态机与 IK |
| | `bone_socket` | `BoneSocketComp` | 骨骼挂点插槽 |
| `terrain` (1) | `terrain` | `TerrainComp` | 分块 2.5D 高度场地形、生态群落与轨迹 |
| `water` (2) | `water_body` | `WaterBodyComp` | *(v0.7.0 新增)* Splat 原生 3 级海洋 FFT、MPM 瀑布、湿润岸线与水下折射/苛性 |
| | `buoyancy` | `BuoyancyComp` | *(v0.7.0 新增)* 阿基米德浮力刚体/船只物理响应 |
| `pcg` (1) | `pcg_world` | `PcgWorldComp` | 确定性 Whittaker PCG 世界生成器 |
| `chemistry` (1) | `environment_field` | `EnvironmentFieldComp` | 2D/3D 元素化学传播反应场（火/水/冰/电等） |
| `wind` (3) | `wind_field` | `WindFieldComp` | 全局 3D 物理风场网格 |
| | `wind_motor` | `WindMotorComp` | 局部定向/球形/涡旋风力马达 |
| | `wind_responder` | `WindResponderComp` | 植被/物体受风弯曲响应器 |
| `destruct` (1) | `destructible_voxel` | `DestructibleVoxelComp` | 可破坏体素结构与连通性坍塌检测；*(v0.6.1 升级)* 支持 255 槽自定义 `VoxelPalette` / `VoxelMaterialDef`、SPXV v1 LZ4 稀疏砖块 (`VoxelRecipe::SparseCompressed`) 与外部 `.vox` `AssetRef` 热重载/内联烘焙 |
| `gameplay` (4) | `character_controller` | `CharacterControllerComp` | 运动学角色胶囊控制器 |
| | `trigger_volume` | `TriggerVolumeComp` | 纯 Luau 回调空间触发体积 |
| | `nav_grid` | `NavGridComp` | 2.5D 分层导航网格 |
| | `nav_agent` | `NavAgentComp` | A* 寻路、跟随与巡逻代理 |
| `audio` (4) | `audio_listener` | `AudioListenerComp` | 3D 空间音频听者 |
| | `audio_source` | `AudioSourceComp` | 3D 空间声源与遮挡采样 |
| | `audio_room` | `AudioRoomComp` | 空间混响房间与门户参数 |
| | `audio_bank` | `AudioBankComp` | 自动加载/卸载 SoundBank |
| `volume` (1) | `volume` | `VolumeComp` | Smolder 4-bit 稀疏 `.cvol` 体积雾/烟云 |
| `ui` (1) | `ui_canvas` | `UiCanvasComp` | 保留式像素 UI 树与事件画布 |
| `input` (1) | `player_input` | `PlayerInputComp` | 玩家 Enhanced Input 上下文与重映射状态 |

---

## 5. JSON-RPC 2.0 / OpenRPC 1.3.2 实时控制接口

### 5.1 连接、发现与请求格式

- **传输**：嵌入式单写者 `127.0.0.1:<port>` HTTP JSON-RPC 2.0 端点 `/rpc`（通过 `crossbeam_channel` 派发至引擎主线程）。
- **认证**：HTTP Header `Authorization: Bearer <token>`。
- **实例发现**：运行中的 Studio / Player 会在本机实例目录写入 `instance-<pid>-<port>.json`（`InstanceDescriptor`，包含 `pid`, `app_kind`, `workspace`, `project_root`, `scene`, `endpoint`, `token`, `protocol_version: 1`），可通过 `splax instances list` 或 `--attach auto` 自动连接。
- **标准请求体**：`{"jsonrpc": "2.0", "id": 1, "method": "engine.query", "params": {...}}`。

### 5.2 全量 111 个 OpenRPC 方法目录

按子系统分组（来自 `openrpc_document()`，OpenRPC 版本 `1.3.2`，`info.version` 对应 `0.7.8`）：

| 子系统 | 方法名 (`method`) |
| --- | --- |
| **自省发现 (2)** | `rpc.discover` · `rpc.openrpc` |
| **核心命令与查询 (3)** | `engine.exec` · `engine.batch` · `engine.query` |
| **渲染、录屏与统计 (9)** | `engine.render_shot` · `engine.render_turn` · `engine.render_passes` · `engine.render_record_start` · `engine.render_record_stop` · `engine.render_record_status` · `engine.render_record_clip` · `engine.render_stats` *(含 `gpu_timestamps_enabled`、`gpu_total_ms`、`gpu_pass_timings`、`gpu_pool` 显存/实例/Cluster 明细与 `spxg_streaming` 流式遥测)* · `engine.render_debug_sheet` |
| **Agent Harness、Luau PTC、工作流、布光、DI 调色与只读检视 (21)** | `engine.state_graph` · `engine.verify_scene` · `engine.layout_solve` · `engine.inspect_entity_sheet` · `engine.inspect_id_map` · `engine.inspect_health` · `engine.ptc_run` · `engine.tool_search` · `engine.tool_describe` · `engine.scene_validate` · `engine.harness_monitor` · `engine.harness_set_scope` · `engine.harness_focus_entity` · `engine.harness_workflow` · `engine.lighting_lookdev_rig` · `engine.lighting_audit` · `engine.lighting_rig_preset` · `engine.color_scopes` · `engine.color_grading_audit` · `engine.color_lut` · `engine.color_look_preset` |
| **物理、地形与化学 (3)** | `engine.physics_stats` · `engine.terrain_export_heightmap` · `engine.chem_export_heatmap` |
| **资产、涂装与精灵 (6)** | `engine.asset_export` · `engine.asset_import` · `engine.paint_stroke` · `engine.paint_decal` · `engine.paint_clear` · `engine.sprite_extrude` |
| **导航、角色与触发器 (6)** | `engine.nav_bake` · `engine.nav_find_path` · `engine.nav_set_goal` · `engine.char_move` · `engine.char_state` · `engine.trigger_inspect` |
| **音频与离线混音 (8)** | `engine.audio_inspect` · `engine.audio_post_event` · `engine.audio_stop_all` · `engine.audio_set_rtpc` · `engine.audio_set_switch` · `engine.audio_set_state` · `engine.audio_bus_set` · `engine.audio_bounce_wav` |
| **增强输入与回放 (6)** | `engine.input` · `engine.input_inspect` · `engine.input_context` · `engine.input_gamepad` · `engine.input_rebind` · `engine.input_replay` |
| **结构化日志 (6)** | `engine.log_summary` · `engine.log_query` · `engine.log_context` · `engine.log_mark` · `engine.log_config` · `engine.log_assert` |
| **调试、剖析与诊断包 (5)** | `engine.debug_cvar` · `engine.debug_draw` · `engine.debug_profile` · `engine.debug_trace_export` · `engine.debug_bundle` |
| **样条曲线 (3)** | `engine.spline_inspect` · `engine.spline_sample` · `engine.spline_closest_point` |
| **VFX 与接触矩阵 (7)** | `engine.vfx_spawn` · `engine.vfx_inspect` · `engine.vfx_reload` · `engine.contact_emit` · `engine.contact_inspect` · `engine.contact_resolve_surface` · `engine.contact_reload` |
| **3D 风场 (3)** | `engine.wind_inspect` · `engine.wind_sample` · `engine.wind_impulse` |
| **虚拟相机与定序器 (9)** | `engine.cam_list` · `engine.cam_set_active` · `engine.cam_blend` · `engine.seq_inspect` · `engine.seq_play` · `engine.seq_pause` · `engine.seq_stop` · `engine.seq_scrub` · `engine.seq_validate` |
| **像素 UI (3)** | `engine.ui_inspect` · `engine.ui_click` · `engine.ui_set_text` |
| **Luau 脚本 (4)** | `engine.script_check` · `engine.script_reload` · `engine.script_logs` · `engine.script_run` |
| **Prefab、场景与样式 (7)** | `engine.prefab_create` · `engine.prefab_instantiate` · `engine.scene_new` · `engine.scene_load` · `engine.scene_save` · `engine.camera_set` · `engine.style_set` |

---

## 6. 类型化命令与查询总线 (`engine-command`)

所有变更均经过统一的 `EngineCommand`（支持 Undo/Redo 历史栈与 `CommandReceipt` 回执），只读检索均经过 `EngineQuery`。序列化标签均为 `#[serde(tag = "type", rename_all = "snake_case")]`。

### 6.1 核心辅助类型
- `CommandSource`：`ui` | `cli` | `rpc` | `replay`
- `CameraPreset`：`isometric` | `perspective` | `front` | `top` | `side`
- `SimControl`：`edit` | `play` | `pause` | `stop`
- `CapabilityScope`：`read_only` | `lighting_author` *(v0.6.3 新增：锁定场景几何体，仅允许 5 类光源、`splax_lookdev_probe` 标定球、`RenderSettings`、`Camera`、检查点与几何受保护的 `engine.ptc_run`)* | `scene_author` | `script_author` | `full_control`
- `CameraPatch`：10 个可选字段（`target`, `yaw`, `pitch`, `distance`, `fov_y_deg`, `ortho_half_height`, `projection`, `pixel_snap`, `auto_turntable`, `turntable_speed`）
- `RenderSettingsPatch`：支持 `style_preset`（`"none_pbr"` / `"desktop_realistic"`, `"web_mobile"`, `"pixel"`, `"oil"`, `"impasto"`, `"watercolor"`, `"anime_cel"`）及 `RenderSettings` 全部一级字段与子结构增量补丁（含 `use_compact_32b_static`、`lod` [`LodSettings`]、`sun_intensity`、`sh_max_degree`、`sh_strength`、`lighting` [含 `rt_glossy_reflections`/`rt_glossy_max_roughness`/`restir_di_enabled`/`split_shading_normal`/`specular_aa_strength`]、`color`、`post` [含 `upscaler_mode`/`dof`]、`volumetric_fog` [含 `start_distance`/`start_fade_distance`]、`painterly`、`glyph_ascii` 与 `debug_config`）
- `CommandReceipt`：`{ command_id, source, label, dirty_bits, affected_entity, message }`
- `HistoryEntryInfo`：`{ id, source, label, undoable }`

### 6.2 `EngineCommand` 变更指令分类

| 领域 | 指令 (`type` 值，snake_case) |
| --- | --- |
| 场景与实体 | `load_preset`, `load_scene_doc`, `spawn_entity`, `patch_entity`, `delete_entity`, `rebake_sdf` |
| 相机、样式与模拟 | `set_camera`, `set_camera_preset`, `frame_camera`, `set_render_settings`, `select_palette`, `set_palette_swatch`, `set_sim_control`, `step_sim`, `apply_impulse` |
| GAS 与脚本 | `gas_activate_ability`, `gas_cancel_abilities`, `gas_apply_effect`, `gas_add_tag`, `gas_remove_tag`, `gas_send_event`, `script_reload` |
| 动画 | `anim_play`, `anim_play_layer`, `anim_set_param`, `anim_scrub` |
| 地形与样条 | `terrain_generate`, `terrain_brush_stroke`, `terrain_add_spline`, `terrain_reclassify_biomes`, `terrain_add_trail`, `spline_set_points`, `spline_add_point`, `spline_move_point`, `spline_remove_point`, `spline_apply_to_terrain` |
| PCG、化学、破坏与涂装 | `pcg_compile_world`, `chemistry_inject`, `chemistry_step`, `destruct_carve`, `destruct_blast`, `destruct_reset`, `splat_paint_stroke`, `splat_paint_clear`, `splat_paint_set_palette`, `sprite_extrude_to_destructible` |
| 导航与角色 | `nav_bake`, `nav_set_goal`, `char_move`, `char_teleport` |
| 音频控制 | `audio_post_event`, `audio_stop_all`, `audio_set_rtpc`, `audio_set_switch`, `audio_set_state`, `audio_load_bank`, `audio_unload_bank`, `audio_bus_set`, `audio_switch_backend` |
| 历史与快照 | `undo`, `redo`, `checkpoint`, `rollback` |

### 6.3 全部 32 个只读查询 (`EngineQuery`)

| 领域 | 查询 (`type` 值) 与关键参数 |
| --- | --- |
| 场景与实体 | `scene_inspect` · `entity_list { tag }` · `entity_get { id }` · `history_list` · `schema_dump { target }` · `runtime_metrics` |
| 空间与拾取 | `sdf_eval { pos }` · `raycast { origin, dir, max_dist }` · `volume_transmittance_ray { from, to }` · `pick_pixel { px }` · `aabb_query { min, max }` |
| 相机与风格 | `camera_get` · `style_get` · `palette_list` |
| 领域系统检视 | `gas_inspect { entity }` · `anim_inspect { entity }` · `terrain_inspect { entity }` · `terrain_sample { entity, x, z }` · `pcg_inspect { entity }` · `chemistry_inspect { entity }` · `chemistry_sample { entity, x, z }` · `destruct_inspect { entity }` · `char_inspect { entity }` · `trigger_inspect { entity }` |
| 样条曲线 | `spline_inspect { entity }` · `spline_sample { entity, t, normalized }` · `spline_closest_point { entity, world_pos }` |
| 导航 | `nav_inspect { entity }` · `nav_find_path { entity, from, to, avoid_hazards }` |
| 音频与脚本 | `audio_inspect` · `audio_parse_wwise_manifest { path }` · `script_logs { limit }` |

---

## 7. `splax` CLI 与 `cargo xtask` 命令接口

### 7.1 全局参数、JSON 包装与退出码

- **全局参数**：`--json`（stdout 仅输出结构化 JSON，日志走 stderr）、`--attach <auto|PID|URL>`、`--token <bearer>`、`--scene <path>`、`--preset <name>`、`--in-place`、`--out <path>`、`--project <dir>`、`--timeout-ms <ms>`（默认 `30000`，覆盖 `SPLAX_IPC_TIMEOUT_MS`）。
- **JSON Envelope (`CliEnvelope`)**：
  ```json
  {
    "ok": true,
    "mode": "offline | live",
    "elapsed_ms": 12,
    "data": {},
    "error": { "code": "...", "message": "..." }
  }
  ```
- **退出码**：`0` (`OK`) · `1` (`INTERNAL`) · `2` (`VALIDATION`) · `3` (`NOT_FOUND`) · `5` (`ASSERTION_FAILED`)

### 7.2 57 个顶层 `splax` 子命令

| 分组 | 顶层子命令 | 关键子操作 / 核心亮点 |
| --- | --- | --- |
| **项目、诊断与打包** | `init`, `doctor`, `pack`, `build`, `serve`, `templates`, `run`, `studio`, `save` | `doctor --strict` 将 Splat-First 告警（`>4KB` ParamBuf、0 几何绑定 Pass、`>500` 未烘焙 SDF）升格为失败；`pack analyze` 离线依赖图/体积/分包诊断；`build --target <windows\|windows-single\|linux\|macos\|web\|xhs-minitool\|bilibili-minigame\|bilibili-h5\|android\|ios>` 默认启用可达图 Tree-Shaking、SHA-256 去重与增量缓存，支持 `--pack-mode all` / `--chunk-by-scene` / `--auto-bake-splats` / `--dry-run` / `--report` / `--no-cache` / `--embed-pak`；离线 CLI/MCP 支持向上自动发现项目根目录并绑定项目 VFS |
| **场景、Prefab 与资产** | `scene`, `prefab`, `asset`, `sdf`, `volume`, `paint`, `sprite` | `scene validate`（`SceneIntegrity` + `ResourceBudget`）；`scene bake-splats` 离线批量烘焙 SDF/CSG 至 `.spz`/`.splat`/`.ply`；`scene build-hlod` 离线增量内容哈希场景 HLOD 代理烘焙与清单写回；`asset convert` 支持脏网格修复（`--fix-winding` / `--recompute-normals` / `--ignore-normal-map`）及逐材质权重/覆盖率保底/Blend 裁剪（`--material-weight` / `--coverage-floor` / `--blend-cutoff`）；`asset depth-to-splat` 支持 `--normal-map` / `--normal-space` / `--normal-flip-y` / `--semantic-mask`；`asset import --as-destructible --link-vox`；`asset bake-script` |
| **Agent Harness、工作流、PTC、布光、DI 调色与 MCP** | `layout`, `verify`, `inspect`, `pipeline`, `ptc`, `workflow`, `harness`, `lighting`, `color`, `mcp` | `ptc run`（L2.5 沙箱 Luau Authoring PTC 原子事务 + `--dry-run`）；`workflow list\|init\|status\|attach\|approve\|advance\|rework\|override\|export-template`（严格 2D 画布工作流门禁与自动返工循环）；`harness open`（启动独立 `splax-harness` 桌面窗口）；`lighting lookdev-rig (spawn\|remove\|status) / audit / rig (save\|apply\|list)`；`color scopes / audit / lut (import\|clear\|export\|inspect) / look (save\|apply\|list)`；`layout solve`；`verify --checks fast\|all`；`inspect state-graph\|entity-sheet\|id-map\|compare\|health`；`pipeline ...`；`mcp serve`（33 个 SSOT 工具 + 7 个资源） |
| **渲染、相机与风格** | `render`, `camera`, `style`, `cam`, `seq` | 截图/转盘 (`render`)、49 调试视图（含 `--pass world-rc`、`--pass lod-level`、`--pass hlod-clusters`；离线渲染在开启 Surfel/World RC GI 时自动执行预热帧收敛）、虚拟相机融合 (`cam`)、嵌套定序器 (`seq`) |
| **脚本与实时连接** | `script`, `rpc`, `instances`, `history`, `schema`, `runtime`, `query` | `script check`（语法 + `splax.d.luau` SSOT SDK 符号校验与 `did_you_mean`） / `script test --frames <N>`（多帧无头 60Hz 试玩门禁） / `script types` / `script run` / `script reload`；`rpc discover` 输出 OpenRPC 1.3.2 |
| **物理、环境与世界** | `physics`, `terrain`, `pcg`, `chem`, `wind`, `destruct`, `spline` | MLS-MPM (`physics`)、2.5D 地形 (`terrain`)、PCG (`pcg`)、化学场 (`chem`)、3D 风场 (`wind`)、体素破坏 (`destruct`)、样条 (`spline`) |
| **玩法、VFX 与交互** | `gas`, `anim`, `nav`, `char`, `trigger`, `audio`, `ui`, `input`, `vfx`, `contact` | 增强输入与 `.splaxreplay` 录制回放 (`input`)、接触矩阵 (`contact`)、Wwise/WAV 离线渲染 (`audio`) |
| **日志与剖析** | `log`, `debug` | Coding-Agent 增量日志游标/断言 (`log summary/query/mark/assert`)、CVar / Chrome Trace / 诊断包 (`debug bundle`) |

### 7.3 `cargo xtask` 构建与 SDK 分发编排 (`tools/xtask`)

- `cargo xtask build-template --target <windows-x64|linux-x64|macos-arm64|web-webgpu|android-arm64|ios-arm64> [--profile <release|shipping|wasm-shipping>] [--rust-target <triple>] [--android-abis arm64-v8a,x86_64] [--include-ios-sim] [--out-dir dist/templates]`
- `cargo xtask dist-engine [--version <ver>] [--profile release] [--out-dir dist/engine] [--skip-web]` — 同时分发主机二进制、SDK 声明与全量 Export Templates（含 `web_lite` / `xhs_minitool` / `bilibili_minigame` / `bilibili_h5`）
- `cargo xtask verify-templates [--dir dist/templates]` — 校验全部 Export Template 产物 SHA-256 清单
- `cargo xtask build-luau-wasm --luau-src <path> [--out-dir templates/web_shell]` — 通过 Emscripten 编译 C++20 Luau WASM Sidecar

---

## 8. 原生 C-ABI 扩展接口

### 8.1 Native Extension Plugin C-ABI v2 (`native/plugin_capi/splax_plugin_capi.h`)

游戏项目可将编译后的原生动态库放置于 `<project_root>/plugins/<os>-<arch>/`，实现 FMOD、Steamworks、EOS、自定义网络库或渲染参数推流，**无需修改或重编 SplaX 引擎二进制**。

- **ABI 版本宏**：`#define SPLAX_PLUGIN_ABI_VERSION 2u`
- **插件元信息 (`SplaxPluginInfo`)**：`{ uint32_t abi_version; const char* name; const char* version; const char* author; }`
- **宿主机回调表 (`SplaxHostApi`，共 8 个回调)**：
  - 日志：`log_info(const char*)`、`log_warn(const char*)`、`log_error(const char*)`
  - 事件总线：`int32_t emit_bus_event(const char* topic, const char* json_payload)`（派发到 Luau `ctx.bus`）
  - **ABI v2 安全队列化渲染/纹理/点云扩展回调（不暴露裸 `wgpu` 句柄）**：
    - `int32_t register_render_graph(const char* ron_spec_utf8)`
    - `int32_t set_render_param(const char* graph_name, const char* buffer_name, const float* values, uint32_t float_count)`
    - `int32_t upload_texture_rgba8(const char* slot_name, uint32_t width, uint32_t height, const uint8_t* rgba_ptr, uint32_t byte_len)`
    - `int32_t patch_splat_slice(uint64_t entity_id, uint32_t offset, const void* splat64_ptr, uint32_t splat_count)`
- **动态库必须导出的 6 个入口符号 (`SPLAX_PLUGIN_EXPORT`)**：
  1. `uint32_t splax_plugin_abi_version(void);`
  2. `int32_t splax_plugin_describe(SplaxPluginInfo* out_info);`
  3. `int32_t splax_plugin_init(const SplaxHostApi* host, const char* project_root_utf8);`
  4. `void splax_plugin_tick(float dt_seconds, uint32_t is_playing);`
  5. `void splax_plugin_on_event(const char* topic_utf8, const char* json_payload_utf8);`
  6. `void splax_plugin_shutdown(void);`

### 8.2 Native Wwise Bridge C-ABI v1 (`native/wwise_capi/splax_wwise_capi.h`)

基于 `%WWISESDK%` 编译生成 `splax_wwise.dll` / `libsplax_wwise.so` / `libsplax_wwise.dylib`，放置在可执行文件同级目录（或通过 `SPLAX_WWISE_BRIDGE_PATH` 指定）即可免重编接管 Wwise 音频管线。

- **ABI 版本宏**：`#define SPLAX_WWISE_ABI_VERSION 1u`
- **核心结构体**：
  - `SplaxWwiseCallbackEvent` (`kind`: `1=EndOfEvent`, `2=Marker`, `3=MusicSyncBeat`, `4=MusicSyncBar`; `playing_id`, `game_obj_id`, `marker_hash`)
  - `SplaxWwiseRoomParams` (`room_id`, `aux_bus_id`, `reverb_level`, `wall_occlusion`, `front[3]`, `up[3]`, `keep_registered`)
  - `SplaxWwisePortalParams` (`portal_id`, `front_room_id`, `back_room_id`, `center[3]`, `front[3]`, `up[3]`, `extent[3]`, `enabled`)
- **全部 26 个 C-ABI 导出函数 (`SPLAX_WWISE_API`)**：
  - 生命周期 (4)：`splax_wwise_abi_version`、`splax_wwise_init`、`splax_wwise_term`、`splax_wwise_render_audio`
  - SoundBank (3)：`splax_wwise_set_base_path`、`splax_wwise_load_bank`、`splax_wwise_unload_bank`
  - GameObject 与空间坐标 (4)：`splax_wwise_register_game_obj`、`splax_wwise_unregister_game_obj`、`splax_wwise_set_default_listeners`、`splax_wwise_set_position`
  - 播控、参数与遮挡 (8)：`splax_wwise_post_event`、`splax_wwise_stop_playing_id`、`splax_wwise_stop_all`、`splax_wwise_set_rtpc_value`、`splax_wwise_set_switch`、`splax_wwise_set_state`、`splax_wwise_post_trigger`、`splax_wwise_set_obstruction_occlusion`
  - SpatialAudio 房间/门户/几何 (6)：`splax_wwise_set_room`、`splax_wwise_remove_room`、`splax_wwise_set_portal`、`splax_wwise_remove_portal`、`splax_wwise_set_game_obj_in_room`、`splax_wwise_set_geometry`
  - 回调轮询 (1)：`splax_wwise_poll_callbacks`

---

## 9. Agentic 3D 建模管线、Stdio MCP Server 与三层记忆接口

> 详细 SOP 与组件选型决策树见 [AGENT_MODELING_SKILL.md](./AGENT_MODELING_SKILL.md) 与 [`.splax/skills/splax-modeling/SKILL.md`](../.splax/skills/splax-modeling/SKILL.md)。

### 9.1 Stdio MCP Server (`splax mcp serve`)

- **传输协议**：标准换行分隔 JSON-RPC 2.0 over stdin/stdout（日志严格走 stderr），支持 `initialize`、`ping`、`tools/list`、`tools/call`、`resources/list`、`resources/read`。
- **双模运行**：
  - 实时联动 Studio：`splax --attach auto mcp serve`
  - 离线无头模式：`splax --scene <path.ron> mcp serve` 或 `splax --preset <name> mcp serve`
- **暴露的 33 个 SSOT `ToolRegistry` MCP 工具 (`mcp_tools_manifest()`)**：

| 分类 | 工具名 (`name`) | 关键参数与职责 |
| --- | --- | --- |
| **渐进式发现与自省 (2)** | `splax_tool_search` | `{ query, domain?, limit=10 }` — 按关键词检索工具与 66 个 ECS 组件 `type_id` |
| | `splax_describe` | `{ kind="tool"\|"component"\|"ptc", name }` — 返回权威 `schemars` JSON Schema 与 `minimal_example` |
| **沙箱 Luau PTC 与批量执行 (2)** | `splax_ptc_luau` | `{ script, dry_run=false, label? }` — L2.5 沙箱 Luau Authoring PTC（单次原子事务，16 MB RAM / 500k 指令 / 500 实体预算） |
| | `splax_exec_batch` | `{ commands, dry_run=false }` — 在单一可撤销事务中执行批量 `EngineCommand` |
| **只读结构与视觉观测 (5)** | `splax_state_graph` | 输出紧凑 `SceneStateGraph`（实体、世界 AABB、`ArchBuild` 插槽与推断 `on_top_of` 关系） |
| | `splax_inspect_entity_sheet` | `{ entity, out, tile_w=320, tile_h=240, isolate=false }` — 渲染 2×2 `FRONT/RIGHT/TOP/ISO` 米制标尺四视图（绝不改动 `MainCamera`） |
| | `splax_inspect_id_map` | `{ out, width=640, height=360 }` — 渲染着色画面 + 彩色 `#ID` 投影标签 PNG 与 JSON 图例 |
| | `splax_inspect_compare` | `{ before, after, out }` — 生成 `BEFORE \| AFTER \| DIFF` 三联对比图并返回 RMSE / PSNR |
| | `splax_render_health` | `{ width=480, height=270 }` — 联合 `Final` 亮度/过曝统计与 `NanInfDetector` 异常像素检测 |
| **确定性完整性校验与约束求解 (3)** | `splax_scene_validate` | 校验 `SceneIntegrity`（幽灵组件、缺失 `res://`、NaN/零缩放、层级环）与 `ResourceBudget` |
| | `splax_verify_scene` | `{ checks="fast", float_tol=0.15, max_pen=0.08, record_checkpoint? }` — 确定性门禁并输出 0–100 得分与修复建议 |
| | `splax_layout_solve` | `{ constraints, locked_entities?, iterations=8 }` — 迭代投影求解空间约束并严格遵守人工锁 |
| **可撤销场景变更、保存与回滚 (6)** | `splax_spawn_entity` | `{ blueprint }` — 基于 `EntityBlueprint` 严格校验生成实体（可 Undo） |
| | `splax_patch_entity` | `{ id, patch, merge_components=true, force=false }` — RFC-7396 原子合并补丁（默认拒绝改动已锁定实体） |
| | `splax_delete_entity` | `{ id }` — 删除实体（拒绝删除已锁定实体） |
| | `splax_save_scene` | `{ out? }` — 持久化当前场景至磁盘 |
| | `splax_checkpoint` | `{ name }` — 创建持久化命名检查点（`.splax/runs/<id>/checkpoints/`） |
| | `splax_rollback` | `{ name }` — 一键回滚至指定检查点 |
| **可扩展 2D 画布工作流 (5)** | `splax_workflow_list` | 列出内置（`modeling_strict`, `gameplay_feature`, `lighting_cinematic`, `color_grading_di`）与 `.splax/workflows/*.workflow.json` 自定义模板及当前运行摘要 |
| | `splax_workflow_init` | `{ template="modeling_strict", goal, requirements?, style? }` — 初始化严格门禁工作流运行 |
| | `splax_workflow_status` | 查看当前节点、有效 `CapabilityScope`、已挂载参考图/产物、出口门禁与未解决 `ReworkTicket` |
| | `splax_workflow_attach_artifact` | `{ node?, kind, title, path?, text? }` — 为工作流画布卡片挂载 `design_doc`/`reference_image`/`viewport_capture` 等产物 |
| | `splax_workflow_advance` | `{ approve?, override_reason? }` — 评估出口门禁并推进至下一节点（失败自动触发 `OnFailRework` 返工） |
| **电影级布光、Lookdev 校准与 AOV 检视 (4)** | `splax_lighting_audit` | `{ hero_entities?, color_script_path?, max_enabled_lights=32, max_shadow_casters=6, require_lookdev_removed=false }` — 执行风格无关 Film+Game Lighting QC（NaN/死帧安全、光源/阴影/Froxel 复杂度预算、18% 灰球光比校准、主体对比度分离与色稿统计漂移提示） |
| | `splax_lighting_lookdev_rig` | `{ action: "spawn"\|"remove"\|"status", target_entity?, radius=0.32 }` — 在主体附近生成、移除或检查临时 Lookdev 校准标定球（18% 漫反射灰球 + 镜面铬球，标记 `splax_lookdev_probe`） |
| | `splax_lighting_rig_preset` | `{ action: "save"\|"apply"\|"list", id?, name?, description?, tags? }` — 保存、应用或列出 `.splax/memory/light_rigs/<id>.lightrig.json` Master Light Rig 预设（仅含灯光与渲染/调色设置，不触碰场景几何体） |
| | `splax_render_debug_sheet` | `{ preset="lighting"\|"gi"\|"material", out, tile_w=320, tile_h=180 }` — 渲染 3×3 AOV 诊断拼图 PNG（`lighting` 含 `FalseColorExposure` 与 `LightComplexity`） |
| **DI 调色、示波器与 `.cube` 3D LUT (4)** | `splax_color_scopes` | `{ out, width=640, height=360 }` — 渲染 2×2 广播/DI 示波器 PNG（Luma Waveform 0–100 IRE、RGB Parade、含肤色 I-Line 的 Vectorscope、RGB+Luma 直方图）并返回精确数值遥测 |
| | `splax_color_grading_audit` | `{ ref_still? }` — 风格无关 DI 调色质检（NaN/Inf、单通道色域裁剪、动态范围塌陷、RGB Parade 三段平衡、Vectorscope 饱和度与参考剧照漂移） |
| | `splax_color_lut` | `{ action: "import"\|"clear"\|"export"\|"inspect", path?, intensity=1.0, domain="srgb_display"\|"linear_working", title? }` — 双向 Iridas/DaVinci `.cube` 3D LUT 导入（直接烘焙进 32³ GPU LUT 零像素开销）、清除、导出（33³）与元信息检查 |
| | `splax_color_look_preset` | `{ action: "save"\|"apply"\|"list", id?, name?, description?, tags? }` — 保存、应用或列出跨镜头复用的 DI Look Preset（不改动几何体与光源） |
| **管线会话与长期记忆 (2)** | `splax_pipeline_status` | 读取当前 `.splax/runs/active.json` 统一 `HarnessSession` 状态与 `FeatureContract` |
| | `splax_memory_search` | `{ query, limit=5 }` — 检索 `.splax/memory/` 已验证建模配方与历史排错经验 |

- **暴露的 7 个 MCP 资源 (`resources/read`)**：
  - `splax://skill/core` (`text/markdown`)：SplaX Agent-Native 核心协议、渐进发现与 Luau PTC 指南
  - `splax://skill/modeling` (`text/markdown`)：SplaX 6 阶段建模 SOP 与组件决策树
  - `splax://skill/gameplay` (`text/markdown`)：SplaX Luau 玩法编写与多帧无头试玩 SOP
  - `splax://skill/lighting` (`text/markdown`)：SplaX Film + Game 电影级分层打光 SOP、`LightingAuthor` 规范与 Lookdev QC 指南
  - `splax://skill/color-grading` (`text/markdown`)：SplaX DI 电影级调色 SOP、示波器判读、`.cube` 3D LUT 与 Look Preset 指南
  - `splax://session/active` (`application/json`)：当前活跃 `HarnessSession` 与 `FeatureContract` 快照
  - `splax://monitor/recent` (`application/json`)：实时 Agent 调用监控遥测与 KPI 指标

### 9.2 声明式空间约束 (`SpatialConstraint`，`engine-scene::layout_solver`)

序列化标签为 `#[serde(tag = "type", rename_all = "snake_case")]`，实体引用 `EntityRef` 支持数字 ID 或忽略大小写的名称：

| `type` | 参数字段 | 语义 |
| --- | --- | --- |
| `on_top_of` | `subject`, `support`, `offset_xz=[0,0]`, `gap=0` | 将 `subject` 底部精确贴合至 `support` 顶部表面 |
| `ground_snap` | `subject`, `margin=0`, `fallback_y=0` | 沿 `-Y` 对齐至下方最高支撑面（零悬空） |
| `flush_against` | `subject`, `target`, `face` (`pos_x`/`neg_x`/`pos_y`/`neg_y`/`pos_z`/`neg_z`), `gap=0` | 贴紧目标 AABB 指定朝向面 |
| `snap_socket` | `subject`, `subject_socket`, `target`, `target_socket`, `align_rotation=false` | 对齐 `ArchBuildComp` 命名插槽或通用六面插槽（`top`/`bottom`/`left`/`right`/`front`/`back`） |
| `facing` | `subject`, `target`, `lock_pitch=true` | 旋转 `subject` 使其 `+Z` 朝向 `target` |
| `min_clearance` | `a`, `b`, `min_dist` | 强制两实体 AABB 间保留最小水平净距（消除穿模） |
| `keep_inside_bounds` | `subject`, `container`, `margin=0` | 将 `subject` 水平范围限制在容器 AABB 内部 |
| `distribute_along_spline` | `subjects`, `spline`, `align_tangent=true`, `start_t=0`, `end_t=1` | 沿 `SplineComp` 弧长均匀排布实体序列 |

### 9.3 多级确定性验证器 (`engine-scene::verifier`) 与渲染健康检查

- **`VerifyCheckKind`**（默认 `fast` 启用前 5 项毫秒级检查，`all` 额外启用第 6 项）：
  1. `geometry`：空/0-splat 实体、NaN/Inf 变换与异常缩放检查
  2. `support`：实体底部相对支撑面悬空高度检测（默认容差 `float_tolerance_m = 0.15`）
  3. `clearance`：实体间实质穿模体积检测（默认容差 `max_penetration_m = 0.08`，自动豁免同 `CsgGroup` 内部子节点）
  4. `connectivity`：父子复合组件脱节检测（如顶盖/檐口与主体分离）
  5. `scale_proportion`：场景及实体尺度异常与总 splat 预算告警
  6. `physics_stability`：可选/终审阶段物理稳定性探针
- **`RenderHealthReport`**（`engine-render::observability::analyze_rgba_render_health`）：输出 `mean_luma`、`overexposed_pct`、`underexposed_pct`、`nan_alert_pixels`、`healthy` 与 `diagnosis`。
- **`LightingQcReport`**（`engine-render::observability::evaluate_lighting_qc`）：面向 Film + Game 布光工作流的风格无关灯光质检报告，联合评估 `render_health`、`light_complexity_hotspot_pct`（Froxel 热点密度）、`rig_audit`（启用光源数、阴影投射数、Lookdev 探针残留与退化/重叠光源）、`grey_ball`（18% 灰球 Key-to-Fill 光比与高光裁剪）、`subject_separations`（前景主体与背景亮度分离度）及 `color_script_drift`（色稿参考分布漂移建议）。

### 9.4 有状态管线与三层记忆 (`crates/engine-pipeline/`)

- **6 阶段建模状态机 (`PipelineStage`)**：`intake` → `blockout` → `geometry_assembly` → `lookdev_surface` → `verify_polish` → `finalize_curate`。
- **6 阶段电影级布光工作流 (`lighting_cinematic`)**：`color_script` → `baseline_lookdev` → `master_key` → `atmosphere_grading` → `verify_dailies` → `finalize_rig`（结合 `CapabilityScope::LightingAuthor` 锁定几何体、`OnFailRework` 自动返工循环、3×3 AOV Dailies 验收与 Lookdev 校准球清理门禁）。
- **7 阶段 DI 调色工作流 (`color_grading_di`)**：`look_brief` → `color_pipeline_base` → `primary_balance` → `creative_look` → `optical_finishing` → `scopes_qc_screening` → `finalize_look`（结合 2×2 广播示波器面板 `tool_scopes_deck`、双向 `.cube` LUT 面板 `tool_cube_lut_deck` 与 Look Preset 固化）。
- **持久化文件契约（与独立桌面端 `splax-harness` 实时/离线同步）**：
  - `.splax/runs/<run_id>/session.json` & `.splax/runs/active.json`：存储 `HarnessSession`、`WorkflowRun`、`FeatureContract`、阶段快照历史、`locked_entities`（MUSE 防退化人工实体锁）、`human_pins`（人类空间批注 `SpatialPinNote`）、Best-of-K 候选分支 `branches` 与最佳验证检查点；同目录下追加写入 `trajectory.jsonl` 事件流与持久化 `checkpoints/*.ron`。
  - `.splax/workflows/*.workflow.json`：用户自定义可扩展 2D 画布工作流模板（与内置 `modeling_strict` / `gameplay_feature` / `lighting_cinematic` / `color_grading_di` 一同被 `splax-harness` 和 `splax workflow list` 发现）。
  - `.splax/memory/recipes/<id>.recipe.json`：已验证可复用的实体蓝图与约束配方（`ModelingRecipe`）。
  - `.splax/memory/light_rigs/<id>.lightrig.json`：*(v0.6.3 新增)* 可跨镜头复用的 `MasterLightRigPreset`（捕获非 Lookdev 光源实体与完整曝光/调色/雾效/GI `RenderSettings`，在单个可撤销事务中安全应用而不改动几何体）。
  - `.splax/memory/lessons.jsonl`：结构化排错经验库（`DiagnosticLesson`，首次访问自动初始化 6 条 SplaX 内置高频经验）。
