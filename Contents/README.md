# SplaX 测试场景说明文档总索引

本目录汇总了 SplaX 引擎 `scenes/` 下全部 **32 个测试与展示场景** 的技术说明、实体组件清单、Studio 手工验收步骤与自动化回归测试命令。

> **在 SplaX Studio 中使用提示**
> - 在 `Content Drawer`（`Ctrl+Space`）左侧 Favorites 中点击 `Contents` 即可浏览全部文档；文档中的 `res://scenes/...` 链接可直接点击加载场景，`res://scripts/...` 链接可在 `Asset Viewer` 中直接查看脚本。
> - 将 `Asset Viewer` 拖至右侧与 `Viewport` 并排分屏后，通过顶栏 `Labs (26)` 切换任意测试场景时，项目脚本 [scene_doc_sync.luau](res://scripts/editor/scene_doc_sync.luau) 会自动将当前打开的场景文档标签静默同步为新场景对应说明，且不抢占视口焦点。

---

## 一、Core & Authoring（核心管线与内容创作，4 个）

| 场景名称 | 场景文件 | 说明文档 | 核心验证模块 |
|---|---|---|---|
| Floating Island | [floating_island.ron](res://scenes/floating_island.ron) | [floating_island.md](res://Contents/scenes/floating_island.md) | SDF/CSG 烘焙、Pixel-GS 渲染、热重载、基础动画发射器 |
| Retro Monolith | [retro_monolith.json](res://scenes/retro_monolith.json) | [retro_monolith.md](res://Contents/scenes/retro_monolith.md) | JSON `SceneScript` 兼容加载、PICO-8 调色板、发射器粒子 |
| Footprint Showcase | [footprint_showcase.ron](res://scenes/footprint_showcase.ron) | [footprint_showcase.md](res://Contents/scenes/footprint_showcase.md) | 8×4 SDF Footprint Atlas（8 种像素笔触形态对比） |
| Authoring Showcase | [authoring_showcase.ron](res://scenes/authoring_showcase.ron) | [authoring_showcase.md](res://Contents/scenes/authoring_showcase.md) | 高级 SDF 造型、Splat 表面笔刷涂装、2D Sprite 2.5D 挤出 |

## 二、Rendering & Volumetric（渲染光照与实时体积雾，7 个）

| 场景名称 | 场景文件 | 说明文档 | 核心验证模块 |
|---|---|---|---|
| Painterly Impasto Showcase | [painterly_impasto_showcase.ron](res://scenes/painterly_impasto_showcase.ron) | [painterly_impasto_showcase.md](res://Contents/scenes/painterly_impasto_showcase.md) | Painterly 3.0 媒介分化（Oil / Impasto / Watercolor）、可分离 ETF 张量滤波、3 层 3D 锚定可见表面笔触播种、轮廓外溢保护、浮雕光照与手绘墨线/画框 |
| PBR & Multi-Light Showcase | [pbr_lighting_showcase.ron](res://scenes/pbr_lighting_showcase.ron) | [pbr_lighting_showcase.md](res://Contents/scenes/pbr_lighting_showcase.md) | PBR 多着色模型（金属/清漆/次表面/植被/自发光/丝绒）与 5 类光源（含解析 LTC 面光源 `Rect`/`Disk`/`Tube`、纹理/视频与可见发光体，以及聚光 Gobo 投影） |
| Smolder Volumetric Showcase | [smolder_volumetric_showcase.ron](res://scenes/smolder_volumetric_showcase.ron) | [smolder_volumetric_showcase.md](res://Contents/scenes/smolder_volumetric_showcase.md) | Smolder 6 阶段实时体积光/雾、流体火盆烟雾、潜行 LOS 遮挡 |
| Dual-Track Volumetric Showcase | [dual_track_volumetric_showcase.ron](res://scenes/dual_track_volumetric_showcase.ron) | [dual_track_volumetric_showcase.md](res://Contents/scenes/dual_track_volumetric_showcase.md) | 双轨体积对比：Track A Froxel 体积网格 vs Track B 原生体积高斯 |
| Intel New Sponza Pixel Showcase | [sponza_showcase.ron](res://scenes/sponza_showcase.ron) | [sponza_showcase.md](res://Contents/scenes/sponza_showcase.md) | Intel 5 包 glTF→3DGS SPXG 3.92M 点像素风格化展示、昼夜预设、PCSS、VolFog `start_distance` |
| Cornell Box GI & PBR Showcase | [cornell_box_showcase.ron](res://scenes/cornell_box_showcase.ron) | [cornell_box_showcase.md](res://Contents/scenes/cornell_box_showcase.md) | 纯封闭零天光 RectLight 基准盒、红绿多弹跳溢色、32-bit Contact AO 与镜面/清漆球切换 |
| Amazon Lumberyard Bistro Showcase | [bistro_showcase.ron](res://scenes/bistro_showcase.ron) | [bistro_showcase.md](res://Contents/scenes/bistro_showcase.md) | 4.23M 点巴黎街景与酒馆室内、BC7 DDS/SpecGloss 导入、36 盏聚类点光源、昼夜与 SSR |

## 三、World, Terrain & Physics（物理、地形、水体、化学与程序化世界，10 个）

| 场景名称 | 场景文件 | 说明文档 | 核心验证模块 |
|---|---|---|---|
| MPM 6-Material Playground | [mpm_playground.ron](res://scenes/mpm_playground.ron) | [mpm_playground.md](res://Contents/scenes/mpm_playground.md) | 统一 6 材质 MLS-MPM（弹性/刚体/运动学/沙/雪/流体）+ 布料与风场 |
| MPM Stress Lab | [mpm_stress_lab.ron](res://scenes/mpm_stress_lab.ron) | [mpm_stress_lab.md](res://Contents/scenes/mpm_stress_lab.md) | 全材质高压舱、可撕裂布料、4 类力场（旋涡/爆炸/重力区/强风） |
| Terrain Valley | [terrain_valley.ron](res://scenes/terrain_valley.ron) | [terrain_valley.md](res://Contents/scenes/terrain_valley.md) | 高度场地形笔刷雕刻、CSG 拱门、地形流体河道、角色与 MPM 交互 |
| Living World (Integrated) | [living_world.ron](res://scenes/living_world.ron) | [living_world.md](res://Contents/scenes/living_world.md) | 全系统集成：PCG 地形 + 化学反应场 + 可破坏体素建筑 + 元素技能 |
| Chemistry & Destruct Lab | [chemistry_destruct_lab.ron](res://scenes/chemistry_destruct_lab.ron) | [chemistry_destruct_lab.md](res://Contents/scenes/chemistry_destruct_lab.md) | 5 舱模块化 `TerrainComp` 元素化学台面（火/油/水/冰/电/风/焦土再生、绝缘断口架桥、GAS 状态假人）与体素破坏硬度/悬臂锚点坍塌 |
| PCG Biomes Lab | [pcg_biomes_lab.ron](res://scenes/pcg_biomes_lab.ron) | [pcg_biomes_lab.md](res://Contents/scenes/pcg_biomes_lab.md) | 多生态区 PCG 世界图编译、地形生成与程序化物件散布 |
| Wind Field Lab | [wind_field_lab.ron](res://scenes/wind_field_lab.ron) | [wind_field_lab.md](res://Contents/scenes/wind_field_lab.md) | 战神式 3D 欧拉风场、6 类 Wind Motors、植被弹簧阻尼圆弧弯曲、MPM 战旗/雪、VFX 飘叶与风丝、化学热上升气流 |
| Water Showcase 1: Ocean Coast | [water_ocean_coast.ron](res://scenes/water_ocean_coast.ron) | [water_ocean_coast.md](res://Contents/scenes/water_ocean_coast.md) | 512×512 `GpuClipmapSplats` 海岸地形、3-Cascade JONSWAP FFT 海浪、Yuksel Wave Particles、巡航浮力艇 Kelvin 尾迹与海风耦合 |
| Water Showcase 2: River & Waterfall | [water_river_waterfall.ron](res://scenes/water_river_waterfall.ron) | [water_river_waterfall.md](res://Contents/scenes/water_river_waterfall.md) | `Spline3D` 陡坡河流 Dual-Phase FlowMap、4 阶段自由落体瀑布、瀑布后发光水晶+营火洞穴折射、深潭 Wave Particles 与水雾 |
| Water Showcase 3: Night Canal SSR | [water_night_canal.ron](res://scenes/water_night_canal.ron) | [water_night_canal.md](res://Contents/scenes/water_night_canal.md) | 夜间深色运河 Hi-Z SSR、Visible LTC 面光源霓虹与簇点光源倒影、石拱桥湿润岸线、4 种风格化管线统一渲染 |

## 四、Motion, VFX & Cinematics（动画、曲线、特效与过场，5 个）

| 场景名称 | 场景文件 | 说明文档 | 核心验证模块 |
|---|---|---|---|
| Anim Showcase | [anim_showcase.ron](res://scenes/anim_showcase.ron) | [anim_showcase.md](res://Contents/scenes/anim_showcase.md) | 骨骼层次、武器挂点 `bone_socket`、蒙皮史莱姆、动画与 GAS 联动 |
| Curve & Spline Lab | [curve_spline_lab.ron](res://scenes/curve_spline_lab.ron) | [curve_spline_lab.md](res://Contents/scenes/curve_spline_lab.md) | 4 种样条扫掠截面、地形道路塑形、3 种 `SplineFollower` 循环模式 |
| VFX & Contact Lab | [vfx_contact_lab.ron](res://scenes/vfx_contact_lab.ron) | [vfx_contact_lab.md](res://Contents/scenes/vfx_contact_lab.md) | 粒子配方发射器（世界/局部/手动）、双轨刀光拖尾、4 材质接触响应矩阵 |
| Diorama Micro-Motion & Niagara Dust Lab | [diorama_micro_motion_lab.ron](res://scenes/diorama_micro_motion_lab.ron) | [diorama_micro_motion_lab.md](res://Contents/scenes/diorama_micro_motion_lab.md) | 纯 Splat 盆景微场景 5 种 GPU 语义微动（`SemanticMotionComp`）、`gbuf_velocity` 运动矢量与 Niagara 双轨 CPU/GPU Compute 浮点粒子 |
| Cinematics Studio Lab | [cinematics_studio_lab.ron](res://scenes/cinematics_studio_lab.ron) | [cinematics_studio_lab.md](res://Contents/scenes/cinematics_studio_lab.md) | 多虚拟相机混合、轨道推车 `DollyRail`、弹簧臂防穿墙、多轨 `Sequencer` |

## 五、Gameplay, UI, Input & Audio（玩法、UI、输入与空间音频，5 个）

| 场景名称 | 场景文件 | 说明文档 | 核心验证模块 |
|---|---|---|---|
| GAS Arena | [gas_arena.ron](res://scenes/gas_arena.ron) | [gas_arena.md](res://Contents/scenes/gas_arena.md) | Gameplay Ability System、Luau 技能与受击脚本、MPM 物理联动 |
| Gameplay Arena | [gameplay_arena.ron](res://scenes/gameplay_arena.ron) | [gameplay_arena.md](res://Contents/scenes/gameplay_arena.md) | 角色控制器 KCC、台阶攀爬、触发器脚本、2.5D NavGrid 与断桥动态重寻路 |
| Snow-Spirit White Stoat Painter | [snow_stoat_painter.ron](res://scenes/snow_stoat_painter.ron) | [snow_stoat_painter.md](res://Contents/scenes/snow_stoat_painter.md) | 独立 `RunTime` 窗口、*A Short Hike* + Cinemachine 第三人称相机与调试笼、5 mm 精细 CSG 小白鼬双姿态（直立走/四肢跑）与实时 GPU 挥笔画画 |
| UI & Input Sandbox | [ui_input_sandbox.ron](res://scenes/ui_input_sandbox.ron) | [ui_input_sandbox.md](res://Contents/scenes/ui_input_sandbox.md) | 多层 `UiCanvas`、世界锚点 UI、焦点阻断、双人 Enhanced Input 与触摸输入 |
| Audio Showcase | [audio_showcase.ron](res://scenes/audio_showcase.ron) | [audio_showcase.md](res://Contents/scenes/audio_showcase.md) | 3D 空间声源、房间混响 `audio_room`、声学遮挡、水晶门声学门户与爆破开孔 |

## 六、Infra & Debug（基础架构与调试可观测性，1 个）

| 场景名称 | 场景文件 | 说明文档 | 核心验证模块 |
|---|---|---|---|
| Infra & Debug Lab | [infra_debug_lab.ron](res://scenes/infra_debug_lab.ron) | [infra_debug_lab.md](res://Contents/scenes/infra_debug_lab.md) | 父子层级/激活态传播、碰撞层掩码、Prefab 引用、CustomData、CVar 与日志探针 |

---

## 全局回归门禁命令

```powershell
# 校验全部 28 个场景均具备对应文档且被本索引收录
cargo test -p engine-runtime all_scenes_have_matching_contents_docs

# 校验全部内置 Preset 构造与 RON 无损往返
cargo test -p engine-runtime all_builtin_presets_load_and_ron_roundtrip

# 校验全部 28 个场景反序列化、GPU 装配、Play 步进、离屏渲染与 Stop 回滚
cargo test -p engine-runtime all_scenes_deserialize_roundtrip_step_render_and_rollback

# 校验全仓架构边界红线与 scripts/types/splax.d.luau 类型存根同步
cargo test -p engine-runtime workspace_engine_script_boundary_and_stub_sync_gate
```
