# PBR & Multi-Light Showcase（PBR 材质与多光源展示）

[加载测试场景](res://scenes/pbr_lighting_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/pbr_lighting_showcase.ron`
- **所属分类**：Rendering & Volumetric
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 全面验证 PBR 材质着色模型（拉丝金属、双层清漆 `ClearCoat`、玉石次表面散射 `Subsurface`、植被透光 `Foliage`、自发光 `Unlit/Emissive`、丝绒布料 `Cloth`）。
  - 验证全部 **5 种光源组件** 的同场多光源照明、软阴影、确定性 Voxel Cone AO (VCAO)、4 级 Surfel VCT + World-Space 3D RC + Hi-Z SSR 全局光照，以及解析 LTC 面光源（`Rect`/`Disk`/`Tube`、纹理/视频与可见发光体）、Spot Gobo 投影与色调映射（Tonemapper / Bloom）。
  - 验证渲染管线模式切换（`StylizedHdrToPixel` vs `PainterlyImpasto`）与 `GpuRadix` / `CpuCounting` 排序一致性。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 材质 / 光源角色 |
|---|---|---|
| `ObsidianGalleryFloor` | `sdf`, `material` | 低粗糙度黑曜石展厅地面（检验镜面反射与接触阴影） |
| `BrushedGoldSphere` | `sdf`, `material` | 拉丝黄金球体（高金属度 PBR 高光） |
| `ClearCoatLacquerOrb` | `sdf`, `material` | 清漆涂层宝珠（双层高光反射） |
| `JadeSubsurfaceCrystal` | `sdf`, `material` | 翠玉次表面散射水晶（背光透射） |
| `EmeraldFoliageCrown` | `sdf`, `material` | 翡翠枝叶冠（植被双向透光着色） |
| `NeonLanternCore` | `sdf`, `material` | 霓虹灯笼核心（高强度自发光 + Bloom 溢光） |
| `VelvetRoyalBanner` | `cloth`, `material`, `mpm_body` | 丝绒皇家旗帜（布料绒面高光 + MPM 风动） |
| `ElasticJellyCube` | `sdf`, `material`, `mpm_body` | 弹性果冻方块（Play 模式下动态光影交互） |
| `GalleryWind` | `force_field` | 展厅微风力场（驱动旗帜飘动） |
| `SunLight` / `WarmLanternPoint` / `CyanKeySpot` / `GallerySoftboxRect` / `TwilightSky` | 5 类光源 | 同场多光源照明与阴影验证 |
| `MainCamera` | `camera` | 展厅主镜头 |

## 3. Studio 交互与手工测试步骤

1. 打开 `Style & Palette` 面板，依次切换 `Pixel Art`、`Oil Painting`、`Thick Impasto`、`Watercolor` 预设，观察黑曜石地面反射、金属高光与玉石透光在不同风格下的表达。
2. 在 `Outliner` 逐个切换 5 盏光源的激活状态，检验每类光源的独立贡献与阴影表现。
3. 点击 **Play**，观察 `VelvetRoyalBanner` 飘动与 `ElasticJellyCube` 弹跳时的实时光影交互。

## 4. 关联脚本与自动化回归测试

- **关联文件**：[scenes/pbr_lighting_showcase.ron](res://scenes/pbr_lighting_showcase.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime phase5_pbr_lighting_showcase_ron_loads_renders_all_presets_and_lights
  cargo test -p engine-runtime render_sort_mode_parity_and_pbr_volumetric_scenes
  ```
