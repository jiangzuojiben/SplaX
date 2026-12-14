# Water Showcase 2: Spline3D River, Waterfall & Glowing Cave Refraction（样条河流、四阶段瀑布与洞穴折射）

[加载测试场景](res://scenes/water_river_waterfall.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/water_river_waterfall.ron`
- **所属分类**：World, Terrain & Physics
- **默认渲染管线**：`StylizedHdrToPixel`（支持切换 `None` / `PainterlyImpasto` / `GlyphAscii`）
- **测试目标**：
  - 验证 **`Spline3D` 变宽陡坡高山河流（`WaterKind::River`）** 的 GPU Splat 丝带发射与斜坡白水流速条纹；
  - 验证 **MLS-MPM 连续瀑布流（`WaterKind::Waterfall` -> `MAT_FLUID` + Track B Volumetric Gaussian Splats）**：`FluidEmitterGpu` 从崖顶石唇连续吐出流体粒子并经重力抛物线下落、冲击深潭后循环回收；因采用 Track B 从后向前排序的半透明体积高斯，**瀑布后方凹陷发光水晶+营火洞穴（Glowing Crystal Cave）透过半透明水帘清晰可见**；
  - 验证 **深潭（`WaterKind::Lake` Track A Splat 表面）**、3DGS 水雾粒子发射（`water_splash`）与浮木阿基米德漂浮。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与验证重点 |
|---|---|---|
| `WaterfallCanyonTerrain` | `terrain` + `River` spline | 高山峡谷阶梯地形与深潭河床（`water_mode: external_water_system`） |
| `CliffButtress_West` / `East` / `CaveBackWall` | `geo_form` (`basalt_columns`, `layered_rock`) | 玄武岩柱峭壁与岩石穹顶，围合水帘后方的暗色岩洞空间 |
| `WaterfallLipOverhang` / `CaveGrottoLedge` | `sdf`, `material` | 悬挑瀑布出水石唇与洞穴内部干燥岩台 |
| `CaveCrystalCluster_*` / `CaveCrystalGlowLight` | `geo_form` (`crystal_cluster`), `point_light` | 瀑布后方发光青紫水晶簇，穿透瀑布水帘产生彩色折射波纹 |
| `CaveCampfireLight` / `CaveCampfireEmbers` | `point_light`, `vfx_emitter`, `environment_field` | 洞内暖色营火火光与火星（与冷色水晶形成冷暖对比折射） |
| `UpperSplineRiver` | `water_body` (`river`, `Spline3D`) | 上游高山河道，顺峡谷斜坡高速汇入瀑布唇口 |
| `GrandWaterfall` | `water_body` (`waterfall`, `mpm_fluid_budget: 6144`) | MLS-MPM 连续流体瀑布 + Track B 半透明白水泡沫高斯 |
| `PlungePoolBasin` | `water_body` (`lake`, `alpine_river`) | 下游翡翠深潭 Track A `ClearCoat` Splat 水面，接收瀑布落水飞沫与湿润岸线 |
| `DriftingRiverLog` / `PlungeSplashMist` | `buoyancy`, `vfx_emitter`, `audio_source` | 深潭浮木、水花飞沫粒子与 `AmbientFountainLoop` 空间水声 |
| `MainCamera` / `Cam_CaveFrontal` / `Cam_UpperLip` | `camera` | 峡谷全貌、正面水帘水晶洞折射特写与上游河口俯瞰 |

## 3. Studio 交互与命令行验证

1. 切换至 `MainCamera` 或 `Cam_CaveFrontal`，观察**瀑布后方青色水晶簇与暖色营火透射过 MLS-MPM Track B 半透明水帘**时的光影透视；
2. 点击 **Play**，观察 `GrandWaterfall` 的 `MAT_FLUID` 粒子持续下落砸入下游 `PlungePoolBasin` 产生真实 MLS-MPM 飞沫并与水面交汇，`DriftingRiverLog` 随波晃动，同时 `PlungeSplashMist` 产生持续飞沫；

```powershell
cargo run -p splax -- --scene scenes/water_river_waterfall.ron verify --checks all
cargo run -p splax -- --scene scenes/water_river_waterfall.ron render shot --out waterfall.png --scale 1
cargo run -p splax -- --scene scenes/water_river_waterfall.ron lighting audit
```
