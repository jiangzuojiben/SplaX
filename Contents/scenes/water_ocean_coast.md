# Water Showcase 1: Large-Scale Clipmap Coast & FFT Ocean（大尺度海岸 Clipmap 地形与 FFT 海洋）

[加载测试场景](res://scenes/water_ocean_coast.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/water_ocean_coast.ron`
- **所属分类**：World, Terrain & Physics
- **默认渲染管线**：`StylizedHdrToPixel`（支持切换 `None` / `PainterlyImpasto` / `GlyphAscii`）
- **测试目标**：
  - 验证 **512×512 大尺度 `GpuClipmapSplats` 海岸地形**（`water_mode: external_water_system`，保留完整水下海床、近环 0.4m 采样与远景 Macro Albedo 细节解耦）；
  - 验证 **GPU Splat Clipmap 海洋 + 3-Cascade JONSWAP WebGPU FFT 海浪频谱**（`[250m, 45m, 7m]` 涌浪/中波/碎波与雅可比浪尖白沫 + 海岸 Beer-Lambert 水深吸收，全走 SplaX 3DGS Track A `SHADING_CLEAR_COAT` 管线）；
  - 验证 **Luau 巡航脚本与 MLS-MPM 尾迹耦合**：[`water_coast_patrol.luau`](res://scripts/behaviors/water_coast_patrol.luau) 驱动 `PatrolBoat` 环岛巡航并连续触发 `ctx.water.inject_wave` 流体尾迹脉冲；
  - 验证 **多探针阿基米德浮力（`BuoyancyComp`）与海风场耦合（`WindFieldComp`）**：棕榈/松树摇曳、水下分界线半淹没弯月面（Split-Line Meniscus）与 Beer-Lambert 水深吸收折射。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与验证重点 |
|---|---|---|
| `CoastalClipmapIsland` | `terrain` (`gpu_clipmap_splats`) | 512×512（256m×256m）海岸岛屿与海床，相机跟随同心环动态 Splat 发射 |
| `InfiniteFftOcean` | `water_body` (`ocean`, `clear_tropical`) | 3-Cascade JONSWAP FFT 海浪、GPU Splat Clipmap 同心环与 Hi-Z SSR |
| `CoastalWindField` | `wind_field` | 海风耦合驱动海浪方向与沿岸棕榈树/松树 `wind_responder` 弯曲 |
| `LighthouseBase` / `LighthouseTower` / `LighthouseLanternCap` | `sdf`, `material`, `point_light` | 岬角红白灯塔与暖色信标光 |
| `HarborPierDeck` / `PierPiling_*` | `sdf`, `material` | 木质海港栈桥与深入海床的湿润木桩（验证 `wet_band_height` 潮湿变暗带） |
| `PatrolBoat` / `PatrolBoatCabin` | `sdf`, `buoyancy`, `script` | 四探针浮力巡逻艇 + `water_coast_patrol.luau` 环岛巡航与 V 形 Kelvin 尾迹 |
| `BuoyantRaft` | `sdf`, `buoyancy` | 港湾旁随波起伏的漂浮木筏 |
| `ShoreBreakerSpray` / `OceanSurfAudio` | `vfx_emitter`, `audio_source` | 岸线浪花 3DGS 飞沫粒子与海风环境音效 |
| `MainCamera` / `Cam_HarborPier` / `Cam_UnderwaterSplit` | `camera` | 海岸全景、栈桥浮力特写与 `y = 0.03` 水下分界线弯月面视角（热键 `1`/`2`/`3`） |

## 3. Studio 交互与命令行验证

1. 点击顶栏 **Play**，观察 `PatrolBoat` 环绕海湾巡航并由 `water_coast_patrol.luau` 触发船首尾流体脉冲与岸线浪花；
2. 在 Play 模式下按键盘 `1` / `2` / `3` 切换海岸全景、港湾栈桥与水下分界线机位，按 `P` 切换 `pixel_scale`（`1x` ↔ `2x`）；
3. 通过 Viewport 顶部 **Debug View** 可切换 `WaterDepth` / `WaterNormals` / `WaterRefraction` / `WaterReflection`：

```powershell
cargo run -p splax -- --scene scenes/water_ocean_coast.ron verify --checks all
cargo run -p splax -- --scene scenes/water_ocean_coast.ron script test --frames 60
cargo run -p splax -- --scene scenes/water_ocean_coast.ron render shot --out coast.png --scale 1
```
