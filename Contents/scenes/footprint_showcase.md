# Footprint Atlas Showcase（8×4 像素笔触图集展示）

[加载测试场景](res://scenes/footprint_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/footprint_showcase.ron`
- **所属分类**：Core & Authoring
- **默认参数**：调色板 `Sweetie-16`
- **测试目标**：
  - 并排展示 SplaX 8×4 SDF Footprint Atlas 内置的 **8 种 Splat 像素笔触形状**，用于直观检视不同笔触在边缘锐度、颗粒感、Bayer 抖动与轮廓线上的渲染差异。
  - 验证 `footprint_override` 调试切换与单实体 `PixelMaterialComp` 笔触索引采样。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 展示的笔触形态 |
|---|---|---|
| `Footprint_Soft Gaussian` | `sdf`, `material`, `anim` | 柔和椭圆高斯（经典 3DGS） |
| `Footprint_Hard Disc` | `sdf`, `material`, `anim` | 硬边像素圆盘 |
| `Footprint_Square Brick` | `sdf`, `material`, `anim` | 方形砖块像素 |
| `Footprint_Diamond` | `sdf`, `material`, `anim` | 菱形晶面笔触 |
| `Footprint_Chipped Stone` | `sdf`, `material`, `anim` | 碎石/凿刻颗粒笔触 |
| `Footprint_Cross` | `sdf`, `material`, `anim` | 十字星芒笔触 |
| `Footprint_Star` | `sdf`, `material`, `anim` | 多角星形笔触 |
| `Footprint_Wedge` | `sdf`, `material`, `anim` | 楔形/斜面刀刻笔触 |
| `SunLight` / `MainCamera` | `directional_light`, `camera` | 标准展示定向光与主相机 |

## 3. Studio 交互与手工测试步骤

1. **近距离笔触对比**：
   - 加载场景后，拉近镜头或将 `Style & Palette` 中的 `pixel_scale` 调整为 `2x` / `3x`，逐个观察 8 个陈列展品的边缘与表面纹理差异。
   - 在 `Style & Palette` 中调节 `footprint_softness` 与 `splat_scale`，观察硬边笔触（`Square`、`Diamond`）与软边笔触（`Soft Gaussian`）的形态响应。
2. **单实体修改与覆写测试**：
   - 在 `Outliner` 选中任意展品（如 `Footprint_Star`），在 `Details -> Material` 中切换其 `footprint` 枚举值，确认实时更新。
   - 测试全局 `footprint_override` 覆写开关，确认可一键将全场统一为同一笔触并可恢复。

## 4. 预期效果与关键验收指标

- 8 个展品清晰排布，各自的 Splat 轮廓与内部纹理特征肉眼可辨（无退化为同一圆点）。
- `Sweetie-16` 调色板下高光、暗部与描边过渡干净，无 Alpha 溢出黑边。
- 旋转或缩放镜头时各笔触保持稳定的像素风格化一致性。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/footprint_showcase.ron](res://scenes/footprint_showcase.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime all_builtin_presets_load_and_ron_roundtrip
  cargo test -p engine-runtime all_scenes_deserialize_roundtrip_step_render_and_rollback
  ```
