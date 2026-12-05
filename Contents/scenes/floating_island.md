# Floating Island（浮空像素岛）

[加载测试场景](res://scenes/floating_island.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/floating_island.ron`（`SceneScript` RON 格式，默认 Studio 启动场景）
- **所属分类**：Core & Authoring
- **默认参数**：`default_res = 0.105` · 调色板 `Endesga-32` · 背景 `(0.11, 0.15, 0.26)`
- **测试目标**：
  - 验证基础解析式 SDF/CSG（`Cone`、`Cylinder`、`Capsule`、`Sphere` 与 `SmoothUnion`）到 Pixel Gaussian Splat 的烘焙管线。
  - 验证 4 种像素笔触（`Chip`、`HardDisc`、`Square`、`Diamond`）与内置顶点/粒子动画模式（`WindSway`、`BobFloat`、`WaterFall`）。
  - 验证 RON 场景文件热重载与零拷贝 GPU 实例同步。

## 2. 核心实体与组件清单

| 实体名称 | 几何 / 发射器类型 | 关键参数与动画模式 | 作用 |
|---|---|---|---|
| `RockUnderside` | SDF `Cone` (`Union`) | `Chip` 笔触、`Static` | 浮空岛底部倒锥岩石 |
| `GrassCap` | SDF `Cylinder` (`SmoothUnion k=0.14`) | `HardDisc` 笔触、`Static` | 与岩体平滑融合的草坪顶盖 |
| `TreeTrunk` | SDF `Capsule` (`Union`) | `Square` 笔触、`Static` | 略微倾斜的像素树干 |
| `Canopy` | SDF `Sphere` (`Union`) | `Chip` 笔触、`WindSway` (`speed=1.9`) | 随风轻摆的树冠 |
| `FloatingCrystal` | SDF `Cone` (`Union`) | `Diamond` 笔触、`BobFloat` (`speed=2.0`) | 上下悬浮的洋红色水晶 |
| `Waterfall` | `Emitter`（420 粒子） | `Square` 笔触、`WaterFall` (`speed=1.5`) | 岛屿边缘倾泻的双色像素瀑布 |

## 3. Studio 交互与手工测试步骤

1. **Edit 模式检查**：
   - 顶栏点击 `Labs (22) -> Core & Authoring -> Floating Island`（或点击本页顶部「加载测试场景」）。
   - 在 `Outliner` 中确认 6 个主体节点均已导入；选中 `FloatingCrystal` 使用平移 Gizmo 拖动，观察实时像素描边与阴影更新。
   - 在 `Style & Palette` 切换调色板（如 `Endesga-32` / `PICO-8` / `Sweetie-16`）与像素缩放倍数（`pixel_scale`），验证即时风格化切换。
2. **Play / 动画检查**：
   - 点击工具栏 **Play**（或保持 `animate = true`），观察 `Canopy` 摇曳、`FloatingCrystal` 上下漂浮及 `Waterfall` 持续下落。
   - 点击 **Stop**，确认场景完全回滚至 Edit 快照状态。
3. **热重载测试**：
   - 在 `Content Browser` 中编辑 `scenes/floating_island.ron`（例如修改 `FloatingCrystal` 的 `color`）并保存，观察视口自动重烘焙刷新。

## 4. 预期效果与关键验收指标

- 岛屿草坪与岩底交界处平滑过渡，无空洞或法线翻转。
- 轮廓线清晰且像素对齐，旋转镜头无明显闪烁（pixel-snapped）。
- `Waterfall` 粒子在设定范围内循环下落，无越界漂移。
- 帧率稳定，单次 Transform 编辑仅触发实例同步（`InstanceSyncStage`），不重复触发全量 SDF 烘焙。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/floating_island.ron](res://scenes/floating_island.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime all_builtin_presets_load_and_ron_roundtrip
  cargo test -p engine-runtime all_scenes_deserialize_roundtrip_step_render_and_rollback
  ```
