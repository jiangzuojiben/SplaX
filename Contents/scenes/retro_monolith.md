# Retro Monolith Shrine（复古石碑神殿）

[加载测试场景](res://scenes/retro_monolith.json) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/retro_monolith.json`（JSON 格式 `SceneScript`）
- **所属分类**：Core & Authoring
- **默认参数**：调色板 `PICO-8`（经典 16 色复古像素风）
- **测试目标**：
  - 验证 `.json` 格式场景文件的自动识别、加载与反序列化兼容能力（区别于 `.ron` 场景）。
  - 验证 `RoundBox`、`Torus`、`Sphere` 组合 SDF 几何与火花粒子发射器的协同表现。
  - 验证 `PICO-8` 复古调色板映射与 4 阶色带（color ramp）着色。

## 2. 核心实体与组件清单

| 实体名称 | 几何 / 发射器类型 | 作用 |
|---|---|---|
| `PedestalBase` | SDF `RoundBox` (`half_extents=[2.0, 0.22, 2.0]`, `radius=0.06`) | 圆角方形神殿基座 |
| `PortalRing` | SDF `Torus` (`major_radius=1.15`, `minor_radius=0.26`) | 竖立的传送门圆环石碑 |
| `CoreOrb` | SDF `Sphere` (`radius=0.46`) | 传送门中央悬浮能量核心球体 |
| `PortalSparks` | 粒子 `Emitter` | 环绕传送门与核心球体飘散的火花粒子 |

## 3. Studio 交互与手工测试步骤

1. **Edit 模式检查**：
   - 通过 `Labs (22) -> Core & Authoring -> Retro Monolith` 或点击顶部链接加载场景。
   - 在 `Outliner` 分别选中 `PedestalBase`、`PortalRing`、`CoreOrb`，在 `Details` 检查其 SDF 形状与材质色带。
   - 打开 `World Settings`，尝试微调 `Bake Res` 并点击 `Re-bake SDF World`，验证高/低分辨率下的 Splat 数量变化。
2. **Play 与导出验证**：
   - 点击 **Play**，观察 `PortalSparks` 动态漂浮与核心球体动画。
   - 测试 `File -> Save Scene As .json...` 或 `Save Scene As .ron...`，确认 JSON/RON 互转无实体丢失。

## 4. 预期效果与关键验收指标

- 整体画面严格贴合 `PICO-8` 鲜明复古色阶，环状 `Torus` 与中心球体层次分明。
- `PortalSparks` 粒子在圆环附近自然闪烁运动。
- 从 `.json` 加载并转换回 `SceneDoc` 后实体数量与几何完全一致。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/retro_monolith.json](res://scenes/retro_monolith.json)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime all_builtin_presets_load_and_ron_roundtrip
  cargo test -p engine-runtime all_scenes_deserialize_roundtrip_step_render_and_rollback
  ```
