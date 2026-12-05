# Authoring Showcase（高级造型、笔刷涂装与 2D 挤出展示）

[加载测试场景](res://scenes/authoring_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/authoring_showcase.ron`
- **所属分类**：Core & Authoring
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 集中展示 SplaX 的三大核心内容创作（Authoring）管线：
    1. **高级解析 SDF 造型**：旋转体（`Lathe`）、扭曲柱体、径向对称晶冠、样条藤蔓拱门。
    2. **Splat 表面涂装（`splat_paint_layer`）**：在烘焙后的 Splat 表面进行非破坏性颜色/粗糙度/金属度笔刷绘制与撤销重做。
    3. **2D 像素图 2.5D 挤出（`sprite_extrude`）**：对比膨胀（Inflated）、倒角（Beveled）与平面（Flat）三种挤出轮廓模式。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 角色与测试重点 |
|---|---|---|
| `StudioPedestal` | `sdf`, `material` | 展台基座 |
| `PaintedRuneMonolith` | `sdf`, `material`, `splat_paint_layer` | 带预设符文涂装层的主角石碑（笔刷涂装测试主目标） |
| `TwistedHexSpire` | `sdf`, `material`, `splat_paint_layer` | 扭曲六棱尖塔（高级 SDF + 表面涂装） |
| `LatheRoyalGoblet` | `sdf`, `material` | 旋转成型（Lathe）皇家圣杯 |
| `RadialCrystalCrown` | `sdf`, `material` | 径向对称水晶王冠 |
| `SplineVineArch` | `sdf`, `material` | 沿样条曲线生成的藤蔓拱门 |
| `SpriteSwordInflated` | `sprite_extrude`, `material` | 2D 像素宝剑（Inflated 饱满膨胀挤出） |
| `SpriteShieldBeveled` | `sprite_extrude`, `material` | 2D 像素盾牌（Beveled 倒角挤出） |
| `SpritePotionFlat` | `sprite_extrude`, `material` | 2D 像素药水瓶（Flat 平直挤出） |
| `StudioSun` / `WarmRimLight` / `StudioSky` | `directional_light`, `point_light`, `sky_light` | 摄影棚三点布光与环境天光 |

## 3. Studio 交互与手工测试步骤

1. **Splat 表面笔刷涂装测试**：
   - 在顶栏模式下拉框切换为 **`Paint`（Splat Paint）**，选中 `PaintedRuneMonolith` 或 `TwistedHexSpire`。
   - 在视口模型表面左键拖动涂抹，测试调整笔刷半径、颜色、粗糙度覆写与吸管取色。
   - 按 `Ctrl+Z` / `Ctrl+Y` 验证笔刷笔画的原子级 Undo/Redo。
2. **2D 挤出参数检查**：
   - 在 `Outliner` 分别选中 `SpriteSwordInflated`、`SpriteShieldBeveled`、`SpritePotionFlat`，观察三者侧边厚度与倒角差异。
   - 在 `Details -> Sprite Extrude` 中修改挤出深度（depth）或切换挤出风格，观察即时重烘焙。
3. **3D 资产导出测试**：
   - 选中 `LatheRoyalGoblet` 或全场景，通过 `File -> Export 3D / 3DGS` 测试导出 `.glb` / `.spz` / `.ply`。

## 4. 预期效果与关键验收指标

- 4 个高级 SDF 展品曲面平滑无裂隙，`PaintedRuneMonolith` 符文色块清晰附着于表面。
- 3 个 2D 挤出道具（剑、盾、药水）正面像素图案锐利，侧面厚度与法线光照自然（膨胀圆润 / 倒角分明 / 平面笔直）。
- 涂装过程中仅更新 GPU 实时预览调色表，松手提交后支持无损撤销与 `.ron` 保存持久化。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/authoring_showcase.ron](res://scenes/authoring_showcase.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime authoring_showcase_scene_ron_sdf_paint_sprite_and_render
  cargo test -p engine-editor paint_tool
  ```
