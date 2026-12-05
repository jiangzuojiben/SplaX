# Curve & Spline Lab（曲线、4 截面样条扫掠与跟随器实验室）

[加载测试场景](res://scenes/curve_spline_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/curve_spline_lab.ron`
- **所属分类**：Motion, VFX & Cinematics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 全面测试 `engine-curve` 曲线/样条子系统与地形、渲染、运动系统的集成：
    - **4 种 `spline_sweep` 扫掠截面**：圆形环管（`Circle`）、圆角矩形梁（`RoundedRect`）、扁平缎带旗（`Ribbon`）、六边形多边形轨道（`Polygon2D`）；
    - **地形道路样条（`TerrainRoadSpline`）**：沿样条曲线平滑压平并冲压地形道路；
    - **3 种 `spline_follower` 运动循环模式**：无限循环（`Loop`）、往返折返（`PingPong`）、单次反向穿梭（`Once`）。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `LabTerrain` | `terrain` | 实验室基础地形（承载道路样条冲压） |
| `SplineCircleLoop` | `spline`, `spline_sweep`, `material` | 闭合圆形截面扫掠环（`profile_circle`） |
| `SplineRoundedRectBeam` | `spline`, `spline_sweep`, `material` | 圆角矩形截面扫掠梁（`profile_rounded_rect`） |
| `SplineRibbonBanner` | `spline`, `spline_sweep`, `material` | 扁平丝带截面扫掠（`profile_ribbon`） |
| `SplinePolygonHexRail` | `spline`, `spline_sweep`, `material` | 自定义多边形六角轨道（`profile_polygon2d`） |
| `TerrainRoadSpline` | `spline` | 地形道路中轴样条（`terrain_road`） |
| `FollowerLoopOrb` | `sdf`, `material`, `spline_follower` | 沿样条循环运动的能量球（`Loop` 模式） |
| `FollowerPingPongCart` | `sdf`, `material`, `spline_follower` | 沿轨道往返滑行的小车（`PingPong` 模式） |
| `FollowerOnceReverseShuttle` | `sdf`, `material`, `spline_follower` | 反向单次穿梭器（`Once` 模式，到达终点停止） |
| `LabSun` / `LabSkyLight` / `LabAccentLight` / `MainCamera` | 灯光与相机 | 实验室光照与俯视镜头 |

## 3. Studio 交互与手工测试步骤

1. **样条控制点编辑与扫掠重烘焙（Edit 模式）**：
   - 在 `Outliner` 选中任意扫掠实体（如 `SplineCircleLoop` 或 `SplineRoundedRectBeam`），在 `Details -> Spline` 中查看/修改控制点位置、闭合开关（closed）或切线模式，观察扫掠网格即时重算。
   - 按 `Ctrl+Z` / `Ctrl+Y` 验证样条编辑的 Undo/Redo 完整性。
   - 选中 `SplineRibbonBanner` 或 `SplinePolygonHexRail`，在 `Details -> Spline Sweep` 调整截面尺寸、采样步数或旋转扭转（twist）。
2. **跟随器 3 种循环模式对比（Play 模式）**：
   - 点击 **Play**，持续观察 3 个跟随器：
     - `FollowerLoopOrb` 沿闭合环路连续循环；
     - `FollowerPingPongCart` 到达端点后平滑掉头折返；
     - `FollowerOnceReverseShuttle` 完成一次反向运行后停稳在端点。
   - 点击 **Stop**，确认所有跟随器回到起点。

## 4. 预期效果与关键验收指标

- 4 种截面扫掠体连续平滑、无扭曲翻转（Parallel Transport Frame 稳定），法线与阴影正常。
- 3 个 `spline_follower` 朝向切线对齐准确，运动模式与预期严格一致。
- 样条编辑支持完整 Undo/Redo，Stop 回滚后实体位姿复原。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/curve_spline_lab.ron](res://scenes/curve_spline_lab.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime curve_spline_lab_scene_sweeps_followers_undo_and_render
  cargo test -p engine-runtime spline_e2e_dual_sweep_terrain_road_follower_luau_and_openrpc
  ```
