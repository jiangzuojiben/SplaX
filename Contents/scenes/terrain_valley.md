# Terrain Valley Showcase（山谷高度场地形与复合交互展示）

[加载测试场景](res://scenes/terrain_valley.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/terrain_valley.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 验证高度场地形系统（`TerrainComp`）：地形网格烘焙、高度/平滑/平整/纹理笔刷雕刻、斜坡射线拾取（tilted raycast）与笔刷 Undo/Redo。
  - 验证 CSG 布尔组合地标（`StoneArchway` = `ArchFrame` − `ArchCutout`）与地形无缝融合。
  - 验证 MPM 河道流体（`RiverFluidStream`）、滚石、雪球、弹性史莱姆及带武器挂点的骨骼骑士（`KnightPuppet`）在起伏地形表面上的碰撞与足迹拖尾。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `ValleyTerrain` | `terrain` | 山谷高度场地形主体（雕刻笔刷与地面碰撞载体） |
| `StoneArchway`（含 `ArchFrame`、`ArchCutout`） | `csg_group`, `sdf`, `material` | 布尔挖空生成的山谷石拱门地标 |
| `KnightPuppet`（含躯干/头/右臂/`ValleyWarhammer`） | `skeleton`, `anim_player`, `ability_system`, `bone_socket` | 携带战锤挂点与 GAS 能力的角色人偶 |
| `RiverFluidStream` | `particle_volume`, `mpm_body`, `material` | 沿山谷河床顺流而下的 MPM 流体河水 |
| `ValleyJellyBall` | `sdf`, `mpm_body`, `ability_system` | 弹性史莱姆靶标 |
| `HighlandSnowball` | `sdf`, `mpm_body`, `material` | 高地雪球（沿斜坡滚落碰撞） |
| `RiverbankBoulder` | `sdf`, `mpm_body`, `material` | 河岸动态刚体巨石 |
| `SunLight` / `MainCamera` | `directional_light`, `camera` | 山谷阳光与俯瞰主相机 |

## 3. Studio 交互与手工测试步骤

1. **地形雕刻笔刷测试（Edit 模式）**：
   - 将顶栏编辑器模式切换为 **`Terrain`（Terrain Sculpt）**，在 `ValleyTerrain` 表面拖动测试 **Raise（抬升）、Lower（挖掘）、Smooth（平滑）、Flatten（压平）** 笔刷。
   - 按 `Ctrl+Z` / `Ctrl+Y` 验证地形雕刻的撤销与重做，并观察倾斜视角下笔刷圆环是否准确贴合地形坡面。
2. **CSG 地标编辑**：
   - 在 `Outliner` 选中 `ArchCutout`，拖动其位置观察 `StoneArchway` 的拱门孔洞实时重新布尔切削。
3. **山谷物理与动画联动（Play 模式）**：
   - 点击 **Play**，观察 `RiverFluidStream` 顺着山谷地形槽道向下流动，以及 `HighlandSnowball`、`RiverbankBoulder`、`ValleyJellyBall` 与起伏地表的碰撞滚动。
   - 点击 **Stop**，验证山谷与全部动态实体回滚。

## 4. 预期效果与关键验收指标

- 地形斜坡射线检测精准，笔刷修改后地形 Splat 局部增量重烘焙流畅无卡顿。
- `StoneArchway` 拱洞穿透干净，无残留面片。
- Play 模式下河水顺着地形坡度自然汇流，不会穿透高度场漏到地下。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/terrain_valley.ron](res://scenes/terrain_valley.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime terrain_valley_scene_brushes_undo_and_tilted_raycast
  ```
