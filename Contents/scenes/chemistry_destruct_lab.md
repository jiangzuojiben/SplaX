# Chemistry & Destructibles Lab（元素化学场与体素破坏实验室）

[加载测试场景](res://scenes/chemistry_destruct_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/chemistry_destruct_lab.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 专注于元素化学系统（`engine-chemistry`）与体素结构破坏系统（`engine-destruct`）的隔离定量测试：
    - 火焰/高温融化冰块（`IceBlock`）并产生水洼；
    - 金属导体柱（`MetalConductorPillar`）传导电流；
    - 双油桶（`OilBarrelA` / `OilBarrelB`）链式殉爆；
    - 不同材质强度体素（玻璃 `GlassScreen`、木箱 `CrateStack`、砖雕 `DestructibleStatue`、石拱墙 `StoneArchWall`）的破坏阈值对比；
    - 带显式锚点（`explicit_anchor`）的悬臂桥（`CantileverBridge`）在切断锚固端后的结构整体垮塌。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 材质与测试重点 |
|---|---|---|
| `LabArenaFloor` | `sdf`, `material` | 实验场地基准地面 |
| `LabChemistryField` | `environment_field` | 高精度元素化学网格（火/水/冰/电/油反应与温度扩散） |
| `OilBarrelA` / `OilBarrelB` | `destructible_voxel` | 成对易爆油桶（验证距离传导引发二次殉爆） |
| `IceBlock` | `destructible_voxel` | 冰块体素（受火/热源融化并向化学场注水） |
| `MetalConductorPillar` | `destructible_voxel` | 金属导体柱（验证雷电元素沿金属传导） |
| `GlassScreen` | `destructible_voxel` | 脆性玻璃屏（低冲击阈值即碎裂） |
| `StoneArchWall` | `destructible_voxel` | 高强度石拱墙（需更大破坏能量） |
| `CrateStack` | `destructible_voxel` | 堆叠木箱（可燃 + 可击飞） |
| `CantileverBridge` | `destructible_voxel` | 显式锚定悬臂木桥（切断支撑端触发连通性失稳坍塌） |
| `DestructibleStatue` | `destructible_voxel` | 砖石雕像（局部削切雕琢测试） |
| `LabSun` / `LabWarmAccent` / `LabSky` / `MainCamera` | 灯光与相机 | 实验室标准照明与主视角 |

## 3. Studio 交互与手工测试步骤

1. **化学笔刷反应测试**：
   - 将顶栏编辑器模式切换为 **`Chem Brush`**，点击 **Play**（或 Edit 态预涂后 Play）：
     - 在 `IceBlock` 旁边涂抹 **Fire**，观察冰块融化消退并转化出水元素；
     - 在 `OilBarrelA` 涂抹 **Fire**，观察油桶引爆并引燃相邻的 `OilBarrelB` 发生连锁爆炸；
     - 在 `MetalConductorPillar` 底部注入 **Electricity**，观察电流沿金属柱与周围水洼传导。
2. **体素破坏与锚点坍塌测试**：
   - 将编辑器模式切换为 **`Destruct`** 或在 Play 模式下使用 `Blast` 工具：
     - 轻击 `GlassScreen`（脆碎）对比重击 `StoneArchWall`（局部缺口）；
     - 切开 `CantileverBridge` 靠近锚点一侧的桥面，观察整段悬臂失稳断裂坠落。
   - 点击 **Stop**，验证化学场与全部 9 个可破坏体素结构完美复原。

## 4. 预期效果与关键验收指标

- 化学反应事件按规则触发：火+冰→水/蒸汽、火+油→剧烈燃烧/殉爆、电+金属/水→大范围导电。
- 破坏后碎片数量与视觉体积合理，悬臂桥断锚立即判定失稳塌陷。
- Stop 回滚后所有体素体积与化学浓度清零重置。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/chemistry_destruct_lab.ron](res://scenes/chemistry_destruct_lab.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime chemistry_destruct_lab_scene_reactions_ice_melt_chain_blast_and_rollback
  ```
