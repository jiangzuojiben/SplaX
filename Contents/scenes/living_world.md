# Living World Showcase（全系统集成活态世界展示）

[加载测试场景](res://scenes/living_world.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/living_world.ron`（35 个实体，SplaX 旗舰全系统集成展示场景）
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 综合验证 **PCG 地形世界 + 环境化学反应场 + 可破坏体素建筑 + GAS 元素技能 + MPM 流体/弹性体** 五大系统同场联动：
    - 河水打湿目标形成潮湿状态（Wet），触发连锁闪电（`chain_lightning`）导电增伤；
    - 火球术（`fireball_blast`）引燃营地油桶（`CampOilBarrel_1..4`）并引发连锁爆破；
    - 陨坑重击（`crater_slam`）轰塌木桥（`RiverTimberBridge_1`）、瞭望塔（`HighlandWatchtower_1..2`）与石墙（`OutpostStoneWall_1..2`），断裂碎片自动转为动态下落体素/物理块。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 角色与联动逻辑 |
|---|---|---|
| `PcgController` / `PcgTerrain` | `pcg_world`, `terrain` | 程序化生成河谷、高地营地与地表植被分布 |
| `EnvironmentChemistry` | `environment_field` | 全场 2D/3D 环境元素化学场（火/水/电/油/冰传播与反应） |
| `RiverTimberBridge_1` | `destructible_voxel` | 跨河木桥（受爆破/燃烧可断裂坍塌） |
| `HighlandWatchtower_1..2` | `destructible_voxel` | 高地瞭望塔（支撑结构破坏后失稳倒塌） |
| `OutpostStoneWall_1..2` / `RiverbankCrateStack` | `destructible_voxel` | 哨站石墙与河岸木箱堆（体素局部削切与碎片飞散） |
| `CampOilBarrel_1..4` | `destructible_voxel` | 可燃易爆油桶（遇火引爆并向化学场泼洒油/火） |
| `TrailCampfire_1..2` / `ValleyBoulder_1..5` | `sdf`, `material` | 营地篝火与河谷巨石静态景观 |
| `Elementalist`（含 10 个子部件） | `ability_system`, `sdf`, `material` | 元素法师主角（携带火球术、连锁闪电、陨坑重击三套 Luau 能力） |
| `RiverTargetSlime` | `sdf`, `mpm_body`, `ability_system` | 河畔史莱姆靶标（检验干/湿状态导电增伤与受力弹飞） |
| `UpstreamWaterDrop` | `particle_volume`, `mpm_body` | 上游流下的 MPM 水体（润湿河道与目标） |
| `MainSun` / `MainCamera` | `directional_light`, `camera` | 主光与全景展示镜头 |

## 3. Studio 交互与手工测试步骤

1. **Edit 模式工具验证**：
   - 顶栏模式切换为 **`Chem Brush`（化学笔刷）**，在地面和油桶附近涂抹火/水/电/油元素，可在工具栏预览/导出化学热力图。
   - 顶栏模式切换为 **`Destruct`（体素破坏工具）**，对 `HighlandWatchtower_1` 或 `RiverTimberBridge_1` 进行测试性削切，观察结构连通性与残余体素更新。
2. **Play 模式全系统联动**：
   - 点击 **Play**，观察 `UpstreamWaterDrop` 顺流而下润湿河岸，`TrailCampfire` 与环境化学场实时交互。
   - 选中 `Elementalist`，在 `Details -> Ability System`（或通过 CLI / 技能快捷键）分别触发 `fireball_blast`、`chain_lightning`、`crater_slam`，观察油桶连爆、桥体坍塌与史莱姆受击反馈。
   - 使用 Play 工具栏的 `Blast` 工具直接轰击油桶或木箱堆，观察体素破碎与化学连锁反应。
   - 点击 **Stop**，确认所有被炸毁的建筑、燃烧化学场与粒子 100% 回滚。

## 4. 预期效果与关键验收指标

- 三套元素 Luau 技能脚本均无语法或运行时错误；`chain_lightning` 在目标处于潮湿状态时伤害高于干燥状态。
- 体素建筑破坏后，悬空孤岛自动脱落坍塌，不会悬浮在半空。
- Stop 回滚后实体数量（35 个）、体素完整度与地形高度精确还原。

## 5. 关联脚本与自动化回归测试

- **关联脚本**：
  - [scripts/abilities/fireball_blast.luau](res://scripts/abilities/fireball_blast.luau)
  - [scripts/abilities/chain_lightning.luau](res://scripts/abilities/chain_lightning.luau)
  - [scripts/abilities/crater_slam.luau](res://scripts/abilities/crater_slam.luau)
  - [scripts/cues/combat_cues.luau](res://scripts/cues/combat_cues.luau)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime living_world_three_elemental_luau_scripts_pass_syntax_check
  cargo test -p engine-runtime living_world_showcase_all_three_abilities_collapse_and_rollback
  cargo test -p engine-runtime living_world_chain_lightning_dry_vs_wet_damage_parity
  ```
