# PCG Biomes Lab（程序化多生态世界实验室）

[加载测试场景](res://scenes/pcg_biomes_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/pcg_biomes_lab.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 专项测试 `engine-pcg` 程序化内容生成管线：
    - 多生态区（Multi-Zone Biome）规则图编译与确定性种子（Seed）生成；
    - 根据高度、坡度与湿度自动划分地表生态与散布物件（巨石、木桥、瞭望塔、油桶）；
    - PCG 控制器（`PcgController`）与 `TerrainComp`、`EnvironmentFieldComp`、`DestructibleVoxelComp` 的协同同步。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `PcgController` | `pcg_world` | PCG 世界图与多生态区参数控制器（含随机种子与生成规则） |
| `PcgTerrain` | `terrain` | 由 PCG 编译输出的多生态区高度场地形 |
| `EnvironmentChemistry` | `environment_field` | 与生态区湿度/地貌同步的环境化学场 |
| `SurveyTimberBridge_1` | `destructible_voxel` | PCG 自动跨沟布置的可破坏木桥 |
| `BiomesWatchtower_1` | `destructible_voxel` | PCG 自动在高地布置的瞭望塔 |
| `SurveyOilBarrel_1..2` | `destructible_voxel` | 营地勘测油桶 |
| `BiomesBoulder_1..3` | `sdf`, `material` | 按生态规则散布的岩块 |
| `BiomesSun` / `BiomesSky` / `MainCamera` | 灯光与相机 | 日照、天光与生态区全景相机 |

## 3. Studio 交互与手工测试步骤

1. **多生态区参数检查与重新编译**：
   - 加载场景后，在 `Outliner` 选中 `PcgController`，在 `Details -> PCG World` 查看种子（Seed）、生态区权重、高度噪声与散布密度参数。
   - 修改 Seed 或生态区参数并触发重新生成，观察地形地貌、颜色生态带与散布物件随之确定性刷新（切回原 Seed 应精确复现原地形）。
2. **地形与破坏联调**：
   - 切换至 `Terrain` 笔刷微调局部地貌，或点击 **Play** 使用 `Blast` 测试 `SurveyTimberBridge_1` / `BiomesWatchtower_1` 与 PCG 地表的碰撞贴合度。
   - 点击 **Stop**，确认场景状态无损回滚。

## 4. 预期效果与关键验收指标

- 不同生态区（如低地河谷、草坡、岩峰）色带与坡度过渡清晰自然。
- 散布的桥梁、瞭望塔与岩石贴合地表，无严重悬空或深埋地底。
- 相同 Seed 多次编译输出 100% 确定性一致。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/pcg_biomes_lab.ron](res://scenes/pcg_biomes_lab.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime pcg_biomes_lab_scene_compile_multizone_and_render
  ```
