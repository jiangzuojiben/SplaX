# Chemistry & Destructibles Lab（全能力元素化学场与体素破坏实验室）

[加载测试场景](res://scenes/chemistry_destruct_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/chemistry_destruct_lab.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32` · `pixel_scale = 2` · `StylizedHdrToPixel`（开启 HDR Bloom 与实时体积云）
- **场地形态**：`11.2m × 9.6m` 紧凑模块化实验室沙盘，主台面 `LabArenaFloor` 采用自定义 6 生物群系的扁平雕琢 `TerrainComp`，**100% 绑定 `chemistry_surface.wgsl` GPU 地面实时着色**，并支持 **`视图 ▾ → 曝光、物理仿真与体积 → 化学场热力图 (8通道)`** 实时 3D 化学场透视。
- **100% 全能力覆盖（五大试验舱 + 跨系统玩法联动）**：
  - **Bay 1（油槽链爆舱）**：西侧凹槽油道引燃产生 `OilFlash` 高温闪燃，顺风引爆 `OilBarrelA` 并引发 `OilBarrelB` 连锁殉爆；支持按键 `8` 动态泼油架桥连通至 Bay 2；
  - **Bay 2（风助野火、MPM 热气流升空与 `K.ecology` 再生草甸）**：`LabWindField`（3D 欧拉风场）驱动干草顺风燃烧、生成 BotW 热上升气流（`ThermalUpdraft`）**实时托举轻质 MPM 浮球 `ThermalFloatOrb`**，并给 `ChemDummy_Fire` 挂上 `State.Burning`；支持按键 `3` 水灭火（`SteamBurst` + `K.ecology` 再生）、按键 `0` 速效灭火降温（`Extinguish`，快速熄火降温并消散电荷）、按键 `9` 补撒干草燃料（`Fuel`）与按键 `G` 元素风冲（`Wind`）；
  - **Bay 3（冰热双向相变与 `State.Frozen` 盆地）**：低温冰盆内的 `ChemDummy_Cryo` 默认获得 `State.Frozen` GAS 标签；按 `4` 喷火融化 `IceBlock`（`IceMelted`）并驱动 `ChemDummy_Cryo` 由 `State.Frozen → State.Wet`，再按 `4` 喷霜重新冻结（`Frozen`）；
  - **Bay 4（水/金属导电桥 vs 干燥绝缘断口）**：电流沿 `WaterPoolA` → `MetalConductorPillar` → `MetalConduitBar` 击中 `ChemDummy_Conductor`（`State.Electrified` + 3D 闪电弧），并被 3 格宽干燥陶瓷隔断带 `InsulatorStoneRock` 完全阻断（隔离水池 `WaterPoolB` 与 `ChemDummy_Insulated` 保持零电荷）；按 `6` 向隔断带泼水架桥即可导通；
  - **Bay 5（体素破坏与材质硬度对比区）**：玻璃 `GlassScreen`（硬度 0.45）、金属 `MetalConductorPillar`（硬度 4.5）、石拱墙 `StoneArchWall`（硬度 2.4）、砖雕 `DestructibleStatue`、木箱 `CrateStack` 与显式锚点悬臂桥 `CantileverBridge` 的破坏与断锚坍塌对比；
  - **跨系统玩法联动（AI 避险 + 可控角色 + 化学地表脚步声）**：
    - `LabNavGrid`（`hazard_cost_weight = 18.0`）+ `ChemPatrolBot`（`NavAgentComp` + `avoid_hazards = true`）：点火或通电后 AI 实时重算路径绕开火海与带电区；
    - `ChemLabExplorer`（`WASD` + `Shift` + `Space` 可控角色 + `AudioListenerComp` + `AbilitySystemComp`）+ `SceneAudioBank`：亲自踏上冰面体验低摩擦打滑与 `"Ice"` 脚步声、涉水听 `"Water"` 脚步声并同步四大元素 GAS 标签。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 材质与测试重点 |
|---|---|---|
| `LabArenaFloor` | `terrain` | `71×61 @ 0.16m` 扁平雕琢 6 生物群系实验室台面，全面启用 `chemistry_surface.wgsl` 地面实时着色 |
| `LabPlinthBase` / `LabCurb_*` / `Beacon_*` | `sdf`, `material` | 实验室石质基座、分舱隔栏与 4 色发光工位信标柱 |
| `LabChemistryField` | `environment_field` | `44×38 @ 0.25m` 高精度 8 通道元素化学网格（覆盖全部 8 种 `ElementKind` 与 10 种 `ChemistryEventKind`） |
| `LabWindField` / `WindGrassTuft_1..4` | `wind_field`, `wind_responder` | 统一 3D 欧拉风场（顺风火势平流 + 火场热上升气流回传）与迎风草丛指示物 |
| `OilBarrelA` / `OilBarrelB` | `destructible_voxel` | 凹槽油道内的成对易爆油桶（验证 `OilFlash` 闪燃与二次殉爆） |
| `IceBlock` | `destructible_voxel` | 低温冰盆内的冰块体素（受热融化并向化学场注水） |
| `MetalConductorPillar` / `MetalConduitBar` | `destructible_voxel` | 金属导体柱与金属导轨（高硬度 4.5 + 湿水/金属串联导电桥） |
| `ChemDummy_Fire` / `ChemDummy_Cryo` / `ChemDummy_Conductor` / `ChemDummy_Insulated` | `ability_system`, `sdf`, `material` | 4 座 GAS 元素探针假人（完整覆盖 `State.Burning` / `State.Wet` / `State.Frozen` / `State.Electrified` 与绝缘对比） |
| `ThermalFloatOrb` | `mpm_body`, `sdf`, `material` | Bay 2 轻质弹性 MPM 热气流浮球（验证 `ThermalUpdraft` 对 MPM 实体的向上托举脉冲） |
| `LabNavGrid` / `ChemPatrolBot` | `nav_grid`, `nav_agent`, `character_controller`, `ability_system` | 化学危险权重导航网格与自动避火/避电巡逻机器人 |
| `ChemLabExplorer` / `SceneAudioBank` | `character_controller`, `audio_listener`, `audio_bank`, `anim_player`, `ability_system` | `WASD` 可操控探索者与化学地表材质脚步声（`Ice` / `Water` / `Wood` / `Stone` 自动切换） |
| `GlassScreen` / `StoneArchWall` / `CrateStack` / `DestructibleStatue` / `CantileverBridge` | `destructible_voxel` | 多材质硬度阈值对比与显式锚定悬臂木桥断锚坠落 |
| `LabController` | `script` | 交互热键与自动演示控制器（Play 初始静置，不干扰手动涂抹） |
| `MainCamera` / `Cam_PyroOil` / `Cam_CryoElectro` / `Cam_DestructRow` | `camera` | 全景正交主镜头 + 3 个工位透视近景镜头 |
| `LabSun` / `LabWarmAccent` / `LabCoolAccent` / `LabSky` | 灯光 | 冷暖分区双辅光实验室照明 |

## 3. Studio 交互与手工测试步骤

### A. Play 热键快捷演示（由 `LabController` 驱动，进入 Play 默认静置）

| 按键 | 触发工位与效果 |
|---|---|
| `WASD` + `Shift` + `Space` | 控制 `ChemLabExplorer` 移动 / 冲刺 / 跳跃（体验冰面低摩擦打滑、涉水/踏冰材质脚步声与 4 种 GAS 元素状态） |
| `1` | **Bay 1 (`Fire`)**：点燃油槽西端，观察 `OilFlash` 顺风引爆 `OilBarrelA` → `OilBarrelB` 连锁爆炸 |
| `2` | **Bay 2 (`Fire`)**：点燃干草草甸，观察顺风野火、`ThermalUpdraft` 托举 `ThermalFloatOrb` 浮球、`ChemDummy_Fire` 灼烧与 `ChemPatrolBot` 绕火避险 |
| `3` | **Bay 2 (`Water`)**：向燃烧草甸喷水灭火，观察 `SteamBurst` 蒸汽云与 `K.ecology` 焦土再生 |
| `4` | **Bay 3 (`Fire` ↔ `Frost`)**：冰热交替——首次喷火融化 `IceBlock` 并使 `ChemDummy_Cryo` 由 `State.Frozen → State.Wet`，再次按 `4` 喷霜重冻恢复 `State.Frozen` |
| `5` | **Bay 4 (`Electricity`)**：向 `WaterPoolA` 注入脉冲电流，沿水池+金属桥击中 `ChemDummy_Conductor` 并在干燥石带处阻断 |
| `6` | **Bay 4 (`Water` + `Electricity`)**：向干燥绝缘石带泼水架桥并再次放电，电流跨越隔断带击中隔离池内的 `ChemDummy_Insulated` |
| `7` | **Bay 5 (Destruct)**：轰断 `CantileverBridge` 观察断锚坍塌，并同步对 `GlassScreen` 与 `MetalConductorPillar` 施加 1.4 弱冲击对比 |
| `8` | **泼油架桥 (`Oil`)**：向 Bay 1 油道与 Bay 1→Bay 2 通道注入易燃油膜（点燃后可跨区引燃草甸） |
| `9` | **补撒干草 (`Fuel`)**：在 Bay 2 焦土草甸重新铺洒干草生物质燃料，支持反复点火测试 |
| `0` | **速效灭火 (`Extinguish`)**：对 Bay 1 & Bay 2 快速熄火、强降温并消散残留电荷 |
| `G` | **化学风冲 (`Wind`)**：在 Bay 1–2 注入元素级风冲脉冲，瞬时助推火势顺风蔓延 |
| `V` | 循环切换 3D 风场强度（正常东风 `2.2 m/s` → 强阵风 `5.5 m/s` → 无风 `0.0 m/s`） |
| `C` | 循环切换 4 个相机视角（全景 → 油火区 → 冰电区 → 北排破坏区） |
| `T` | 启停自动巡演模式（每 `3.5s` 依次触发工位 `2 → 1 → 3 → 4 → 5 → 6 → 8+9`） |

### B. 调试视图与 `Chem Brush` 手动沙盒验收

1. **实时 3D 化学场热力图视图**：
   - 在视口顶部点击 **`视图: 最终 ▾` → `曝光、物理仿真与体积` → `化学场热力图 (8通道)`**（编辑态与 Play 态均实时可见，左下角附 8 通道颜色图例）。
2. **化学笔刷与回滚验收**：
   - 切换为 **`Chem Brush`** 或 **`Destruct`** 手动涂抹/爆破，点击 **Stop** 验证全部实体、体素、化学场、MPM 浮球、AI 导航与角色状态 100% 无损复原。

## 4. 关联脚本与自动化回归测试

- **关联文件**：
  - [scenes/chemistry_destruct_lab.ron](res://scenes/chemistry_destruct_lab.ron)
  - [scripts/behaviors/chemistry_destruct_lab.luau](res://scripts/behaviors/chemistry_destruct_lab.luau)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-samples chemistry_destruct_lab_preset_structure_and_ron_roundtrip
  cargo test -p engine-runtime chemistry_destruct_lab -- --nocapture
  ```
