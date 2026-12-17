# Chemistry & Destructibles Lab（元素化学场与体素破坏实验室）

[加载测试场景](res://scenes/chemistry_destruct_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/chemistry_destruct_lab.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32` · `pixel_scale = 2` · `StylizedHdrToPixel`（开启 HDR Bloom 与实时体积云）
- **场地形态**：`11.2m × 9.6m` 紧凑模块化实验室沙盘，主台面 `LabArenaFloor` 采用自定义 6 生物群系的扁平雕琢 `TerrainComp`，**100% 绑定 `chemistry_surface.wgsl` GPU 地面实时着色**（燃烧余烬、焦黑灰烬、冰霜结晶与闪电传导脉络直接在台面与体素表面呈现）。
- **测试目标（五大独立试验舱）**：
  - **Bay 1（油槽链爆舱）**：西侧凹槽油道引燃产生 `OilFlash` 高温闪燃，顺风引爆 `OilBarrelA` 并引发 `OilBarrelB` 连锁殉爆；
  - **Bay 2（风助野火与 `K.ecology` 再生草甸）**：`LabWindField`（3D 欧拉风场）驱动干草顺风燃烧、生成 BotW 热上升气流（`ThermalUpdraft`）并给 `ChemDummy_Fire` 挂上 `State.Burning`；水灭火触发 `SteamBurst` 蒸汽云并激活焦土再生（`char_ash` 衰减、生物质 `fuel` 恢复）；
  - **Bay 3（冰热双向相变盆地）**：火源融化低温冰盆与 `IceBlock` 体素（`IceMelted`），霜冻可重新冻结冰盆与水池边缘（`Frozen`）；
  - **Bay 4（水/金属导电桥 vs 干燥绝缘断口）**：电流沿 `WaterPoolA` → `MetalConductorPillar` → `MetalConduitBar` 击中 `ChemDummy_Conductor`（`State.Electrified` + 3D 闪电弧），并被 3 格宽干燥陶瓷隔断带 `InsulatorStoneRock` 完全阻断（隔离水池 `WaterPoolB` 与 `ChemDummy_Insulated` 保持零电荷）；向隔断带泼水即可架桥导通；
  - **Bay 5（体素破坏与材质硬度对比区）**：玻璃 `GlassScreen`（硬度 0.45）、金属 `MetalConductorPillar`（硬度 4.5）、石拱墙 `StoneArchWall`（硬度 2.4）、砖雕 `DestructibleStatue`、木箱 `CrateStack` 与显式锚点悬臂桥 `CantileverBridge` 的破坏与断锚坍塌对比。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 材质与测试重点 |
|---|---|---|
| `LabArenaFloor` | `terrain` | `71×61 @ 0.16m` 扁平雕琢 6 生物群系实验室台面，全面启用 `chemistry_surface.wgsl` 地面实时着色 |
| `LabPlinthBase` / `LabCurb_*` / `Beacon_*` | `sdf`, `material` | 实验室石质基座、分舱隔栏与 4 色发光工位信标柱 |
| `LabChemistryField` | `environment_field` | `44×38 @ 0.25m` 高精度元素化学网格（火/水/冰/电/油/风/生态再生与温度扩散） |
| `LabWindField` / `WindGrassTuft_1..4` | `wind_field`, `wind_responder` | 统一 3D 欧拉风场（顺风火势平流 + 火场热上升气流回传）与迎风草丛指示物 |
| `OilBarrelA` / `OilBarrelB` | `destructible_voxel` | 凹槽油道内的成对易爆油桶（验证 `OilFlash` 闪燃与二次殉爆） |
| `IceBlock` | `destructible_voxel` | 低温冰盆内的冰块体素（受热融化并向化学场注水） |
| `MetalConductorPillar` / `MetalConduitBar` | `destructible_voxel` | 金属导体柱与金属导轨（高硬度 4.5 + 湿水/金属串联导电桥） |
| `ChemDummy_Fire` / `ChemDummy_Conductor` / `ChemDummy_Insulated` | `ability_system`, `sdf`, `material` | 3 座 GAS 元素探针假人（验证 `State.Burning` / `State.Wet` / `State.Electrified` 与干燥绝缘对比） |
| `GlassScreen` / `StoneArchWall` / `CrateStack` / `DestructibleStatue` | `destructible_voxel` | 多材质硬度阈值对比（脆性玻璃 vs 石拱墙 vs 可燃木箱 vs 砖雕） |
| `CantileverBridge` | `destructible_voxel` | 显式锚定悬臂木桥（切断左侧支撑端触发连通性失稳坠落） |
| `LabController` | `script` | 交互热键与自动演示控制器（Play 初始静置，不干扰手动涂抹） |
| `MainCamera` / `Cam_PyroOil` / `Cam_CryoElectro` / `Cam_DestructRow` | `camera` | 全景正交主镜头 + 3 个工位透视近景镜头 |
| `LabSun` / `LabWarmAccent` / `LabCoolAccent` / `LabSky` | 灯光 | 冷暖分区双辅光实验室照明 |

## 3. Studio 交互与手工测试步骤

### A. Play 热键快捷演示（由 `LabController` 驱动，进入 Play 默认静置）

| 按键 | 触发工位与效果 |
|---|---|
| `1` | **Bay 1**：点燃油槽西端，观察 `OilFlash` 顺风引爆 `OilBarrelA` → `OilBarrelB` 连锁爆炸 |
| `2` | **Bay 2**：点燃干草草甸西端，观察顺风野火蔓延、焦土着色、热上升气流与 `ChemDummy_Fire` 灼烧 |
| `3` | **Bay 2**：向燃烧草甸喷水灭火，观察 `SteamBurst` 蒸汽云与 `K.ecology` 焦土再生 |
| `4` | **Bay 3**：冰热交替切换——首次喷火融化 `IceBlock` / 冰盆，再次按 `4` 喷霜重冻冰盆与水池边缘 |
| `5` | **Bay 4**：向 `WaterPoolA` 注入脉冲电流，观察闪电沿水池+金属桥击中 `ChemDummy_Conductor` 并在干燥石带处阻断 |
| `6` | **Bay 4**：向干燥绝缘石带泼水架桥并再次放电，观察电流跨越隔断带击中隔离池内的 `ChemDummy_Insulated` |
| `7` | **Bay 5**：轰断 `CantileverBridge` 观察断锚坍塌，并同步对 `GlassScreen` 与 `MetalConductorPillar` 施加 1.4 弱冲击对比 |
| `W` | 循环切换 3D 风场强度（正常东风 `2.2 m/s` → 强阵风 `5.5 m/s` → 无风 `0.0 m/s`） |
| `C` | 循环切换 4 个相机视角（全景 → 油火区 → 冰电区 → 北排破坏区） |
| `Space` | 启停自动巡演模式（每 `3.5s` 依次触发工位 `2 → 1 → 3 → 4 → 5 → 6`） |

### B. `Chem Brush` 与 `Destruct` 手动沙盒验收

1. **化学笔刷手动实验**：
   - 将顶栏编辑器模式切换为 **`Chem Brush`**，点击 **Play**（或 Edit 态预涂后 Play）：
     - 在 Bay 2 干草涂抹 **Fire**，观察 `LabArenaFloor` 地面呈现逐级火焰余烬与暗色焦土，随后涂抹 **Water** 触发蒸汽云；
     - 在 Bay 4 `WaterPoolA` 涂抹 **Electricity** 验证干燥石带阻断电流，再用 **Water** 沿石带画一条水线连接 `WaterPoolB` 后再次涂抹 **Electricity**，观察电流跨越至隔离水池；
     - 在 Bay 3 `IceBlock` 旁涂抹 **Fire** 观察融化，在 `WaterPoolA` 涂抹 **Frost** 观察结晶冰面。
2. **体素破坏与回滚验收**：
   - 切换为 **`Destruct`** 或在 Play 态使用 `Blast` 工具对比轰击 `GlassScreen`、`StoneArchWall`、`CantileverBridge`。
   - 点击 **Stop**，验证地面化学着色、全部 10 个可破坏体素结构、风场与 GAS 假人状态 100% 无损复原。

## 4. 预期效果与关键验收指标

- `LabArenaFloor`（`TerrainComp`）实时呈现火、焦土、冰霜与电流脉络，不再出现地面“无变化”现象。
- 全部化学事件按规则触发：火+油→`OilFlash`/殉爆、火+草+风→顺风蔓延/`ThermalUpdraft`/`Charred`、火+水→`SteamBurst`/`Extinguished`→`K.ecology` 再生、水+霜↔火→`Frozen`/`IceMelted`、电+水/金属→`ElectricArc` 且严格受干燥绝缘带阻断。
- `ChemDummy_Fire` 与 `ChemDummy_Conductor` 自动同步 `State.Burning` / `State.Electrified` GAS 标签，`ChemDummy_Insulated` 在绝缘隔断期间保持未通电。
- Stop 回滚后实体数量、体素完整度与化学场状态精确清零还原。

## 5. 关联脚本与自动化回归测试

- **关联文件**：
  - [scenes/chemistry_destruct_lab.ron](res://scenes/chemistry_destruct_lab.ron)
  - [scripts/behaviors/chemistry_destruct_lab.luau](res://scripts/behaviors/chemistry_destruct_lab.luau)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-samples chemistry_destruct_lab_preset_structure_and_ron_roundtrip
  cargo test -p engine-runtime chemistry_destruct_lab_luau_controller_passes_syntax_check
  cargo test -p engine-runtime chemistry_destruct_lab_scene_reactions_ice_melt_chain_blast_and_rollback
  ```
