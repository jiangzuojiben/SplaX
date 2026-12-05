# Gameplay Arena（KCC 角色控制、触发器与 2.5D 导航网格竞技场）

[加载测试场景](res://scenes/gameplay_arena.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/gameplay_arena.ron`（32 个实体）
- **所属分类**：Gameplay, UI, Input & Audio
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 综合测试 `engine-gameplay` 核心玩法框架：
    - **KCC 运动学角色控制器（`character_controller`）**：WASD 移动、跳跃、台阶自动迈上（`ShrineStep1` → `ShrineStep2` → `ElevatedShrinePlatform`）、速度属性同步动画状态机；
    - **Luau 触发器体积（`trigger_volume`）**：治疗圣坛（`behaviors/heal_shrine`）、火焰陷阱（`behaviors/fire_trap`）、感应开关门（`behaviors/gate_sensor` 控制 `CrystalGate` 开闭）；
    - **2.5D 导航网格（`ArenaNavGrid`）与 AI 寻路（`nav_agent`）**：守卫巡逻（`PatrolGuard`）与追击傀儡（`ChaserGolem`），并在**炸毁木桥（`WoodenBridge`）后自动重建 NavGrid、AI 动态改道绕行 `SouthCauseway`**。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 玩法角色 |
|---|---|---|
| `WestCourtyardFloor` / `EastKeepFloor` / `SouthCauseway` | `sdf`, `material` | 西庭院、东堡垒及南侧备选堤道 |
| `ShrineStep1` / `ShrineStep2` / `ElevatedShrinePlatform` | `sdf`, `material` | 阶梯式神殿高台（检验 KCC 自动跨阶高度） |
| `WoodenBridge` | `destructible_voxel`, `material` | 连接东西两区的可破坏木桥（炸毁后触发 NavGrid 局部重烘焙） |
| `CrystalGate` / `StonePillar` / `WatchtowerDeck` | `sdf`, `material` | 可控水晶门、掩体石柱与瞭望甲板 |
| `ArenaChemistryField` | `environment_field` | 竞技场元素场（响应陷阱灼烧与环境状态） |
| `PlayerKnight`（含 Body/Helm/Shield） | `character_controller`, `ability_system`, `skeleton`, `anim_player` | 玩家操控骑士（WASD 移动、Space 跳跃、自动动画同步） |
| `PatrolGuard`（含 Body/Helm） | `character_controller`, `nav_agent`, `skeleton`, `anim_player` | 沿路径巡逻的 AI 守卫 |
| `ChaserGolem`（含 Torso） | `character_controller`, `nav_agent` | 追踪目标的 AI 傀儡 |
| `ArenaNavGrid` | `nav_grid` | 2.5D 可通行导航网格 |
| `HealShrineTrigger` / `HealShrineCrystal` | `trigger_volume`, `script` (`behaviors/heal_shrine`) | 治疗圣坛触发区（进入回血） |
| `TrapZoneTrigger` / `TrapRunePlate` | `trigger_volume`, `script` (`behaviors/fire_trap`) | 火焰符文陷阱（进入扣血/引燃） |
| `GateSensorTrigger` / `GateSensorPad` | `trigger_volume`, `script` (`behaviors/gate_sensor`) | 水晶门压力感应踏板（踩上开启 `CrystalGate`） |
| `StudioSun` / `ShrineEmeraldLight` / `CrystalGateLight` / `ArenaSkyLight` / `MainCamera` | 灯光与相机 | 场景布光与主相机 |

## 3. Studio 交互与手工测试步骤

1. **KCC 移动、跨阶与触发器测试（Play 模式）**：
   - 打开底部 `Output Log`，点击 **Play**。
   - 使用 **W / A / S / D** 控制 `PlayerKnight` 移动、**Space** 跳跃、**Shift** 冲刺：
     - 走上 `ShrineStep1` → `ShrineStep2` → `ElevatedShrinePlatform`，确认平顺跨阶不卡脚；
     - 分别走入 `TrapRunePlate`（扣血/触发陷阱）、`HealShrineCrystal`（回血）与 `GateSensorPad`（观察 `CrystalGate` 开启/隐藏）。
2. **断桥动态重寻路测试**：
   - 在 Play 模式下切换工具栏为 **`Blast`**，点击炸毁连接东西两侧的 `WoodenBridge`。
   - 观察 `PatrolGuard` / `ChaserGolem` 在木桥断裂后不再尝试走断桥掉下深渊，而是经 `ArenaNavGrid` 重算改道通过 `SouthCauseway` 绕行。
   - 点击 **Stop**，确认木桥、角色坐标、血量与导航网格完全复原。

## 4. 预期效果与关键验收指标

- `PlayerKnight` 移动速度实时驱动骨骼 `Speed` / `Grounded` / `Moving` 动画参数，迈阶平滑无抖动。
- 三组 Luau 触发器准确触发 `on_trigger_enter` / `stay` / `exit`。
- 炸桥后 `ArenaNavGrid` 实时重建，AI 代理成功切换至备选路径无卡死。

## 5. 关联脚本与自动化回归测试

- **内置示例脚本**：`behaviors/heal_shrine`、`behaviors/fire_trap`、`behaviors/gate_sensor`（由 `engine-samples/src/demo_scripts.rs` 注册）
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime gameplay_arena_kcc_steps_anim_sync_luau_triggers_and_stop_rollback
  cargo test -p engine-runtime gameplay_arena_bridge_blast_rebuilds_navgrid_reroutes_ai_and_exposes_openrpc
  cargo test -p engine-runtime gameplay_arena_scene_ron_patrol_nav_and_render
  ```
