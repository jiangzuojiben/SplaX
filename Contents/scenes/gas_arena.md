# GAS Arena（Luau + Gameplay Ability System 战斗竞技场）

[加载测试场景](res://scenes/gas_arena.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/gas_arena.ron`
- **所属分类**：Gameplay, UI, Input & Audio
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 验证 `engine-gas`（Gameplay Ability System）与 `engine-script`（沙箱 Luau VM）及 MPM 物理的闭环联动：
    - 属性集（HP / Mana / Shield / MoveSpeed）、GameplayTag（冷却/眩晕/护盾/燃烧）、周期性 GameplayEffect（持续灼烧 DoT）与 GameplayCue 视觉/音效表现；
    - 英雄技能脚本释放（`fire_dot`、`frost_nova`、`arcane_shield`、`gravity_slam` 等）与受击木桩脚本响应（`behaviors/training_dummy`）；
    - 技能范围冲击波实时作用于同场 MPM 果冻（`ArenaJelly`）、刚体箱（`ArenaCrate`）与沙堆（`ArenaSand`）。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 角色与测试重点 |
|---|---|---|
| `StoneArenaFloor` | `sdf`, `material` | 竞技场石板地面 |
| `HeroKnight` | `sdf`, `material`, `ability_system` | 英雄骑士（持有 GAS 属性集与多个 Luau 技能定义） |
| `TrainingDummy` | `sdf`, `material`, `ability_system`, `script` | 训练假人（挂载 `behaviors/training_dummy`，受击闪白、记录伤害并触发回复逻辑） |
| `ArenaJelly` | `sdf`, `material`, `mpm_body` | 弹性果冻块（承接重力砸击等技能冲量） |
| `ArenaCrate` | `sdf`, `material`, `mpm_body` | 动态刚体木箱 |
| `ArenaSand` | `sdf`, `material`, `mpm_body` | 颗粒沙堆 |
| `SunLight` / `MainCamera` | `directional_light`, `camera` | 竞技场定向光与主镜头 |

## 3. Studio 交互与手工测试步骤

1. **检查 GAS 与脚本绑定（Edit 模式）**：
   - 在 `Outliner` 选中 `HeroKnight`，打开 `Details -> Ability System` 检查已授予的能力列表、属性初值与当前 Tag。
   - 选中 `TrainingDummy`，查看其 `Script` 组件绑定了 `behaviors/training_dummy`；可点击下方脚本链接在 `Asset Viewer` 中直接审阅并测试语法检查（`Check Syntax`）。
2. **Play 技能释放与热重载**：
   - 打开底部 `Output Log`（便于观察 `combat_cues` 与 `training_dummy` 日志输出），点击 **Play**。
   - 选中 `HeroKnight` 在 `Details -> Ability System` 触发不同技能，观察 `TrainingDummy` 血量/状态 Tag 变化、材质受击闪白以及 `ArenaJelly` / `ArenaCrate` / `ArenaSand` 的物理飞溅。
   - 尝试修改 [training_dummy.luau](res://scripts/behaviors/training_dummy.luau) 后点击 `Tools -> Reload Scripts`，验证 Luau 热重载立即生效。
   - 点击 **Stop**，确认血量、Tag、冷却与 MPM 物体全部复位。

## 4. 预期效果与关键验收指标

- 释放持续伤害技能（如 `fire_dot`）后，`TrainingDummy` 周期性扣血并附带燃烧 Tag，受击时触发闪色与 Cue 日志。
- 范围物理技能（如 `gravity_slam`）同时对 MPM 物体施加真实冲量。
- 冷却与蓝耗规则生效，Stop 回滚后 GAS 属性恢复初始满值。

## 5. 关联脚本与自动化回归测试

- **关联脚本**：
  - [scripts/behaviors/training_dummy.luau](res://scripts/behaviors/training_dummy.luau)
  - [scripts/cues/combat_cues.luau](res://scripts/cues/combat_cues.luau)
  - [scripts/abilities/fire_dot.luau](res://scripts/abilities/fire_dot.luau)
  - [scripts/abilities/frost_nova.luau](res://scripts/abilities/frost_nova.luau)
  - [scripts/abilities/arcane_shield.luau](res://scripts/abilities/arcane_shield.luau)
  - [scripts/abilities/gravity_slam.luau](res://scripts/abilities/gravity_slam.luau)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-script
  cargo test -p engine-runtime all_scenes_deserialize_roundtrip_step_render_and_rollback
  ```
