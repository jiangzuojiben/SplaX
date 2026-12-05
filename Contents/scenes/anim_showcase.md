# Anim Showcase（骨骼动画、武器挂点与蒙皮展示）

[加载测试场景](res://scenes/anim_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/anim_showcase.ron`
- **所属分类**：Motion, VFX & Cinematics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 验证 `engine-anim` 完整骨骼动画栈：
    - 分层刚体人偶骨骼（`KnightPuppet` 及其 13 个子部位）的层次变换驱动；
    - 骨骼挂点（`bone_socket`：`KnightWarhammer` 战锤与 `KnightShield` 盾牌随手臂骨骼精确跟随）；
    - GPU 蒙皮变形体（`SkinnedSlime`，单个 SDF Splat 网格随多根骨骼平滑加权蒙皮形变）；
    - 动画事件（AnimNotify）与 GAS 技能（[anim_slam.luau](res://scripts/abilities/anim_slam.luau)）联动击飞 `SlimeTargetJelly`。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `StoneArenaFloor` | `sdf`, `material` | 动画展示竞技场石质地面 |
| `KnightPuppet` | `skeleton`, `anim_player`, `ability_system` | 骑士骨骼根节点与状态机/片段播放器 |
| `KnightPelvis` / `Torso` / `Head` / `LeftLeg` / `RightLeg` / `LeftArm` / `RightArm` / `RightForearm` / `Cape` / `Plume` | `sdf`, `material` | 绑定在骑士骨骼树上的分体护甲、斗篷与头羽 |
| `KnightWarhammer`（含 `WarhammerShaft`） | `sdf`, `material`, `bone_socket` | 挂接在右手骨骼的战锤（测试 `bone_socket` 局部偏移与旋转跟随） |
| `KnightShield` | `sdf`, `material`, `bone_socket` | 挂接在左手骨骼的盾牌 |
| `SkinnedSlime` | `sdf`, `material`, `skeleton`, `anim_player` | 骨骼线性混合蒙皮（LBS）果冻史莱姆 |
| `SlimeTargetJelly` | `sdf`, `material`, `mpm_body`, `ability_system` | MPM 弹性果冻靶标（承接战锤重击冲击） |
| `SunLight` / `MainCamera` | `directional_light`, `camera` | 标准光照与正面展示镜头 |

## 3. Studio 交互与手工测试步骤

1. **动画时间轴检视（Edit 模式预览）**：
   - 打开 `Window -> Anim Timeline`（或切换工作区预设 `Cinematics & VFX`）。
   - 在 `Outliner` 选中 `KnightPuppet`，在 `Anim Timeline` 中切换播放不同的动画片段（Idle / Walk / Slam 等）并拖动时间滑块，观察骑士四肢、披风以及 `KnightWarhammer` / `KnightShield` 挂点的精准同步。
   - 切换选中 `SkinnedSlime`，拖动时间轴观察连续弹性蒙皮伸缩变形。
2. **Play 模式与动画技能联动**：
   - 点击 **Play**，观察 `KnightPuppet` 与 `SkinnedSlime` 自动循环播放骨骼动画。
   - 在 `Details -> Ability System` 触发 `anim_slam` 技能，观察挥锤动画到达命中帧（AnimNotify）时触发范围冲击，击打 `SlimeTargetJelly` 产生弹性飞散。
   - 点击 **Stop**，确认骨骼姿态与靶标回滚至初始绑定态。

## 4. 预期效果与关键验收指标

- `KnightWarhammer` 与 `KnightShield` 始终牢牢贴合手腕挂点，挥动过程中无脱节或延迟一帧。
- `SkinnedSlime` 表面 Splat 随骨骼平滑拉伸压缩，无撕裂或法线错乱。
- 动画状态机切换过渡平滑，Edit 态时间轴预览退出后可干净还原初始姿态。

## 5. 关联脚本与自动化回归测试

- **关联脚本**：[scripts/abilities/anim_slam.luau](res://scripts/abilities/anim_slam.luau)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime all_builtin_presets_load_and_ron_roundtrip
  cargo test -p engine-runtime all_scenes_deserialize_roundtrip_step_render_and_rollback
  ```
