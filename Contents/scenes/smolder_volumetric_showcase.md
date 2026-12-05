# Smolder Real-Time Volumetric Showcase（Smolder 实时体积光雾展示）

[加载测试场景](res://scenes/smolder_volumetric_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/smolder_volumetric_showcase.ron`
- **所属分类**：Rendering & Volumetric
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 完整验证 Smolder 6 阶段实时体积渲染与体素烟雾仿真管线：
    - 实时流体火盆烟雾仿真（浮力、涡度、风场平流）
    - 程序化积云体积（`CumulusCloud`）与毒性迷雾（`EmeraldToxicMist`）
    - 点光源 / 聚光灯 / 太阳光的体积丁达尔散射与深度遮挡
    - **游戏玩法集成**：潜行英雄（`StealthHero`）与巡逻守卫（`PatrolGuard`）之间的体积烟雾视线（LOS）遮挡检测及 GAS 烟雾弹能力联动。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `SanctumFloor` / `ArchPillarLeft` / `ArchPillarRight` / `ArchLintel` | `sdf`, `material` | 圣殿石拱门与庭院地面（检验体积雾与硬表面深度遮挡） |
| `BrazierPedestal` | `sdf`, `material` | 庭院中央火盆底座 |
| `LiveFluidBrazierSmoke` | `volume` | 实时 GPU/CPU 流体烟雾体积（从火盆升腾并受风场驱动） |
| `CumulusCloud` | `volume` | 空中高密度积云体积（检验太阳散射与柔光穿透） |
| `EmeraldToxicMist` | `volume` | 贴地翡翠色毒雾体积（检验颜色吸收与气体密度查询） |
| `CourtyardWind` | `force_field` | 庭院风场（吹偏火盆烟柱与迷雾） |
| `StealthHero` | `sdf`, `material`, `ability_system` | 潜行角色（携带 GAS `smoke_grenade` 等烟雾相关能力） |
| `PatrolGuard` | `sdf`, `material` | 守卫目标（用于验证体积烟雾对视线的阻断效果） |
| `SunLight` / `BrazierPointLight` / `SanctumSpotLight` | `directional_light`, `point_light`, `spot_light` | 驱动体积光柱与火盆散射的 3 盏光源 |
| `MainCamera` | `camera` | 庭院展示主相机 |

## 3. Studio 交互与手工测试步骤

1. **静态与实时体积检视**：
   - 加载场景后，在 Edit 模式下选中 `LiveFluidBrazierSmoke`、`CumulusCloud`、`EmeraldToxicMist`，在 `Details -> Volume` 查看体素网格分辨率、消光系数、相函数各向异性（g）与发射光设置。
   - 调整 `SanctumSpotLight` 或 `BrazierPointLight` 的位置与强度，观察雾气内部的体积散射光锥实时变化。
2. **流体烟雾仿真（Play 模式）**：
   - 点击 **Play**，观察 `LiveFluidBrazierSmoke` 烟柱受浮力向上翻涌，并受 `CourtyardWind` 向侧方飘散。
   - 可在 Edit 模式下增强或反向 `CourtyardWind` 风速，再次 Play 观察烟雾偏折方向改变。
   - 旋转视角绕过 `ArchPillarLeft` / `ArchPillarRight`，确认石拱门前后体积雾深度裁剪正确、无穿帮。

## 4. 预期效果与关键验收指标

- 火盆烟雾呈现连续上升翻滚的烟柱，底部被火盆点光源照亮、顶部逐渐稀薄消散。
- `CumulusCloud` 边界柔和有层次，`EmeraldToxicMist` 贴地弥漫呈现翠绿氛围。
- 体积烟雾可准确响应空间密度/视线查询（`volume_query`），在 `StealthHero` 与 `PatrolGuard` 之间形成有效 LOS 遮挡。
- Stop 后体积仿真状态干净复位，无 GPU 显存泄漏或画面黑屏。

## 5. 关联脚本与自动化回归测试

- **关联脚本**：[scripts/abilities/smoke_grenade.luau](res://scripts/abilities/smoke_grenade.luau)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime phase6_smolder_showcase_and_gas_smoke_grenade_los_blocking
  cargo test -p engine-runtime volumetric_procedural_shapes_and_multipass_gpu_safety
  ```
