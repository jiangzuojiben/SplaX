# MPM Stress Lab（全材质高压测试舱、可撕裂布料与多力场实验室）

[加载测试场景](res://scenes/mpm_stress_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/mpm_stress_lab.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 在更高粒子密度与极端外力环境下压力测试统一 MLS-MPM 求解器的稳定性：
    - 6 大材料分舱（弹性/流体/沙/雪/动态刚体/运动学振荡器）+ 静态斜坡碰撞（`AngledStaticRamp`）
    - **可撕裂布料**（`TearableClothBanner`、`TearableClothFlag`，基于应力/拉伸阈值撕裂）
    - **全部 4 种力场同场叠加**（旋涡 `VortexForceField`、径向爆炸 `RadialExplosionField`、局部重力区 `GravityZoneField`、强风 `StrongWindField`）
  - 验证多子步求解下无数值发散（NaN/Inf）、GPU 性能预算可控以及 Stop 完整回滚。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 测试舱 / 力场作用 |
|---|---|---|
| `StoneArenaFloor` / `AngledStaticRamp` | `sdf`, `material` | 地面与倾斜静态碰撞斜坡（测试摩擦滑动与滚动） |
| `ElasticJellyBay` | `sdf`, `material`, `mpm_body` | 弹性果冻测试舱 |
| `FluidSplashBay` | `particle_volume`, `material`, `mpm_body` | 流体飞溅测试舱 |
| `SandMoundBay` | `sdf`, `material`, `mpm_body` | 颗粒沙堆测试舱 |
| `SnowBallBay` | `sdf`, `material`, `mpm_body` | 脆性雪球测试舱 |
| `DynamicRigidCrateBay` | `sdf`, `material`, `mpm_body` | 动态刚体木箱测试舱（沿斜坡滚落碰撞） |
| `KinematicOscillatorBay` | `sdf`, `material`, `mpm_body` | 运动学往复振荡器（持续挤压周边粒子） |
| `TearableClothBanner` / `TearableClothFlag` | `cloth`, `material`, `mpm_body` | 两块可撕裂布料（强风与冲击下撕裂） |
| `VortexForceField` | `force_field` | 旋涡力场（卷起周边粒子形成涡流） |
| `RadialExplosionField` | `force_field` | 径向爆炸力场（向外推散材料） |
| `GravityZoneField` | `force_field` | 局部异常重力区（测试区域重力覆写） |
| `StrongWindField` | `force_field` | 强风力场（对可撕裂布料施加高张力） |
| `LabSunLight` / `LabSkyLight` / `LabAccentLight` / `MainCamera` | 灯光与相机 | 实验室三点照明与主视角 |

## 3. Studio 交互与手工测试步骤

1. **压力运行与力场检视**：
   - 在 Edit 模式打开 `Outliner`，分别选中 4 个 `force_field` 实体，在 `Details` 检查其类型、作用半径与强度参数。
   - 打开 `Window -> Profiler`，然后点击 **Play**，持续观察 5–10 秒：
     - 检查 `TearableClothBanner` / `TearableClothFlag` 在强风与爆炸力场下剧烈拉扯或撕裂；
     - 检查流体、沙、雪在斜坡、旋涡与重力区中稳定运动；
     - 检查 `Profiler` 中物理步进（MPM）耗时与整体帧率。
2. **交互干扰与回滚**：
   - 使用 Play 工具栏的 `Blast` 连续点击布料和颗粒堆，观察撕裂扩散与粒子飞溅。
   - 在 `Outliner` 临时取消勾选某个力场（如关闭 `RadialExplosionField`）后再次 Play，对比单独旋涡或强风的作用。
   - 点击 **Stop**，确认所有撕裂布料与飞散粒子无损恢复。

## 4. 预期效果与关键验收指标

- 极端组合力场下求解器保持数值稳定，无整块粒子消失或闪退。
- `AngledStaticRamp` 准确阻挡并引导刚体与颗粒沿斜面滑落，无明显穿模。
- 4 类力场独立生效，Stop 回滚后实体系数与初始状态完全一致。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/mpm_stress_lab.ron](res://scenes/mpm_stress_lab.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime mpm_stress_lab_scene_all_materials_force_fields_and_rollback
  ```
