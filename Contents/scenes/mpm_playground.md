# MPM 6-Material Playground（统一 6 材质 MLS-MPM 物理游乐场）

[加载测试场景](res://scenes/mpm_playground.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/mpm_playground.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 在单个标准竞技场内同场展示并验证 SplaX 统一 GPU MLS-MPM 物理求解器的 **全部 6 类连续介质材料 + 统一布料 + 风场**：
    1. 弹性体（Fixed Corotated `ElasticJellyCube`）
    2. 动态刚体（Müller Shape Matching `DynamicRigidCrate`）
    3. 运动学扫帚/碰撞体（`KinematicSweeper`）
    4. 颗粒沙堆（Drucker-Prager `SandMound`）
    5. 可破碎雪球（Stomakhin Snow `Snowball`）
    6. 弱可压缩流体（`WaterSplash`）
    7. 双向耦合布料（`ClothBanner`）与风场（`BreezeWind`）
  - 验证 Edit → Play 零拷贝 GPU Splat 实时写入与 Stop 瞬间无损回滚。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 物理材质与角色 |
|---|---|---|
| `StoneArenaFloor` | `sdf`, `material` | 静态石质碰撞地面（Coulomb SDF 摩擦边界） |
| `ElasticJellyCube` | `sdf`, `material`, `mpm_body` | 弹性果冻方块（落地回弹、受冲击形变恢复） |
| `DynamicRigidCrate` | `sdf`, `material`, `mpm_body` | 动态刚体木箱（形状保持与刚性碰撞翻滚） |
| `KinematicSweeper` | `sdf`, `material`, `mpm_body` | 运动学往复推扫机构（主动撞击其他材质体） |
| `SandMound` | `sdf`, `material`, `mpm_body` | 颗粒沙堆（塌落形成自然休止角） |
| `Snowball` | `sdf`, `material`, `mpm_body` | 可塑性/脆性雪球（撞击地面产生断裂与碎裂） |
| `WaterSplash` | `particle_volume`, `material`, `mpm_body` | 流体水团（落地溅射摊开） |
| `ClothBanner` | `cloth`, `material`, `mpm_body` | 悬挂布料旗帜（与 MPM 网格双向耦合，受微风摆动） |
| `BreezeWind` | `force_field` | 定向微风力场 |
| `SunLight` / `MainCamera` | `directional_light`, `camera` | 场景主光与主镜头 |

## 3. Studio 交互与手工测试步骤

1. **启动实时物理仿真**：
   - 点击工具栏 **Play**，观察 6 种材质同时受重力下落、与 `StoneArenaFloor` 及 `KinematicSweeper` 发生双向耦合交互。
   - 在顶部 Play 工具栏切换 4 种交互工具亲自测试：
     - `Pick`：旋转镜头与点击拾取
     - `Blast`：在视口点击引爆径向冲击波，吹散沙堆、雪球与水花
     - `Throw Jelly`：向点击方向发射新的弹性果冻
     - `Throw Crate`：向点击方向发射新的动态刚体木箱
2. **求解器参数调优（World Settings）**：
   - 打开右侧 `World Settings` 面板，实时拖动 `Gravity Y`、`Substeps`（4–24）、`Damping` 滑块，或点击 `Trigger Center Impulse` 观察全场受中心脉冲抛起的效果。
3. **单帧步进与回滚验证**：
   - 点击 **Pause** 后多次点击 **Step** 逐帧检视形变与碰撞细节；最后点击 **Stop**，确认所有粒子和实体 100% 瞬间还原至初始 Edit 状态。

## 4. 预期效果与关键验收指标

- 材质物理特征鲜明：果冻弹跳复原、木箱保形刚性、沙堆坍塌成锥、雪球受力碎裂、水团流动飞溅、旗帜随风摇曳。
- 粒子数、刚体数、布料数与力场数在 `World Settings` 中正确统计，无 NaN 飞点或数值爆炸。
- Edit ↔ Play 切换流畅，Stop 后实体数与静态 Splat 缓冲零偏差。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/mpm_playground.ron](res://scenes/mpm_playground.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime all_builtin_presets_load_and_ron_roundtrip
  cargo test -p engine-runtime all_scenes_deserialize_roundtrip_step_render_and_rollback
  ```
