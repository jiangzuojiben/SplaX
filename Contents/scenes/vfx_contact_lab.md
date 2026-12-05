# VFX & Contact Lab（粒子配方、双轨刀光与接触响应矩阵实验室）

[加载测试场景](res://scenes/vfx_contact_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/vfx_contact_lab.ron`
- **所属分类**：Motion, VFX & Cinematics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 全面测试 `engine-vfx` 资产化粒子特效与接触响应系统：
    - **3 种粒子发射器空间与触发模式**：世界空间含子发射器（`EmitterWorldSubEmitters`）、局部空间轨道跟随（`EmitterLocalOrbit`）、手动触发待机（`EmitterManualStandby`）；
    - **双轨 `ribbon_trail` 拖尾对比**：不透明像素刀光（`PixelSlashBlade`） vs 体积柔光拖尾（`VolumetricTrailOrb`）；
    - **4 材质接触响应测试垫（`surface_material`）**：金属（`PadMetal`）、石材（`PadStone`）、木材（`PadWood`）、水面（`PadWater`），验证接触矩阵（`.contacts.ron`）按材质对自动分发 VFX、音效与震动反馈。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `VfxLabFloor` | `sdf`, `material`, `surface_material` | 实验室基准地面 |
| `PadMetal` / `PadStone` / `PadWood` / `PadWater` | `sdf`, `material`, `surface_material` | 4 块不同物理表面材质标签的接触响应测试垫 |
| `EmitterWorldSubEmitters` | `sdf`, `material`, `vfx_emitter` | 世界空间粒子发射器（支持粒子死亡/碰撞触发子发射器） |
| `EmitterLocalOrbit` | `sdf`, `material`, `vfx_emitter` | 局部空间粒子发射器（粒子随发射器整体坐标同步移动） |
| `EmitterManualStandby` | `sdf`, `material`, `vfx_emitter` | 手动爆发测试发射器（默认待机，供按需触发 Burst） |
| `SlashSweepRail` | `spline` | 刀光与能量球沿轨高速挥砍的样条路径 |
| `PixelSlashBlade` | `sdf`, `material`, `ribbon_trail`, `spline_follower`, `surface_material` | 沿轨挥舞的刀刃（拖出硬边像素不透明刀光） |
| `VolumetricTrailOrb` | `sdf`, `material`, `ribbon_trail`, `spline_follower` | 沿轨飞行的能量球（拖出柔化体积光尾迹） |
| `VfxLabSun` / `VfxLabSky` / `VfxLabWarmLight` / `MainCamera` | 灯光与相机 | 实验室照明与主视角 |

## 3. Studio 交互与手工测试步骤

1. **实时粒子与双轨拖尾观察（Play 模式）**：
   - 点击 **Play**，观察：
     - `EmitterWorldSubEmitters` 持续喷射粒子并触发二次子爆发；
     - `EmitterLocalOrbit` 粒子紧跟局部坐标系；
     - `PixelSlashBlade` 与 `VolumetricTrailOrb` 沿 `SlashSweepRail` 高速扫掠，对比硬边像素刀光与体积柔光尾迹。
2. **手动爆发与接触响应测试**：
   - 选中 `EmitterManualStandby`，在 `Details -> VFX Emitter` 点击手动触发爆发（Burst），观察瞬时粒子生成。
   - 在 `Details -> VFX Emitter` 调整发射速率、生命周期或切换颜色/大小曲线；也可通过 CLI `splax vfx ...` 向 `PadMetal` / `PadStone` / `PadWood` / `PadWater` 发射接触事件，观察 4 块垫板产生各不相同的火花、碎石、木屑与水花特效。
   - 点击 **Stop**，验证所有存活粒子与拖尾缓冲清空回滚。

## 4. 预期效果与关键验收指标

- 世界空间粒子遗留在原路径形成轨迹，局部空间粒子随父节点刚性平移。
- 两条 `ribbon_trail` 拖尾连续平滑、尾端自然渐变衰减，无折角断裂。
- 4 种材质垫接触矩阵查询命中率 100%，Stop 后粒子与接触印记清零。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/vfx_contact_lab.ron](res://scenes/vfx_contact_lab.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime vfx_contact_lab_scene_emitters_ribbons_contacts_and_rollback
  cargo test -p engine-runtime vfx_e2e_recipes_dual_track_ribbon_contact_matrix_and_rollback
  ```
