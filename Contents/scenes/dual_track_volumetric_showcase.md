# Dual-Track Volumetric Showcase（双轨体积渲染同屏对比）

[加载测试场景](res://scenes/dual_track_volumetric_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/dual_track_volumetric_showcase.ron`
- **所属分类**：Rendering & Volumetric
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 同屏对比 SplaX 两条独立的体积渲染技术路线：
    - **Track A（Smolder / Froxel 栅格体素体积）**：包括体素积云（`TrackA_SmolderCumulusCloud`）、MPM 粒子注入体素网格（`TrackA_MpmInjectDustEmitter` → `TrackA_MpmInjectVoxelVolume`）与共享流体火盆（`SharedFluidBrazier`）。
    - **Track B（原生 Volumetric Gaussians 体积高斯云）**：包括离线烘焙体积高斯云（`TrackB_GaussianCumulusCloud`）与 MPM 直接渲染为体积烟雾高斯粒子（`TrackB_MpmDirectSmokeGaussians`）。
  - 便于美术与图形程序员直接对比双轨方案在像素风格化边缘、体积光穿透、粒子与风场响应以及帧耗时上的权衡。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 所属轨道与角色 |
|---|---|---|
| `ArenaFloor` / `CenterBrazierPedestal` | `sdf`, `material` | 对比场地地面与中央火盆底座 |
| `LeftComparisonPillar` / `RightComparisonPillar` | `sdf`, `material` | 左/右对比区定位立柱（左 Track A / 右 Track B） |
| `TrackA_SmolderCumulusCloud` | `volume` | **Track A**：Smolder 体素积云 |
| `TrackB_GaussianCumulusCloud` | `splat_asset`, `material` | **Track B**：原生 3DGS 体积高斯云 |
| `TrackA_MpmInjectDustEmitter` | `particle_volume`, `mpm_body`, `material` | **Track A**：MPM 粉尘粒子发射源 |
| `TrackA_MpmInjectVoxelVolume` | `volume` | **Track A**：接收 MPM 密度注入的体素网格 |
| `TrackB_MpmDirectSmokeGaussians` | `particle_volume`, `mpm_body`, `material` | **Track B**：直接以体积高斯渲染的 MPM 烟雾粒子 |
| `SharedFluidBrazier` | `volume` | 中央共享实时流体火盆烟雾 |
| `ArenaCrossWind` | `force_field` | 横向穿堂风（同时吹动 Track A 与 Track B 的动态烟尘） |
| `SunLight` / `CenterFirePointLight` / `RightSmokeSpotLight` | `directional_light`, `point_light`, `spot_light` | 太阳光、中央火光与右侧烟雾聚光灯 |
| `ShowcaseCamera` | `camera` | 双轨对称对比主镜头 |

## 3. Studio 交互与手工测试步骤

1. **静态积云双轨对比（Edit 模式）**：
   - 加载场景后，分别观察左侧 `TrackA_SmolderCumulusCloud` 与右侧 `TrackB_GaussianCumulusCloud` 的轮廓颗粒感、透明混合层次与受光表现。
   - 在 `Outliner` 交替隐藏/显示 Track A 或 Track B 实体，结合顶部工具栏的 **FPS / frame_ms** 及 `Window -> Profiler` 面板对比两条管线的渲染开销。
2. **动态 MPM 烟尘双轨对比（Play 模式）**：
   - 点击 **Play**，观察在 `ArenaCrossWind` 吹拂下：
     - 左侧 `TrackA_MpmInjectDustEmitter` 持续把密度注入 `TrackA_MpmInjectVoxelVolume` 形成体素雾团；
     - 右侧 `TrackB_MpmDirectSmokeGaussians` 直接以柔化体积高斯随风飘移；
     - 中央 `SharedFluidBrazier` 实时翻腾烟雾。
   - 可切换 Play 工具栏的 `Blast` 工具在场中施加脉冲，观察两条轨道的瞬时物理扰动响应。

## 4. 预期效果与关键验收指标

- 左（Track A）右（Track B）两大对比区均正常渲染且非全黑，深度排序与硬表面立柱无遮挡错误。
- Play 模式下两条轨道的 MPM 粒子均受横向风场驱动发生平滑位移，且注入体素网格实时更新。
- Stop 后两轨 MPM 与流体状态均干净回滚至初始 Edit 快照。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/dual_track_volumetric_showcase.ron](res://scenes/dual_track_volumetric_showcase.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime phase_d_dual_track_showcase_mpm_smoke_and_gaussian_cloud_comparison
  cargo test -p engine-runtime render_sort_mode_parity_and_pbr_volumetric_scenes
  ```
