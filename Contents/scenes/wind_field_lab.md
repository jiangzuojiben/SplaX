# Wind Field Lab（统一 3D 战神式风场实验室）

[加载测试场景](res://scenes/wind_field_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/wind_field_lab.ron`
- **所属分类**：World, Terrain & Physics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 综合验证参考《战神（God of War, 2018）》GDC/SIGGRAPH 2019 分享并融合《对马岛之魂》《塞尔达传说》理念构建的统一 3D 风场系统（`engine-wind` + `engine-gpu`）：
    - **GPU 3D 欧拉流体风场**：`32×16×32` `Rgba16Float` 局部流体网格（整数体素滚动、Jacobi 压力投影、涡度约束、半拉格朗日平流与 SDF 障碍物绕流）；
    - **解析式 Wind Motors**：龙卷涡旋（`VortexTornadoMotor`）、脉冲定向阵风（`WestGustMotor`）及化学营火自动注入的上升热气流（`ThermalUpdraft`）；
    - **Pixel-GS 交互式植被弯曲**：树林与草丛挂接 `WindResponderComp`，由独立 GPU Pre-Pass（`GpuWindFoliage`）执行 Spring-Damper 弹簧阻尼与根部长度保持圆弧弯曲（Arc Length Fix）；
    - **跨子系统统一联动**：MLS-MPM 布料战旗/白雪零额外 Storage Buffer 采样 3D 风场纹理、VFX 飘叶与风格化风丝（Wind Streaks）轨迹、化学火焰顺风蔓延与热上升气流双向耦合、空间风声 RTPC 调制。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 材质与测试重点 |
|---|---|---|
| `WindMeadowFloor` | `sdf`, `material` | 高地草坪基准地面 |
| `WindbreakPillar` | `sdf`, `material` | 石质挡风柱（验证 3D 流体绕障偏转与背风尾流） |
| `UnifiedWindField` | `wind_field` | 全局 3D 混合风场控制器（主风向、行进阵风波、涡度、风丝与调试矢量场开关） |
| `VortexTornadoMotor` | `wind_motor` | 东侧龙卷涡旋马达（切向旋转 + 向心吸力 + 上升气流） |
| `WestGustMotor` | `wind_motor` | 西侧脉冲定向阵风马达（周期阵风推进） |
| `PineTree_*` / `AutumnTree_*` | `sdf`, `material`, `wind_responder` | 5 棵风格化松树/秋树（验证树冠弹簧阻尼顺风弯曲、弧长保持与高频叶尖颤动） |
| `GrassTuft_1..6` | `sdf`, `material`, `wind_responder` | 6 簇草丛（更低刚度、更大倾角，与树林形成摇摆层次感） |
| `WindBanner_Crimson` / `WindBanner_Azure` | `cloth`, `mpm_body`, `material` | 两面左侧固定的 MLS-MPM 战旗（验证布料与植被共享同一 3D 风场方向与阵风波） |
| `WindSnowFlurry` | `particle_volume`, `mpm_body` | 轻质 MPM 雪花团（随风漂移并在涡旋附近卷扬） |
| `CampfireChemistryField` | `environment_field` | 燃烧营火与干草燃料区（风场推动火焰顺风蔓延，火源反向注入热上升气流柱） |
| `WindLeavesEmitter` | `vfx_emitter` | 内置 `wind_leaves` 飘叶发射器（受 3D 风场阻力与湍流吹拂） |
| `WindAudioBank` | `audio_bank`, `audio_source` | `AmbientWindLoop` 环境风声循环（受 `WindSpeed` / `WindTurbulence` RTPC 实时调制） |
| `SunLight` / `SkyLight` / `CampfireGlow` / `MainCamera` | 灯光与相机 | 日光、天光、营火暖光与主观察视角 |

## 3. Studio 交互与手工测试步骤

1. **全子系统统一受风验证**：
   - 点击顶栏 **Play**，观察树林、草丛、红蓝 MPM 战旗、飘雪、菱形飘叶以及空中青白色风丝轨迹均沿一致的主风向自然流动与摇摆；
   - 观察 `CampfireChemistryField` 营火火焰与火星向下风向扩散。
2. **风场预设与调试矢量场体验**：
   - 在左侧 Outliner 选中 `UnifiedWindField`，在右侧 Inspector 中依次点击 **Breeze / Gale / Vortex / Guiding** 快捷预设，观察植被倾角、战旗鼓风强度与风丝密度实时响应；
   - 勾选 **`Debug Vectors`**，在 Viewport 中查看 3D 速度着色风场箭头晶格与各 Wind Motor 作用范围线框；
   - 切换 `Solver` 为 `Analytical Fast` 对比轻量解析模式与 `Hybrid 3D Fluid (GoW)` 流体模式差异。
3. **动态交互与 Stop 回滚验证**：
   - 在 Play 模式下可通过 CLI 向场景实时注入局部风脉冲，观察附近树木与战旗受冲击后由弹簧阻尼平滑回弹；
   - 点击 **Stop**，验证所有植被 Splat、MPM 战旗/雪花、风丝与化学营火秒级干净复原至静止态。

## 4. 预期效果与关键验收指标

- 树木与草丛根部严密锚定在地面不漂移、弯曲过程长度保持不拉长穿地，停风后平滑回弹。
- MPM 战旗与雪花零 NaN、零飞爆，且与风丝、飘叶、火焰偏斜方向高度一致。
- 营火上方采样呈现明显正向热上升风速（`vy > 1.0`）。
- Stop 回滚后实体数量、静止 Splat 缓冲与初始画面完全一致。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/wind_field_lab.ron](res://scenes/wind_field_lab.ron)
- **CLI 离线检查与采样命令**：
  ```powershell
  cargo run -p splax -- --json --scene .\scenes\wind_field_lab.ron wind inspect
  cargo run -p splax -- --json --scene .\scenes\wind_field_lab.ron wind sample --pos -1.8,2.0,1.4
  ```
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-wind
  cargo test -p engine-gpu wind
  cargo test -p engine-runtime wind_field_scene_tests
  ```
