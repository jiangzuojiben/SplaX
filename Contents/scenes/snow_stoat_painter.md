# Snow-Spirit White Stoat Painter（雪地精灵小白鼬画师 · 第三人称与 RunTime 综合展示）

[加载测试场景](res://scenes/snow_stoat_painter.ron) · [查看控制脚本](res://scripts/behaviors/snow_stoat_painter.luau) · [架构规范文档](res://docs/THIRD_PERSON_RUNTIME_GUIDE.md) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/snow_stoat_painter.ron`（123 个实体）
- **所属分类**：Gameplay, UI, Input & Audio
- **渲染配置**：`StylizationPipelineMode::None`（PBR 直通 + AgX 色调映射 + 柔和泛光），晴朗冬日晨光雪原
- **测试目标**：
  - **Studio 独立 `RunTime` 窗口**：验证编辑态实时预览绝不黑屏、并排分屏同步渲染与 `F5` 一键进入/退出运行；
  - ***A Short Hike* + Unity Cinemachine 第三人称相机**：验证 `8.5m` 舒展景深、子树忽略 `SpringArm` 防穿墙、Dead/Soft Zone 死区/软区、速度前瞻、FreeLook 三环俯仰-距离曲线、疾跑动态拉远/FOV 增益，以及 `RunTime` 引导框 + `Scene` 3D 轨迹笼 + 实时调参抽屉；
  - **精细有机角色与双姿态运动**：基于 5 mm 局部 SDF 烘焙与 `CsgGroupComp`（`SmoothUnion`/`SmoothSubtract`）构建写实可爱冬毛白鼬，验证 **待机/`WASD` 直立行走** ↔ **`Shift+WASD`/`Tab` 四肢雪地跃进奔跑** 的平滑脊柱/四肢逆向补偿切换；
  - **实时 GPU 3D 挥笔画画**：通过 6,000 槽 `DynamicSplatComp` 与发光 `RibbonTrailComp` 在雪面、画架、雪人或 3D 空中实时挥动画笔作画。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 玩法角色 |
|---|---|---|
| `SnowStoatHero` | `character_controller`, `player_input`, `script` (`behaviors/snow_stoat_painter`) | 角色根节点（常速直立走 `3.2 m/s`、`Shift` 四肢跑 `7.2 m/s`、跳跃 `8.6 m/s`） |
| `StoatVisualRoot` → `StoatHipPivot` → `StoatWaistPivot` → `StoatChestPivot` → `StoatNeckPivot` → `StoatHeadPivot` | `csg_group` (`SmoothUnion`/`SmoothSubtract`), `sdf`, `material` | 精细多段脊柱、楔形白鼬头、黑豆眼、深莓鼻、粉耳窝、黑爪尖与黑尾尖白尾 |
| `StoatShoulderRPivot` → `PaintbrushGripPivot` → `PaintbrushTip` / `PaintbrushTrail` | `sdf`, `material`, `ribbon_trail` | 胡桃木+黄铜箍迷你画笔与实时调色发光笔尖及挥笔光带 |
| `MainCameraBrain` / `ThirdPersonCamera` | `camera_brain`, `virtual_camera` (`third_person_short_hike` + `spring_arm`) | *A Short Hike* + Cinemachine 第三人称相机系统 |
| `SnowPaintCanvas` | `dynamic_splat` (`capacity: 6000`), `material` | 零拷贝 GPU 实时涂鸦画布 |
| `SnowfieldGround` / `SnowStepPad1..3` / `SnowVistaRidge` | `sdf`, `material` | 48m × 48m 开阔雪原与东侧可攀爬跳跃观景雪阶（测试登高视野拉远） |
| `SnowCanvasEasel` / `CompanionSnowman` / `WinterPine_1..6` / `SnowLantern_1..2` | `sdf`, `vegetation`, `geo_form`, `point_light` | 可直接作画的木质画架、雪人、霜松与暖色雪地灯笼 |
| `StoatPainterHud` | `ui_canvas` | 仅在 `RunTime` 窗口显示的实时姿态、色板、笔刷模式与操作提示 HUD |

## 3. Studio 交互与手工测试步骤

1. **编辑态 `RunTime` 预览与分屏校验**：
   - 加载 `scenes/snow_stoat_painter.ron`，切换至 `RunTime` 窗口或将 `RunTime` 与 `Scene` 左右分屏，确认未运行时即清晰显示雪原与直立小白鼬（非黑屏）。
   - 点击 `RunTime` 顶栏 **`相机调试`** 与 **`相机调参`**，观察屏幕死区/软区引导框与 `Scene` 中的 3D FreeLook 轨迹笼，拖动参数即时生效。
2. **双姿态操作与挥笔画画（Play 模式）**：
   - 点击 **`▶ 运行 (F5)`**，点击 `RunTime` 画面聚焦输入：
     - `WASD`：观察小白鼬保持**直立双足姿态**轻快行走；
     - 按住 `Shift + WASD`（或按 `Tab` 锁定）：观察其流畅伏低转为**四肢跃进奔跑**、后爪踢起雪花粒子、相机自然拉远并提升 FOV；
     - `Space`：跳跃攀爬东侧 `SnowStepPad1..3` → `SnowVistaRidge`，感受登高拉远视野；
     - 按住 `左键` / `J` / `F` 挥笔画画，`1–6`/`C` 切换 6 种冬日颜料，`Q`/`E` 调笔刷大小，`V` 切换雪面/3D 空中绘画，`R` 清空画布；
     - 按住 `右键` 拖动环绕视角、`滚轮` 缩放距离。
   - 点击 **停止 (F5)**，确认场景与画布无损回滚。

## 4. 关联脚本与自动化回归测试

- **脚本路径**：`scripts/behaviors/snow_stoat_painter.luau`（同步内嵌于 `crates/engine-samples/src/snow_stoat_preset.rs` 并注册于 `demo_scripts.rs`）
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-samples snow_stoat_preset_compiles_and_roundtrips
  cargo test -p engine-editor --test runtime_stoat_gpu_verify -- --nocapture
  .\target\release\splax.exe script check scripts/behaviors/snow_stoat_painter.luau
  .\target\release\splax.exe --scene scenes/snow_stoat_painter.ron script test --frames 120
  ```
