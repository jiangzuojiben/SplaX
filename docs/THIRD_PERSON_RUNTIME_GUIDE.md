# SplaX `RunTime` 窗口、第三人称相机（*A Short Hike* / Cinemachine）与精细角色建模规范

> **定位**：面向后续开发团队与 Coding Agent 的权威架构留档，记录 Studio 独立 `RunTime` 游戏窗口、*A Short Hike* + Unity Cinemachine 风格第三人称相机模块与可视化调试系统、5 mm 精细 SDF/CSG 有机建模管线以及雪地精灵小白鼬双姿态示例（`snow_stoat_painter`）的设计契约、关键源码与回归门禁。

---

## 1. Studio 独立 `RunTime` 窗口架构（Unity Game 窗口模型）

### 1.1 视口职责解耦
- **`Scene` 窗口（`EditorTab::Viewport`）**：始终保持自由编辑视角（`OrbitCamera`）、Transform/Component 3D Gizmos、场景拾取与 Cinemachine 3D 轨迹笼可视化。
- **`RunTime` 窗口（`EditorTab::Runtime`）**：
  - **编辑态预览（Edit Preview）**：即使未点击运行，也通过活跃 `VirtualCameraComp` / `CameraBrain` 实时渲染当前游戏机位与 `UiCanvasComp` HUD，彻底杜绝静态黑屏。
  - **运行态操控（Play Mode）**：点击 `▶ 运行 (F5)` 后自动聚焦 `RunTime` 窗口，将 `WASD` / `Shift` / `Tab` / `Space` / 鼠标左右键 / 滚轮路由至玩法输入层，支持 `最大化运行`、多种宽高比预览（`自由比例` / `16:9` / `16:10` / `4:3` / `9:16`）、暂停/单步、静音与性能统计浮窗。

### 1.2 零黑屏双视口渲染顺序契约（严禁回退）
在 [`apps/studio/src/main.rs`](../apps/studio/src/main.rs) 的 `render_frame()` 中，必须严格保持以下帧内顺序：
1. **先执行 `egui_ctx.run(...)`**：确定**本帧** `Scene` 与 `RunTime` 的精确可见性及目标像素尺寸（`desired_viewport_size` / `desired_runtime_viewport_size`）。
2. **立即重建/校准离屏纹理**：调用 `scene_viewport.ensure_size(...)` 与 `runtime_viewport.ensure_size(...)`（保留同一 `egui::TextureId`）。
3. **本帧立即执行 3D 渲染**：
   - 仅单一视口可见时走主通道 `encode_render_to_view_with_camera(...)`；
   - `Scene` 与 `RunTime` 并排分屏同时可见时，主视口走主通道，次视口走独立命令编码器 `encode_secondary_render_to_view(...)`。
4. **合成 `egui` 到交换链**：确保切换标签、分屏、拉伸窗口或 `Play ↔ Stop` 瞬间首帧即出完整画面。

> [!IMPORTANT]
> [`crates/engine-render/src/pipeline.rs`](../crates/engine-render/src/pipeline.rs) 中的 `encode_secondary_frame_to_view` 必须在渲染次视口前调用 `self.ensure_virtual_size(device, out_w, out_h, scale)`（并在结束后恢复 `saved_vw/saved_vh`），且几何/光照 Pass 必须传入 `prep.render_w, prep.render_h`（而非硬编码旧 `vw/vh`），否则在 `StylizationPipelineMode::None`（PBR 直通）下会出现尺寸错配黑屏。

---

## 2. *A Short Hike* + Unity Cinemachine 第三人称相机与调试系统

### 2.1 数据模型与运镜逻辑（L1 纯 CPU，[`camera_rig.rs`](../crates/engine-cinematics/src/camera_rig.rs)）
`CameraBodyMode::ThirdPersonOrbit` 扩展了以下全向后兼容字段（全部带 `#[serde(default)]`）：

| 字段 | 默认值（*A Short Hike* 预设） | 说明 |
| :--- | :--- | :--- |
| `distance` / `min_distance` / `max_distance` | `8.5` / `3.4` / `22.0` | 舒展的旷野俯瞰景深与滚轮缩放区间 |
| `pitch_deg` / `min_pitch_deg` / `max_pitch_deg` | `26.0°` / `-8.0°` / `68.0°` | 柔和俯视角，可抬头看天或高空俯瞰 |
| `damping_xyz` | `[4.5, 2.6, 4.5]` | X/Y/Z 三轴独立阻尼（较低 Y 阻尼避免跳跃镜头抖动） |
| `dead_zone_size` | `[0.35, 0.25, 0.35]` | Unity Cinemachine Framing Transposer 中心死区（米） |
| `soft_zone_size` | `[1.60, 1.05, 1.60]` | 软区硬边界限位，防止角色跑出舒适视域 |
| `lookahead_time` / `lookahead_smoothing` / `lookahead_ignore_y` | `0.28s` / `5.0` / `true` | 水平速度前瞻偏移，默认忽略垂直跳跃速度 |
| `rig_bottom_scale` / `rig_top_scale` | `0.78` / `1.28` | 三环 FreeLook 俯仰→距离二次贝塞尔轨迹曲线（低仰角拉近、高俯角拉远） |
| `speed_zoom_out` / `speed_fov_boost` | `0.18` / `0.45` | 疾跑动态拉远与 FOV 呼吸感增益（如 `8.32m/43° → 9.00m/46°`） |
| `elevation_pull_back` | `0.35` | *A Short Hike* 登高拉远视野倍率 |
| `auto_align_strength` | `0.0`（可选调大） | 非右键拖拽时随角色移动方向柔和回正偏航 |

- 快捷构造器：`CameraBodyMode::third_person_short_hike(target_entity)`（`ActorCatalog` 中的 `third_person_camera` 模板与 `VirtualCameraInspector` 一键按钮均调用该构造器）。

### 2.2 防穿墙弹簧臂子树忽略（[`spatial.rs`](../crates/engine-scene/src/spatial.rs)、[`cinematics_bridge.rs`](../crates/engine-runtime/src/cinematics_bridge.rs)）
- 角色模型往往由根节点（挂 `CharacterControllerComp`）+ 数十个子 SDF / `CsgGroupComp` 肢体组成。
- `cinematics_bridge.rs` 通过 `collect_entity_subtree(world, target_entity)` 收集整棵角色后代集合并传入 `WorldSpatialCache::raycast_solids_with_radius_ignoring`，确保 `SpringArm` 永远不会命中角色自身头部或肢体而误拉近。

### 2.3 实时可视化调试体系
- **`RunTime` 画面引导框（`相机调试` 按钮）**：由 [`GizmoSystem::draw_cinemachine_runtime_guides`](../crates/engine-editor/src/gizmos.rs) 绘制死区（青绿）、软区（淡蓝/越界橙红）、目标十字准星、前瞻点与右下角实时遥测卡（距离拆解、偏航/俯仰/FOV、速度/前瞻/区域状态、弹簧臂裁剪状态）。
- **`Scene` 3D 轨迹笼**：开启 `相机调试` 或选中任意 `VirtualCameraComp` 时，由 [`GizmoSystem::draw_cinemachine_scene_trajectory`](../crates/engine-editor/src/gizmos.rs) 绘制 3 环 FreeLook 轨道笼、垂直俯仰-距离子午线、3D 死区/软区框、前瞻矢量、弹簧臂射线与历史运动轨迹尾迹（96 点环形缓存）。
- **实时调参抽屉（`相机调参` 按钮）**：通过 [`EngineHost::patch_live_virtual_camera`](../crates/engine-runtime/src/host.rs) 同时热更新 `play_world` 与（可选）`state.world`，编辑态与运行态均可所见即所得实时调参；`Details` 面板中的 `VirtualCameraInspector` 完整暴露全部字段。

---

## 3. 5 mm 精细有机 SDF/CSG 建模与双姿态角色开发规范

### 3.1 自适应高精 SDF 烘焙（[`baker.rs`](../crates/engine-splat/src/baker.rs)、[`scene_doc.rs`](../crates/engine-scene/src/scene_doc.rs)）
- 单实体 `ProceduralSdfComp.res_override` 与 `CsgGroupComp.resolution` 允许细化至 **`0.005 m`（5 mm）**，同时保持场景全局 `default_res` 下限为 `0.035 m`。
- `bake_scene_script_with_stats` 自动根据包围盒最大边长计算安全下限 `min_safe_res = (max_extent / 180.0).max(0.005)`，既可精细雕刻眼睛、鼻尖、耳廓、爪尖等毫米级细节，又绝对避免大型地形或建筑超出 `220³` 砖块网格导致截断或 OOM。
- **最佳实践**：
  1. 同一柔滑毛皮/有机体块（如头骨+颊毛+楔形鼻梁+挖空耳廓）放入同一 `CsgGroupComp`，用 `CsgOp::SmoothUnion` / `SmoothSubtract` 融合成无接缝有机曲面；父 Pivot 旋转时整组命中 `AssetServer` 缓存，零 CPU 重烘焙。
  2. 高对比度小特征（亮黑豆眼、极细高光点、深莓鼻头、柔粉内耳、暗色爪尖）作为独立子实体挂在骨骼 Pivot 下，使用 `res = 0.005–0.007` 与较小 `splat_scale`（高光点 `0.56`、爪尖 `0.85`）单独烘焙，避免被 CSG 柔化或过大高斯半径吞没。

### 3.2 雪地精灵小白鼬双姿态骨骼与绘画控制（[`snow_stoat_preset.rs`](../crates/engine-samples/src/snow_stoat_preset.rs)、[`snow_stoat_painter.luau`](../scripts/behaviors/snow_stoat_painter.luau)）
- **多段关节链**：`SnowStoatHero (KCC)` → `StoatVisualRoot` → `StoatHipPivot`（挂 `StoatLegL/R`、`StoatTailBasePivot -> StoatTailTipPivot`）→ `StoatWaistPivot` → `StoatChestPivot`（挂 `StoatShoulderL/R` + `PaintbrushGripPivot`）→ `StoatNeckPivot` → `StoatHeadPivot`。
- **双姿态切换契约**（`Transform::to_mat4` 采用 `EulerRot::YXZ`，正 X 旋转使 `+Y` 脊柱朝 `+Z` 前倾）：
  - **直立行走（`run_blend → 0`）**：`WASD` 常速移动（`3.2 m/s`）或静止待机，躯干近垂直（`Hip ≈ 3°`），双前爪收于胸前，右爪向外侧斜举胡桃木画笔，后腿轻快交替碎步；
  - **四肢奔跑（`run_blend → 1`）**：按住 `Shift + WASD`（`7.2 m/s`）或按 `Tab` 切换四肢跑锁定，躯干平滑伏低（`Hip ≈ 76°`）叠加波浪弓背（`Waist/Chest` 相位摆动），`Neck` / `Head` 自动反向抬头平视前方，四肢反向补偿落地蹬雪并触发雪花粒子，黑尖白尾高翘摆动，画笔自动向侧后上方收拢（`grip_p = -68°`）避免触雪。
- **Luau API 注意事项**：
  - KCC 物理状态查询使用 `ctx.char.state(ctx.owner)`（返回 `{ grounded, vx, vy, vz, speed, ... }`）；
  - 粒子爆发完整 6 参签名为 `ctx.world.spawn_particle_burst(name, pos, rgb, count, radius, ttl)`；
  - 全部新增 Studio / Inspector UI 文案必须严格遵守 [`docs/I18N_GUIDE.md`](./I18N_GUIDE.md) 规范并同步写入 `assets/i18n/{zh_cn,en_us}/{studio,inspector}.json`。

---

## 4. 自动化回归门禁

```powershell
# 1. Cinemachine 死区/软区/前瞻/FreeLook 曲线、预设往返与 i18n 完整性门禁
cargo test -p engine-cinematics -p engine-samples -p engine-editor --lib -- --test-threads=1

# 2. 真 GPU 校验：编辑态双视口 RunTime 非黑屏 + 8.32m 相机防自碰撞 + 直立走/四肢跑双姿态切换
cargo test -p engine-editor --test runtime_stoat_gpu_verify -- --nocapture

# 3. Luau 语法检查与 120 帧无头运行测试
.\target\release\splax.exe script check scripts/behaviors/snow_stoat_painter.luau
.\target\release\splax.exe --scene scenes/snow_stoat_painter.ron script test --frames 120

# 4. 跨平台与零脚本边界检查
cargo check -p engine-runtime --no-default-features
cargo check -p splax-player-web --target wasm32-unknown-unknown
```
