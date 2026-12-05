# Audio & Wwise Spatial Acoustic Showcase（空间音频、混响房间与声学门户展示）

[加载测试场景](res://scenes/audio_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/audio_showcase.ron`（24 个实体）
- **所属分类**：Gameplay, UI, Input & Audio
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 全面测试 `engine-audio` 原生空间音频后端与 Wwise 兼容总线/事件管线：
    - **3 处 3D 空间声源**：庭院篝火（`CourtyardCampfire`）、圣泉（`SacredFountain`）与大教堂钟声（`CathedralBell`，带定向声锥）；
    - **声学房间混响（`CathedralAudioRoom`）**：听者进出教堂室内/室外时平滑切换混响干湿比；
    - **物理几何声学遮挡与动态开孔**：石墙与 `CrystalGate` 对教堂内部声源产生低通滤波与衰减；踩上 `GateSensorPad` 打开 `CrystalGate` 声学门户，或炸毁 `BrickSoundWall` 体素砖墙，声学遮挡系数实时下降、声音瞬间透亮。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 声学与场景角色 |
|---|---|---|
| `CourtyardFloor` / `CathedralFloor` | `sdf`, `material` | 室外庭院与室内大教堂地面 |
| `CathedralWallNorth` / `East` / `MidSouth` / `ArchNorth` / `ArchSouth` | `sdf`, `material` | 静态声学遮挡墙体（`acoustic_occluder`） |
| `CrystalGate` | `sdf`, `material` | 声学门户水晶门（`acoustic_portal_door`，关闭时阻声，开启时导通声音） |
| `BrickSoundWall` | `destructible_voxel`, `material` | 可爆破隔音砖墙（炸出缺口后直接降低声学遮挡） |
| `CathedralAudioRoom` | `audio_room` | 大教堂混响房间体积（配置混响衰减与室内湿声） |
| `SacredFountain` / `CathedralBell` / `CourtyardCampfire` | `audio_source`, `sdf`, `material` | 3 个空间 3D 声源（距离衰减、立体声声像与方向声锥） |
| `GateSensorTrigger` / `GateSensorPad` | `trigger_volume`, `script` (`behaviors/gate_sensor`) | 踩踏自动开启 `CrystalGate` 的压力感应器 |
| `ListenerHero`（含 Body/Head） | `audio_listener`, `character_controller`, `skeleton`, `anim_player` | 玩家听者角色（WASD 行走实时改变相对声像与室内外混响） |
| `SceneAudioBank` | `audio_bank` | 场景音频事件与 RTPC 银行配置 |
| `StudioSun` / `FountainCyanLight` / `CampfireWarmLight` / `AudioSkyLight` / `MainCamera` | 灯光与相机 | 教堂与庭院氛围光及主镜头 |

## 3. Studio 交互与手工测试步骤

1. **打开 Audio Mixer 工作区**：
   - 点击 `Window -> Workspace Presets -> Audio & Mixing`（或 `Window -> Audio Mixer`），查看总线音量、混响通道、活跃发声 Voice 与 RTPC 参数。
2. **Play 模式空间听感与遮挡测试**：
   - 点击 **Play**（请确认系统音量适中），使用 **W / A / S / D** 控制 `ListenerHero` 在庭院与大教堂之间移动：
     - 靠近 `CourtyardCampfire` / `SacredFountain` 感受左右声道定位与距离衰减；
     - 站在封闭的 `CrystalGate` 外聆听 `CathedralBell` 经过墙体低通衰减后的闷响；
     - 走上 `GateSensorPad` 打开 `CrystalGate`，感受教堂钟声与混响立即变得通透；
     - 进入 `CathedralAudioRoom` 室内区域，观察 `Audio Mixer` 中混响发送量提升；
     - 使用 Play 工具栏的 **`Blast`** 炸开 `BrickSoundWall`，在 `Audio Mixer` 中确认遮挡值实时下降。
   - 点击 **Stop**，验证所有循环音源停止释放且砖墙/水晶门状态复原。

## 4. 预期效果与关键验收指标

- 3 个空间声源稳定发声，无爆音（clipping）或静音故障。
- 开门（`CrystalGate`）与炸墙（`BrickSoundWall`）均实时改变声学射线遮挡因子（Occlusion / Obstruction）与低通截止频率。
- Stop 回滚后零残留播放 Voice，且可重复进入 Play 正常发声。

## 5. 关联脚本与自动化回归测试

- **内置示例脚本**：`behaviors/gate_sensor`（由 `crates/engine-samples/src/demo_scripts.rs` 注册）
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime audio_showcase_3source_occlusion_portal_opening_voxel_blast_and_stop_rollback
  cargo test -p engine-runtime audio_showcase_scene_ron_cones_rtpc_and_render
  ```
