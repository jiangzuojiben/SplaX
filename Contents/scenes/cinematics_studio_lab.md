# Cinematics Studio Lab（过场导演、虚拟相机与多轨 Sequencer 实验室）

[加载测试场景](res://scenes/cinematics_studio_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/cinematics_studio_lab.ron`
- **所属分类**：Motion, VFX & Cinematics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 全面验证 `engine-cinematics` 电影过场与相机导演管线：
    - **`CameraBrain` 多虚拟相机平滑混合**：全景定场机位（`VCam_WideEstablishing`）、样条轨道推车机位（`VCam_DollyTrack`）、带防穿墙弹簧臂的越肩机位（`VCam_OverShoulder`）；
    - **遮挡墙弹簧臂回缩**：验证 `OccluderWall` 挡住越肩机位视线时，弹簧臂自动缩进避免穿墙；
    - **多轨 `Sequencer` 时间轴导演**：同时编排相机切镜（CameraCut）、变换关键帧、骨骼动画、光照风格、相机震动（Trauma）与事件标记。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `StudioStageFloor` | `sdf`, `material` | 摄影棚舞台地面 |
| `OccluderWall` | `sdf`, `material` | 弹簧臂碰撞遮挡测试墙体 |
| `StudioHero`（含 `StudioHeroCrown`） | `sdf`, `material`, `skeleton`, `anim_player` | 过场主演角色与王冠道具 |
| `CameraDollyRail` | `spline` | 供 `VCam_DollyTrack` 沿轨滑动的摄影推车轨道 |
| `VCam_WideEstablishing` | `virtual_camera` | 广角定场虚拟相机 |
| `VCam_DollyTrack` | `virtual_camera` | 绑定 `CameraDollyRail` 的推拉轨道虚拟相机 |
| `VCam_OverShoulder` | `virtual_camera` | 带弹簧臂防遮挡的越肩追踪虚拟相机 |
| `CinematicsDirector` | `camera_brain`, `sequencer` | 过场导演中枢（混合虚拟相机并驱动多轨 Sequence） |
| `StudioSun` / `StudioSkyLight` / `StageKeyLight` / `MainCamera` | 灯光与相机 | 舞台布光与默认渲染相机 |

## 3. Studio 交互与手工测试步骤

1. **打开 Sequencer 面板（推荐切换至 `Cinematics & VFX` 预设）**：
   - 通过 `Window -> Workspace Presets -> Cinematics & VFX`（或 `Window -> Sequencer`）打开底部 `Sequencer` 时间轴面板。
   - 在 `Outliner` 选中 `CinematicsDirector`，观察 `Sequencer` 中展示的相机切镜、变换、动画与事件轨道关键帧。
2. **Play 导演播放与虚拟相机预览**：
   - 点击 **Play**（或勾选 Viewport 的 Game Camera 预览并播放 Sequencer），观察镜头在 `VCam_WideEstablishing`、`VCam_DollyTrack`（沿 `CameraDollyRail` 移动）与 `VCam_OverShoulder` 之间平滑过渡切换。
   - 在 `Sequencer` 中拖动播放头（Scrub）定位到不同切镜点，检查 `StudioHero` 的动作、光照风格与机位同步更新。
   - 选中 `VCam_OverShoulder`，在 `Details -> Virtual Camera` 查看弹簧臂参数与优先级，尝试微调后观察越过 `OccluderWall` 时的自动避障表现。
   - 点击 **Stop**，验证时间轴、相机混合状态与角色姿态完整回滚。

## 4. 预期效果与关键验收指标

- 三个虚拟相机按 `Sequencer` 切镜轨平滑缓动混合，无瞬间画面撕裂或视角跳变。
- `VCam_DollyTrack` 严格沿 `CameraDollyRail` 平稳运镜，`VCam_OverShoulder` 遇到 `OccluderWall` 自动拉近不穿墙。
- Stop 回滚后 `Sequencer` 归零，编辑器自由视角相机恢复可控。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/cinematics_studio_lab.ron](res://scenes/cinematics_studio_lab.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime cinematics_studio_lab_scene_vcam_blend_trauma_sequencer_and_rollback
  cargo test -p engine-runtime cinematics_e2e_vcam_blend_spring_arm_nested_sequencer_and_offline_trailer_sheet
  ```
