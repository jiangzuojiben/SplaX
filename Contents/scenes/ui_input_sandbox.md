# UI & Enhanced Input Sandbox（多层 UI 画布与增强输入沙盒）

[加载测试场景](res://scenes/ui_input_sandbox.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/ui_input_sandbox.ron`
- **所属分类**：Gameplay, UI, Input & Audio
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 综合测试 `engine-ui` 游戏内 UI 覆盖层与 `engine-input` 增强输入系统：
    - **双层 `ui_canvas` 渲染与焦点阻断**：基础 HUD 画布（`BaseHudCanvas`，含世界锚点 `WorldAnchor`、进度条、按钮）与模态弹窗层（`ModalOverlayCanvas`，打开时拦截下层点击与游戏输入）；
    - **本地双人 `player_input` 分流**：`PlayerHeroP1`（挂载 `behaviors/ui_sandbox_hud` 实时刷新 HUD 状态）与 `PlayerHeroP2` 独立输入映射上下文（IMC 栈优先级、蓄力/连击触发器、手柄与移动端虚拟触摸输入）；
    - **Enhanced Input 调试与在线改键**。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `SandboxArenaFloor` | `sdf`, `material` | 沙盒测试场地地面 |
| `WestEmeraldPillar` / `EastAmberObelisk` / `NorthCobaltArch` / `SouthCoralMarker` | `sdf`, `material` | 四方位彩色地标（便于确认角色朝向与世界锚点投影位置） |
| `FloatingBeacon` | `sdf`, `material`, `anim` | 空中悬浮信标（测试 `WorldAnchor` UI 跟随 3D 物体屏幕投影） |
| `PlayerHeroP1`（含 Body/Head） | `character_controller`, `player_input`, `script` (`behaviors/ui_sandbox_hud`) | 1P 主角（响应键盘/主输入方案，并驱动 HUD 数据更新） |
| `PlayerHeroP2`（含 Body/Head） | `character_controller`, `player_input` | 2P 测试角色（检验多玩家输入槽位隔离） |
| `BaseHudCanvas` | `ui_canvas` | 底层游戏 HUD（血条/按钮/状态文本/3D 世界锚点标签） |
| `ModalOverlayCanvas` | `ui_canvas` | 顶层模态浮窗画布（验证 Z-Order 覆盖与鼠标/键盘焦点拦截） |
| `SandboxSun` / `BeaconGoldLight` / `SandboxSkyLight` / `MainCamera` | 灯光与相机 | 沙盒灯光与主相机 |

## 3. Studio 交互与手工测试步骤

1. **打开 Enhanced Input 调试面板**：
   - 点击 `Window -> Enhanced Input`（或切换工作区预设 `Scripting & Debug`），查看当前激活的 Input Mapping Context（IMC）栈、Action 值与实时状态。
2. **Play 模式 UI 交互与输入测试**：
   - 点击 **Play**，在视口内观察 `BaseHudCanvas` 的 HUD 控件与跟随 `FloatingBeacon` 移动的 3D 世界锚点标签。
   - 用键盘控制 `PlayerHeroP1` 移动并点击 HUD 按钮，观察 `ui_sandbox_hud` 脚本同步更新界面文本/进度条，且 `Enhanced Input` 面板实时跳动输入轴数值。
   - 打开 `ModalOverlayCanvas`（点击对应切换按钮或在 `Outliner` 激活它），测试模态窗口阻断底层 HUD 点击与角色移动输入。
   - 在 `Enhanced Input` 面板中尝试点击某个 Action 的 **Rebind（在线改键）**，按下新按键后验证新键位立即生效。
   - 点击 **Stop**，确认 HUD 状态、弹窗显示与角色位置回滚。

## 4. 预期效果与关键验收指标

- 中英文 UI 字体（`Smiley Sans`）清晰无乱码，`WorldAnchor` 随镜头旋转和 `FloatingBeacon` 运动平滑跟随不抖动。
- `ModalOverlayCanvas` 激活时精准阻断下层事件穿透；关闭后底层交互立刻恢复。
- `PlayerHeroP1` 与 `PlayerHeroP2` 输入互不串扰，触摸/虚拟摇杆事件可正确映射至逻辑 Action。

## 5. 关联脚本与自动化回归测试

- **内置示例脚本**：`behaviors/ui_sandbox_hud`（由 `crates/engine-samples/src/ui_input_preset.rs` 定义）
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime ui_input_sandbox_scene_multicanvas_world_anchor_focus_block_and_touch
  cargo test -p engine-runtime enhanced_input_e2e_charge_gas_gamepad_imc_stack_and_replay
  ```
