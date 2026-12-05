# Core Infra & Debug Lab（核心基础架构与调试可观测性实验室）

[加载测试场景](res://scenes/infra_debug_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/infra_debug_lab.ron`（13 个实体）
- **所属分类**：Infra & Debug
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 专项验证引擎底层基础设施（ECS、VFS/Prefab、调试可观测性与工具链）：
    - **父子变换层级与级联激活传播**：三层链式父子结构（`HierarchyRoot` → `HierarchyMid` → `HierarchyLeaf`）与未激活子树（`InactiveBranchRoot` → `InactiveBranchChild`，验证父节点禁用时子节点同步隐藏且不参与物理/渲染）；
    - **碰撞层掩码（`collider_layer`）**：区分实心阻挡柱（`SolidPillar`）与非实心幽灵感应信标（`GhostSensorBeacon`）；
    - **开放式元数据与 Prefab 引用**：`prefab_ref` 与 `custom_data` 键值对的序列化/编辑往返；
    - **调试探针（`InfraDebugProbe`）**：通过脚本 `behaviors/infra_debug_probe` 联调结构化日志（`LogHub`）、实时 CVar 控制台变量、Debug Draw 线框与 `Profiler` 采样。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `LabFloor` | `sdf`, `material`, `collider_layer` | 带标准实心碰撞层的实验地面 |
| `HierarchyRoot` → `HierarchyMid` → `HierarchyLeaf` | `sdf`, `material`, `collider_layer` | 三级父子嵌套实体（验证全局变换传递与局部坐标编辑） |
| `InactiveBranchRoot` → `InactiveBranchChild` | `sdf`, `material` | 禁用态父子分支（验证 `is_effective_active` 级联生效） |
| `SolidPillar` | `sdf`, `material`, `collider_layer`, `prefab_ref` | 实心碰撞层且携带 Prefab 来源引用的石柱 |
| `GhostSensorBeacon` | `sdf`, `material`, `collider_layer`, `custom_data` | 非实心传感器层信标，携带结构化自定义属性字典 |
| `InfraDebugProbe` | `sdf`, `material`, `custom_data`, `script` (`behaviors/infra_debug_probe`) | 调试探针实体（Play 期间向 `LogHub` / DebugDraw / CVar 写入诊断数据） |
| `SunLight` / `LabSkyLight` / `AccentPointLight` / `MainCamera` | 灯光与相机 | 实验室标准照明与主视角 |

## 3. Studio 交互与手工测试步骤

1. **层级传播与激活态验证（Edit 模式）**：
   - 在 `Outliner` 展开 `HierarchyRoot`，拖动旋转或平移 `HierarchyRoot`，确认 `HierarchyMid` 与 `HierarchyLeaf` 刚性跟随；按 `Ctrl+Z` 验证撤销。
   - 检查 `InactiveBranchRoot` 处于关闭状态（灰显），`InactiveBranchChild` 同步不渲染；尝试勾选激活 `InactiveBranchRoot`，确认整条子树立即出现。
   - 选中 `GhostSensorBeacon` 与 `SolidPillar`，在 `Details` 检查 `Collider Layer`、`Custom Data` 与 `Prefab Ref` 字段。
2. **日志、CVar 与 Profiler 验证（推荐切换至 `Scripting & Debug` 预设）**：
   - 打开 `Output Log` 与 `Profiler` 面板，点击 **Play**。
   - 观察 `Output Log` 中 `InfraDebugProbe` 持续上报的结构化日志（支持按级别、分类与关键字筛选），并在视口查看脚本绘制的 Debug Draw 辅助线。
   - 在 `Output Log` 命令输入栏测试读取/修改 CVar（如 `time.scale 0.5`）及创建/回滚命名 Checkpoint。
   - 点击 **Stop**，确认场景与探针状态完整回滚。

## 4. 预期效果与关键验收指标

- 父子局部/全局矩阵计算准确，禁用分支完全剔除于渲染与碰撞之外。
- `Output Log` 正确展示来自 `behaviors/infra_debug_probe` 的结构化日志与源码定位，`Profiler` 正常显示各阶段毫秒耗时。
- 命名 Checkpoint 创建与回滚精准恢复实体树状态；`.splaxpak` 打包与 `user://` 存档往返校验通过。

## 5. 关联脚本与自动化回归测试

- **内置示例脚本**：`behaviors/infra_debug_probe`（由 `crates/engine-samples/src/infra_debug_preset.rs` 定义）
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime infra_debug_lab_scene_hierarchy_debug_draw_cvar_and_rollback
  cargo test -p engine-runtime infra_splaxpak_cooked_bundle_and_user_save_roundtrip
  cargo test -p engine-runtime agent_native_log_hub_luau_sdk_openrpc_and_offline_jsonl_parity
  ```
