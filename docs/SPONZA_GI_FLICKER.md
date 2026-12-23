# Sponza 全局光照闪烁诊断报告

**结论**　Sponza 在 Play 模式下，烛光的连续微调会让 Surface Cache 和 World RC 的历史采样计数反复归零。探针和表面块再次追踪时，新一批射线的估计值直接覆盖上次结果，导致远离灯源的拱门、墙面和柱头也出现明暗跳动。

固定相机后，原场景最终画面中，平均 **8.90%** 的像素在相邻采样间亮度变化超过 4 级。仅停用场景控制脚本后，比例降至 **0.017%**。单灯实验进一步确认，强度只变动 ±0.0001 就能触发大范围闪烁。

**诊断状态**　已复现并定位动态灯光触发路径，尚未修改渲染器。相机移动时还有较弱的波动，成因尚未完全分离。

## 1. 实测证据

测试基于 Windows、Vulkan、NVIDIA GeForce RTX 4060 Laptop GPU，使用本地 Release 版 SplaX CLI、Studio 和 Player。代码位置以提交 `95ebe48` 加测试时的工作区改动为准。测试未比较历史版本，不能据此判定问题由哪次提交引入。

下文将 PNG 的 8 位 RGB 换算为亮度指标 `Y′ = 0.2126R + 0.7152G + 0.0722B`。对相邻两张图的同一像素取绝对差，再统计所有图对的平均差值及差值大于 4 的像素比例。4 级是本次比较采用的阈值。该指标描述输出画面的波动，不代表线性 HDR 光照能量。

### 1.1 原场景实时播放

在独立 Player 中打开 [Sponza 场景](../scenes/sponza_showcase.ron)，固定游戏主相机，分辨率为 1280 × 720。两次均确认 SPXG 流式加载完成、3,278,682 个 Splat 驻留后再录制。对照副本只将 `SponzaDirector` 的 `script.enabled` 改为 `false`。

| 通道 | 原场景中差值超过 4 的比例 | 停用脚本后 | 采样张数（原场景 / 对照） |
| --- | ---: | ---: | ---: |
| World RC（含 Surface Cache） | 27.12% | 0.00017% | 12 / 14 |
| 直接光 | 0.158% | 0.017% | 15 / 15 |
| 最终画面 | **8.90%** | **0.017%** | 16 / 13 |

各通道分开录制。CLI 请求 60 FPS，录制清单显示各组实际平均采样间隔为 192–256 ms。这些数据反映实时画面的变化范围，不能用于推算闪烁频率或连续渲染帧的差值。

### 1.2 单灯固定步长实验

为排除停用整段脚本带来的其他影响，在场景副本中只写入 `CandleLight_01` 的强度。实验组使用 `0.55 + 0.0001 × sin(7.2t)`，对照组每次写入 `0.55`。两组都调用相同的写灯接口。

使用 Studio 机位和渲染设置，Desktop High、手动曝光、升频关闭、两轮 À-Trous。固定相机，在 640 × 360 下预热 12 帧，按 60 Hz 固定步长录制 48 帧，共 47 对相邻帧。

| 条件 | 观测通道 | 平均绝对亮度差 | 差值超过 4 的比例 |
| --- | --- | ---: | ---: |
| 恒定写入 | World RC | 0 | 0% |
| 单灯微变 | World RC | 6.293 | **47.39%** |
| 单灯微变 | 间接漫反射 `indirect-gi` | 5.902 | 45.49% |
| 单灯微变 | 直接光 | 0.000055 | 0% |
| 单灯微变 | 最终画面 | 1.090 | **6.34%** |
| 单灯微变，关闭 World RC | 最终画面 | 0.000017 | **0%** |

下面两张图由 `splax render diff` 分别比较各组第 24 和第 25 帧生成。恒定组两帧完全一致，微变组在拱门上方、立柱和墙面出现成片差异。

| 恒定写入 | 单灯微变 |
| --- | --- |
| ![恒定写入的 World RC 差异图，未检测到变化像素](sponza-gi-flicker/diff-dyn-constant.png) | ![单灯微变的 World RC 差异图，拱门和墙面有大面积亮斑](sponza-gi-flicker/diff-dyn-tiny.png) |

关闭 World RC 会改变场景的平均亮度，这项对照仅用于定位波动来源。[World RC 调试视图](../crates/engine-render/shaders/gi_ssr_composite.wgsl#L549) 显示的是[优先采样近场 Surface Cache、缺失时回退到探针的重建结果](../crates/engine-render/shaders/wrc_reconstruct.wgsl#L492)。现有数据无法将两套缓存各自的贡献拆成百分比。

### 1.3 编辑器静止与微小转动

Studio 原视口为 1227 × 839。相机静止、资源驻留后，实时采集的 29 张 World RC 图像逐像素一致。此时最终画面仍有少量变化，差值超过 4 的比例为 0.0052%。

另一次录制使用 640 × 360，80 帧内设置总偏航量 0.004°。World RC 的平均绝对亮度差为 0.141，底色为 0.007，直接光为 0.034，近场 SSIL 为 0.0049。

[相机静止判定](../crates/engine-render/src/pipeline.rs#L7651) 要求当前与上一帧的无抖动视图投影矩阵完全相等。即使场景已连续稳定 8 帧，[相机发生变化也会恢复追踪](../crates/engine-render/src/pipeline.rs#L8341)。恢复追踪本身不会直接清零历史。微转实验没有做运动补偿，仍需分离采样变化、几何边缘和遮挡变化。

## 2. 动态灯光为什么会放大噪声

1. **场景每帧改变灯光。** [Sponza 控制脚本](../scripts/behaviors/sponza_showcase.luau#L74) 通过两组正弦波调整 12 盏烛光，日间基准强度为 0.55。
2. **局部变化影响全局判断。** [灯光签名](../crates/engine-render/src/lighting.rs#L1224) 包含 GPU 灯光结构体的原始字节。[渲染管线](../crates/engine-render/src/pipeline.rs#L8275) 将其计入全局 GI 签名，直接与上一帧比较。当前路径没有根据强度变化幅度或灯光影响范围区分处理。
3. **每次变化都重新触发集中更新。** [调度逻辑](../crates/engine-render/src/pipeline.rs#L8329) 将更新窗口设为至少两帧，并将变化标志分别传给 [World RC](../crates/engine-render/src/pipeline.rs#L8405) 和 [Surface Cache](../crates/engine-render/src/pipeline.rs#L8435)。连续变化让这一状态持续存在。
4. **两套缓存都丢失累积权重。** [World RC](../crates/engine-render/shaders/world_rc.wgsl#L436) 和 [Surface Cache](../crates/engine-render/shaders/surface_cache.wgsl#L477) 会清零有效条目的历史批次数和方差累积量，同时保留已有球谐光照值，直到条目再次被追踪。
5. **下一批射线直接覆盖旧结果。** [探针混合](../crates/engine-render/shaders/world_rc.wgsl#L1349) 和 [表面块混合](../crates/engine-render/shaders/surface_cache.wgsl#L1439) 默认令新样本权重 `alpha = 1`。灯光变化或历史批次数不足时，不会进入历史混合分支。[探针](../crates/engine-render/shaders/common/world_rc.wgsl#L126) 和 [表面块](../crates/engine-render/shaders/common/surface_cache.wgsl#L89) 的射线方向又会随批次改变，采样误差便直接进入画面。

这一过程解释了单灯实验中直接光几乎不变、间接光却大幅跳动的结果。由于每帧只更新部分条目，画面上会看到不同区域交替变亮或变暗。

## 3. 用引擎 CLI 复现

### 实时 Player

在仓库根目录使用 PowerShell 运行以下命令。先用原场景采集，再将场景复制到临时目录，仅停用副本中的 `SponzaDirector` 脚本。第二次改用副本路径和新的输出目录。

```powershell
$cli = '.\target\release\splax.exe'
$scene = 'scenes/sponza_showcase.ron'
$out = Join-Path $PWD 'target/gi-repro/original'
$player = Start-Process -FilePath '.\target\release\splax-player.exe' -PassThru -WindowStyle Hidden -ArgumentList @('--dev-ipc', '--project', '.', '--scene', $scene)
& $cli --attach $player.Id --json render stats
```

待 Player 的 IPC 服务就绪后重复查询 `render stats`，直到 `data.spxg_streaming.complete` 为 `true`。再等约 2 秒，依次采集三个通道。

```powershell
foreach ($pass in 'world-rc', 'final', 'direct-lighting') {
    & $cli --attach $player.Id render record start --pass $pass --fps 60 --max-frames 20 --max-duration 3 --format frames --out "$out/$pass"
    do {
        Start-Sleep -Milliseconds 350
        $status = & $cli --attach $player.Id --json render record status | ConvertFrom-Json
    } while ($status.data.active)
}
$null = $player.CloseMainWindow()
```

### 单灯实验

在测试项目的场景副本中将控制脚本替换为以下 Luau 模块。原场景通过实时 `on_frame` 调节烛光，离线 `record clip --play` 会执行[固定步长模拟](../crates/engine-runtime/src/recorder.rs#L458)，因此这里使用 `on_tick`，保证每个模拟步都执行写入。将振幅改为 0 可复现恒定组。

```luau
local M = {}
function M.on_tick(ctx, _self, _dt)
    local id = ctx.world.find_by_name("CandleLight_01")
    if id ~= nil then
        local intensity = 0.55 + 0.0001 * math.sin(7.2 * ctx.sim_time)
        ctx.world.set_light(id, intensity, nil, true)
    end
end
return M
```

离线录制会[采用主相机](../apps/cli/src/main.rs#L6320)。本次将主相机对齐到 Studio 视角，目标点为 `(1.11869, 5.45120, 1.55768)`，偏航和俯仰分别为 `-5.23710`、`-0.25750` 弧度，距离 0.5，垂直视场角 45°。为避免只录到粗粒度资源，测试副本额外添加了一个停用的 SDF 实体，使加载器走[同步装载路径](../crates/engine-runtime/src/host.rs#L1959)。

将下方 `$scene` 指向已配置好脚本的测试副本。每次更改脚本、通道或开关时使用独立目录。

```powershell
$cli = '.\target\release\splax.exe'
$scene = 'target/gi-repro/tiny.json'
$out = 'target/gi-repro/tiny-world-rc'
& $cli --scene $scene render record clip --play --width 640 --height 360 --scale 1 --warmup 12 --fps 60 --frames 48 --pass world-rc --format frames --out $out
& $cli --json render diff "$out/frame_000024.png" "$out/frame_000025.png" --out-diff "$out/diff.png"
```

`render diff` 的 `changed_pct` 统计任意通道发生变化的像素。表格使用亮度差大于 4 的比例，两者定义不同。[完整统计 CSV](sponza-gi-flicker/metrics.csv) 包含 21 组数据，依次用 `candle-/still-`、`dyn-`、`move-` 和 `real-` 标记实时 Player 对照、单灯实验、相机微转和 Studio 静止录制。

## 4. 修复建议与回归验证

| 优先级 | 建议改动 | 验证方式 |
| --- | --- | --- |
| P0 | 将连续光强变化与光源开关、突变分开处理。连续变化保留累积历史，按亮度变化幅度调整新样本权重。 | 重跑恒定组与单灯微变组，比较两套缓存的历史批次数和最终画面差值。再做开关灯测试，检查响应延迟和残影。 |
| P0 | 将局部灯光的失效范围限制在受影响的探针和表面块。灯光移动时覆盖新旧影响范围。 | 同时测灯旁和远端墙面。前者应能跟随光强变化，后者不应反复归零。 |
| P1 | 单独评估相机移动时的刷新策略。对已有覆盖区与新进入视野的区域分别统计。 | 固定灯光，重复微转和正常移动。用深度或运动矢量对齐同一表面，排除新显露像素后再比较。 |

建议首先验证历史权重的修复效果，再决定是否加大采样预算。回归时同时记录 GPU 追踪耗时，确保稳定性改善没有引入明显的帧成本或灯光响应滞后。
