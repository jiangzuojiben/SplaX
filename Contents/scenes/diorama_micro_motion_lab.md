# Diorama Micro-Motion & Niagara Dust Lab（纯 Splat 微场景语义微动与 Niagara 浮点实验室）

[加载测试场景](res://scenes/diorama_micro_motion_lab.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/diorama_micro_motion_lab.ron`
- **所属分类**：Motion, VFX & Cinematics
- **默认参数**：调色板 `Endesga-32`
- **测试目标**：
  - 全面验证 SplaX `v0.6.2` **纯 3DGS 微场景语义微动（`SemanticMotionComp`）** 与 **Niagara 风格模块化双轨 VFX（`VfxSystemAsset` + `GpuVfxSim`）** 的协同表现：
    - **5 种 GPU 语义微动原语实时 Edit 预览（`preview_in_edit: true`）**：`CurlCanopy`（卷曲风场树冠）、`RadialBreath`（花冠呼吸膨胀）、`Pendulum`（带协方差旋转的悬挂灯笼摆动）、`ClothFlutter`（旗帜迎风抖动）与 `HoverBob`（水晶悬浮微动），并精确写入每 Splat 世界空间帧位移至 `motion_delta_buf` / `gbuf_velocity`；
    - **双轨 3D 漂浮光尘对比**：CPU 轨迹通道（`floating_dust_motes` + 3D `ParticleTrailRenderer` 金色拖尾弧） vs 零拷贝 GPU Compute 通道（`floating_dust_motes_gpu` + `SimTarget::GpuCompute` 直接写入 `live_splats_buf`）；
    - **统一 3D 风场耦合（`WindFieldComp`）**：将全局微风与阵风同时驱动树冠语义微动与双轨光尘粒子。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与测试重点 |
|---|---|---|
| `DioramaIslandRock` / `DioramaMossLawn` / `DioramaStonePedestal` / `DioramaTreeTrunk` | `sdf`, `material` | 纯 Splat 悬浮微缩盆景岛屿基底、苔藓草坪、石台与倾斜树干 |
| `DioramaCanopyMain` | `sdf`, `material`, `semantic_motion` | 主树冠，使用 `CurlCanopy` 与 3D 风场耦合产生自然叶簇晃动 |
| `DioramaBlossomCrown` | `sdf`, `material`, `semantic_motion` | 粉色花冠，使用 `RadialBreath` 径向呼吸微动 |
| `DioramaHangingLantern` | `sdf`, `material`, `semantic_motion` | 自发光悬挂灯笼，使用 `Pendulum` 锚点摆动并同步旋转 Splat 协方差 |
| `DioramaWindBanner` | `sdf`, `material`, `semantic_motion` | 神社旗帜，使用 `ClothFlutter` 产生布料高频迎风飘动 |
| `DioramaHoverCrystal` | `sdf`, `material`, `semantic_motion` | 自发光悬浮水晶，使用 `HoverBob` 柔和上下浮动 |
| `DioramaWindField` | `wind_field` | 全局 3D 欧拉风场与阵风控制器 |
| `FloatingDustMotesCpu` | `vfx_emitter` | Niagara 模块化 CPU 发射器（`floating_dust_motes`，含 3D 粒子拖尾弧） |
| `FloatingDustMotesGpu` | `vfx_emitter` | 零拷贝 GPU Compute 发射器（`floating_dust_motes_gpu`，`SimTarget::GpuCompute`） |
| `DioramaSunLight` / `DioramaSkyLight` / `LanternGlowLight` / `MainCamera` | 灯光与相机 | 黄金时刻主光照、灯笼暖点光与 3/4 盆景构图主视角 |

## 3. Studio 交互与手工测试步骤

1. **Edit 模式实时微动与浮点预览**：
   - 加载场景后，无需点击 Play，观察树冠、花冠、灯笼、旗帜、水晶及两套漂浮光尘在 Edit 模式下即可平滑微动（得益于 `preview_in_edit: true`）。
   - 选中 `DioramaHangingLantern` 或 `DioramaCanopyMain`，在 `Details -> SemanticMotion` 中调整 `amplitude` / `frequency` / `wind_coupling` 或切换运动原语类型，实时查看视觉响应。
2. **CPU vs GPU Compute VFX 对比与 Play/Stop 回滚**：
   - 分别勾选/取消 `FloatingDustMotesCpu` 与 `FloatingDustMotesGpu` 的 `enabled`，对比带 3D 拖尾弧的 CPU 粒子与零拷贝 GPU Compute 粒子。
   - 切换 **Play / Stop**，验证风场、语义微动和双轨 VFX 均正常步进并在 Stop 后无残留回滚。
3. **运动矢量与 TAA/FSR 2 联调**：
   - 在 `Post-Process` 开启 `Taa` 或 `Fsr2Temporal`，验证语义微动与 GPU 粒子写入 `gbuf_velocity` 后无明显拖影或重影。

## 4. 预期效果与关键验收指标

- 全部 5 种 `SemanticMotionKind` 在 Edit 与 Play 模式下均无 NaN/闪烁，灯笼摆动时各向异性 Splat 朝向跟随枢轴自然旋转。
- `FloatingDustMotesGpu` 零拷贝运行在 WebGPU Core `≤ 8` Storage Buffer 约束内，粒子持续在 `BoxWrapVolume` 中无缝循环。
- 整个场景零三角面残留，纯 3DGS 渲染管线在多样式模式下均稳定输出。

## 5. 关联脚本与自动化回归测试

- **关联文件**：[scenes/diorama_micro_motion_lab.ron](res://scenes/diorama_micro_motion_lab.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime custom_normal_semantic_motion_and_niagara_dust_motes_e2e -- --test-threads=1
  cargo test -p engine-runtime all_scenes_have_matching_contents_docs
  ```
