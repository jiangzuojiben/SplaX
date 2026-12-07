# Intel New Sponza Pixel Showcase（像素风格化 3DGS 全景建筑展示）

[加载测试场景](res://scenes/sponza_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与制作架构

- **场景文件**：`scenes/sponza_showcase.ron`
- **所属分类**：Rendering & Volumetric
- **视觉管线**：`StylizedHdrToPixel`（默认 `pixel_scale = 1` 原生清晰度，按 `P` 切换 `1×/2×`，1px 深度/法线描边，Bayer 4×4 抖动，PCSS 软阴影，Froxel `VolFog.start_distance`，Surfel VCT + SSGI）
- **脚本控制器**：[sponza_showcase.luau](res://scripts/behaviors/sponza_showcase.luau)
- **昼夜预设**：[sponza_day.preset.ron](res://assets/presets/sponza_day.preset.ron) · [sponza_night.preset.ron](res://assets/presets/sponza_night.preset.ron)

本场景以官方 **Intel New Sponza (2022, CC-BY)** 全部 5 套 glTF 2.0 资产包为基础，经由 SplaX 升级版 glTF → 3DGS 表面采样烘焙器（纹理采样分辨率 `MaxTexDim = 2048`、精细三角面下限 `1 mm`）离线烘焙为无损 `SPXG` v1 gzip 二进制点云束（`assets/sponza/baked/*.bin`）。引擎在桌面/高限额 WebGPU 适配器上动态协商最高 `1 GiB` 存储缓冲上限（~`11.18M` Splat 上限，并在受限 `128 MB` WebGPU 适配器上自动均匀降采样兼容），以 **~3.92M 纯 3DGS 点云** 复现高精度中庭建筑、双面丝绒帷幔、Alpha 裁切藤蔓、地中海柏树与上万盏烛台集群。

> **CI / 干净仓库回退机制**：由于 5 套原始 4K glTF 体积庞大且烘焙产物属 `.gitignore` 忽略项，`Sponza_Main` 附带轻量级 SDF 地面回退；在未下载烘焙 `.bin` 的 CI 环境中场景仍可完整加载、步进并渲染通过矩阵测试。

## 2. 5 包资产与 4.0M Splat 高精度预算清单

| 实体 | 烘焙产物 | Splat 预算 | 实测点数 | 核心烘焙特性 |
| :--- | :--- | ---: | ---: | :--- |
| `Sponza_Main` | `assets/sponza/baked/sponza_main.bin` | `2,400,000` | `2,323,143` | `HardDisc`，曲率自适应 `1.8` R2 采样，`2048px` 纹理与 PBR MR 4×4 子槽 |
| `Sponza_Curtains` | `assets/sponza/baked/sponza_curtains.bin` | `500,000` | `500,000` | `doubleSided` 正反双面法线，丝绒粗糙度子槽 |
| `Sponza_Ivy` | `assets/sponza/baked/sponza_ivy.bin` | `550,000` | `550,000` | `alphaMode = MASK` 严格叶缘裁切 + 多遍填充，双面叶片法线 |
| `Sponza_Trees` | `assets/sponza/baked/sponza_trees.bin` | `300,000` | `300,000` | 地中海柏树树叶 Alpha Mask 裁切 + 树皮法线贴图扰动 |
| `Sponza_Candles` | `assets/sponza/baked/sponza_candles.bin` | `250,000` | `250,000` | 烛台蜡体/灯芯/火焰自发光槽，配合 12 盏聚类 `PointLightComp` |
| **合计** | 5 个 SPXG gzip `.bin` | `4,000,000` | **`3,923,143`** | 总磁盘体积 **134.62 MB**，支持 1 GiB 桌面 WebGPU 缓冲（~11.18M 点上限） |

## 3. 多机位、昼夜预设与交互按键

场景预置了 4 台命名 `CameraComp` 机位（默认主视角为中庭一层主廊）：
1. **`Cam_Atrium_Hero`**（默认主摄）：西端中庭正东广角全景，囊括石柱廊、丝绒帷幔、柏树与天窗日照。
2. **`Cam_Colonnade_Sunlight`**：南侧一层拱廊斜视特写，展示斜射太阳光的 PCSS 接触硬化软阴影。
3. **`Cam_Upper_Gallery_Ivy`**：二层东廊俯瞰藤蔓与雕刻柱头，验证细碎植被轮廓与深度描边。
4. **`Cam_Candle_Courtyard`**：中庭夜景与烛台主构图，展示 `VolFog.start_distance` 前景通透与远景柔雾层次。

Play 模式下支持快捷键：
- **`N`**：实时切换 **Day（地中海晴日，隐藏飘浮蜡烛以突出纯净日照建筑纹理）↔ Night（蓝调月夜 + 激活万盏悬浮烛台与 12 盏暖光聚类 `PointLightComp`）**。
- **`1` / `2` / `3` / `4`**：切换上述 4 个建筑机位。
- **`P`**：切换 `pixel_scale = 1`（原生高清像素，默认）↔ `pixel_scale = 2`（经典 2× 像素网格）。

## 4. 本地资产下载与一键烘焙指令

若本地尚未生成 `assets/sponza/baked/*.bin`，将 Intel New Sponza 5 个 glTF 包解压至 `assets/sponza/raw/` 后执行：

```powershell
pwsh -File tools/bake_sponza.ps1
```

离线多视角渲染验收命令：

```powershell
target/release/splax.exe --scene scenes/sponza_showcase.ron render shot --out target/sponza_day.png --width 1280 --height 720 --scale 1
```
