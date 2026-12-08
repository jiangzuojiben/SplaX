# Amazon Lumberyard Bistro Pixel Showcase（巴黎街景与酒馆室内全材质 3DGS 展示）

[加载测试场景](res://scenes/bistro_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与 AAA 导入管线升级

- **场景文件**：`scenes/bistro_showcase.ron`
- **所属分类**：Rendering & Volumetric
- **视觉管线**：`StylizedHdrToPixel`（默认 `pixel_scale = 1` 原生清晰度，按 `P` 切换 `1×/2×`，PCSS 软阴影、Froxel Clustered Lighting + `VolFog`、Radiance Cascades GI + 32-bit Bitmask Contact GTAO + Hi-Z SSR）
- **脚本控制器**：[bistro_showcase.luau](res://scripts/behaviors/bistro_showcase.luau)
- **昼夜预设**：[bistro_day.preset.ron](res://assets/presets/bistro_day.preset.ron) · [bistro_night.preset.ron](res://assets/presets/bistro_night.preset.ron)

本场景导入 **Amazon Lumberyard Bistro（`zeux/niagara_bistro`, CC-BY 4.0，含完整巴黎街景与酒馆室内 `551` Mesh / `4.21M` 实例化三角面 / `254` 材质）**，依托升级后的 `engine-assets` 通用 glTF 2.0 导入器完成高保真表面 3DGS 烘焙（`assets/bistro/baked/bistro_full.bin`，**实测 `4,234,754` Splat，磁盘体积 `149.38 MB` SPXG gzip**）：
- **纯安全 Rust `.dds` (DX10 BC1–BC7) 解码**：通过 `dds` 0.2 crate 与 `MSFT_texture_dds` 扩展自动解析全套 `343` 张 BC7/BC5 贴图（零 C/C++ FFI，完全兼容 `wasm32-unknown-unknown`）；
- **`KHR_materials_pbrSpecularGlossiness` 与 `_ddna` 法线重建**：自动转换漫反射/高光光泽度贴图至金属度/粗糙度量化材质槽，并对 2 通道法线贴图自动重构 `nz`；
- **`KHR_materials_transmission` 玻璃反射映射**：酒瓶、橱窗玻璃映射为低粗糙度 ClearCoat 槽位以接收 Hi-Z SSR 高光反射。

> **CI / 干净仓库回退机制**：由于 Bistro 原始包（~1.19 GB）与烘焙 `.bin` 属于 `.gitignore` 忽略项，`Bistro_Full` 附带轻量级 SDF 街面回退，保证无本地大资产的 CI 环境仍可通过全部场景矩阵校验。

## 2. 36 盏聚类局部光源与 4 机位说明

场景从官方 `KHR_lights_punctual` 提取并精选 **36 盏精确世界坐标点光源**（含街灯、窄巷壁灯、彩色咖啡串灯、露天遮阳篷与酒馆室内吊灯，由 Froxel Clustered Lighting 实时剔除求值），并预置 4 台建筑摄影机：
1. **`Cam_Bistro_Street_Hero`**（默认主摄）：沿用原包标准主摄视角，沿鹅卵石主街正望转角 Bistro 酒馆与露天咖啡座。
2. **`Cam_Bistro_Alley_Bounce`**：窄巷多弹跳漫反射视角，展示石墙与遮阳篷间的暖色间接光照。
3. **`Cam_Bistro_Patio_Close`**：近景咖啡座与橱窗玻璃，核验 Contact GTAO 桌椅接触闭塞、树叶 Alpha Mask 裁切及 SSR 反射。
4. **`Cam_Bistro_Interior_Bar`**：酒馆吧台室内封闭空间视角，检验各向异性 Surfel Clipmap + SSRC 对室外天光的严格隔离与室内暖光层次。

Play 模式快捷键：**`N`** 切换晴朗金午 Day ↔ 钴蓝夜色 Night；**`1`–`4`** 切换机位；**`P`** 切换 `1×/2×` 像素网格。

## 3. 本地拉取烘焙与离线渲染命令

```powershell
pwsh -File tools/bake_bistro.ps1
target/release/splax.exe --scene scenes/bistro_showcase.ron render shot --out target/bistro_day.png --width 1280 --height 720 --scale 1
target/release/splax.exe --scene scenes/bistro_showcase.ron render debug-sheet --sheet-preset gi --scale 1 --out target/bistro_gi_sheet.png
```
