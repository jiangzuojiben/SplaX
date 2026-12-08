# Cornell Box GI & PBR Showcase（经典康奈尔盒全局光照与反射基准场景）

[加载测试场景](res://scenes/cornell_box_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与光学基准设计

- **场景文件**：`scenes/cornell_box_showcase.ron`
- **所属分类**：Rendering & Volumetric
- **视觉管线**：`StylizedHdrToPixel`（默认 `pixel_scale = 1` 原生精度，按 `P` 切换 `1×/2×`，纯封闭环境零天光、零日光、`FullVctSsgiSsr` Radiance Cascades GI + 32-bit Horizon Bitmask Contact GTAO + Hi-Z SSR）
- **脚本控制器**：[cornell_box_showcase.luau](res://scripts/behaviors/cornell_box_showcase.luau)

本场景严格依据 Cornell University Program of Computer Graphics / Morgan McGuire 标准几何拓扑与测量漫反射率生成 3 套 glTF 2.0 源资产（位于 `assets/cornell_box/raw/`，放大至 `4.0m × 4.0m × 4.0m` 以在 3-Cascade `32³` 各向异性 Surfel Clipmap C0 与 2.5D SSRC 中保留精细空间分辨率），通过 `splax asset convert` 烘焙为无损 `SPXG` `.bin`（**实测总计 `518,400` Splat，磁盘体积 `7.61 MB`**）。照明完全依赖与天花板发光灯片精确重合的 `Ceiling_RectLight`（启用硬/软阴影，垂直向下发射暖白光），用于定量检验：
1. 左右红墙（`[0.63, 0.065, 0.05]`）与绿墙（`[0.12, 0.45, 0.15]`）对白色高矮方块及地面的多弹跳漫反射溢色；
2. 零天光全封闭盒体在 32-bit Contact GTAO 与各向异性 `dir_occ` 隔离下的严格零漏光表现；
3. 切换 **Chrome + Clearcoat Spheres** 变体后 Hi-Z SSR 与 Surfel Specular 对红绿墙体及顶灯的镜面能量守恒反射。

## 2. 分层资产与交互控制

| 实体 | 烘焙产物 | 实测 Splat 数 | 材质与用途 |
| :--- | :--- | ---: | :--- |
| `CornellBox_Room` | `assets/cornell_box/baked/cornell_box_room.bin` | `307,200` | 红/绿/白漫反射墙面 + `KHR_materials_emissive_strength` 顶灯片（含 SDF 地面回退） |
| `CornellBox_Blocks` | `assets/cornell_box/baked/cornell_box_blocks.bin` | `115,200` | 经典 `+17°` 高方块与 `-17°` 矮方块（默认激活） |
| `CornellBox_Spheres` | `assets/cornell_box/baked/cornell_box_spheres.bin` | `96,000` | 铬金属镜面球（`metallic=1.0, rough=0.06`）+ 清漆陶瓷球（`KHR_materials_clearcoat`） |

Play 模式快捷键：
- **`M`**：实时切换 **Blocks（经典双漫反射方块）↔ Spheres（镜面金属 + 清漆陶瓷球）**。
- **`L`**：循环切换 **暖钨丝顶灯（默认）→ 6500K 中性白顶灯 → 侧向掠射聚光对照**。
- **`1` / `2` / `3`**：切换 `Cam_Classic_Front`（正视全景）、`Cam_Corner_Bounce`（墙角溢色特写）与 `Cam_Low_Specular`（低角镜面反射机位）。
- **`P`**：切换 `pixel_scale = 1`（默认）↔ `2`。

## 3. 本地烘焙与离线渲染验收命令

```powershell
pwsh -File tools/bake_cornell_box.ps1
target/release/splax.exe --scene scenes/cornell_box_showcase.ron render debug-sheet --sheet-preset gi --scale 1 --out target/cornell_gi_sheet.png
target/release/splax.exe --scene scenes/cornell_box_showcase.ron render shot --scale 1 --width 960 --height 720 --out target/cornell_classic.png
```
