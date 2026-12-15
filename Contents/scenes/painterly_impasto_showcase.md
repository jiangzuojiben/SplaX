# Painterly Impasto 3DGS Showcase（3DGS 厚涂油画展示）

[加载测试场景](res://scenes/painterly_impasto_showcase.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/painterly_impasto_showcase.ron`
- **所属分类**：Rendering & Volumetric
- **默认管线模式**：`PainterlyImpasto`（Oil Painting 预设）
- **设计参考**：灵感来自 Maxime Heckel 的程序化厚涂油画着色器（`painting9`），结合 3D Gaussian Splatting 原生三维笔触架构实现。
- **测试目标**：
  - 验证 **Painterly 3.0** 3DGS 原生笔触管线：可分离 ETF 结构张量滤波、3 层粗到细可见表面 3D 锚定笔触播种（Early-Z 深度遮挡保护 + 有界轮廓外溢 `edge_overhang_px`）、抛物线弯曲、笔毛沟槽、边缘颜料堆积棱与画布锁定冷压纸纹。
  - 验证 3×3 Sobel 高度场法线与 Blinn-Phong 立体厚涂高光光照在旋转镜头与动态光影下的 3D 空间一致性（无贴屏滑动、无被遮挡背面穿帮）。
  - 验证 **Oil Painting (Sculpted)**、**Thick Impasto (Heavy-Body)**、**Watercolor (Cold-Press Wash)**、**Anime Cel (Hand-Painted)** 四种媒介分化（水彩干边聚集 `watercolor_edge_darkening`、冷压纸谷颗粒沉淀 `watercolor_granulation`、高光纸面留白 `watercolor_paper_reserve`；日漫赛璐璐分层 `anime_cel_steps` / `anime_cel_softness`、硬边逆光轮廓 `anime_rim_strength`、暗部轻排线 `anime_shadow_hatch`、通透冷紫暗部色偏 `anime_shadow_tint_srgb` 及光影感知压感 G 笔融色勾线）及 **Pixel Art** / **None (Raw HDR PBR)** 预设切换，以及可选 **Handmade Ink Outlines（手绘抖动墨线）** 与 **Deckled Gallery Frame（画廊白边毛边画框）**。

## 2. 核心实体清单

| 实体名称 | 关键组件 | 视觉表现角色 |
|---|---|---|
| `CeruleanCanvasTable` | `sdf`, `material` | 蔚蓝油画底涂桌面（承接柔和阴影与暖冷色反光） |
| `GoldenLemonWhole` | `sdf`, `material` | 暖镉黄柠檬静物（次表面散射 + 厚涂高光与暗部暖冷偏移） |
| `HalvedCitrusRind` / `CitrusCreamPith` | `sdf`, `material` | 切半柑橘果肉与奶油白果皮边缘（高饱和笔触层叠） |
| `TerracottaPitcher` | `sdf`, `material` | 陶土清漆水罐（检验双层高光在油画笔触棱上的表现） |
| `SunlitCanopyOlive` / `SunlitCanopyLime` | `sdf`, `material` | 逆光橄榄绿与青柠绿树冠（检验楔形叶笔触与远近自适应尺寸） |
| `WhiteBlossomCluster` | `sdf`, `material` | 素白花簇（检验明暗对比与高光点彩笔触） |
| `AfternoonSun` / `WarmRimLamp` / `PainterlySky` | 光源组件 | 暖阳方向光 + 暖轮廓点光 + 蔚蓝天光 IBL |

## 3. Studio 交互与手工测试步骤

1. 在 `Style` 面板依次切换 **Oil Painting**、**Thick Impasto**、**Watercolor**、**Anime Cel**、**Pixel Art** 与 **None (Raw HDR PBR)**，对比油画塑形、厚涂棱边高光、水彩晕染留白、日漫赛璐璐手绘笔触与像素量化效果。
2. 展开 **Painterly Impasto (3DGS Brushstrokes)** 相关参数组：
   - 切换 `Medium`（`Oil` / `Impasto` / `Watercolor` / `AnimeCel`）并调节 `Edge Overhang`、`Impasto Relief`、`Ridge Specular`、`Edge Paint Load`、`Bristle Density`；
   - 在 `Watercolor` 媒介下调节 `Edge Darkening`、`Granulation` 与 `Paper Reserve` 观察水彩物理表现；
   - 在 `AnimeCel` 媒介下调节 `Cel Shading Steps`（2~5）、`Cel Edge Softness`、`Anime Rim Light`、`Shadow Pen Hatching` 与 `Shadow Tint` 观察日漫赛璐璐分层、尖头马克笔笔触与压感 G 笔融色勾线效果；
   - 勾选 **Handmade Ink Outlines** 与 **Deckled Gallery Frame** 体验钢笔淡彩与画廊装裱毛边效果。
3. 拖拽视口 360° 旋转镜头，确认 3D 笔触牢牢锁定在三维表面且帧率流畅稳定。

## 4. 关联脚本与自动化回归测试

- **关联文件**：[scenes/painterly_impasto_showcase.ron](res://scenes/painterly_impasto_showcase.ron)
- **自动化测试命令**：
  ```powershell
  cargo test -p engine-runtime painterly_impasto_showcase_renders_all_presets
  cargo test -p engine-render painterly3_ -- --test-threads=1
  ```
