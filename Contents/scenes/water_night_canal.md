# Water Showcase 3: Night Urban Canal & Multi-Light SSR（夜间城市运河与多光源镜面反射）

[加载测试场景](res://scenes/water_night_canal.ron) · [返回总索引](res://Contents/README.md)

## 1. 场景概述与测试目标

- **场景文件**：`scenes/water_night_canal.ron`
- **所属分类**：World, Terrain & Physics
- **默认渲染管线**：`StylizedHdrToPixel`（全 4 种渲染管线对比基准：`None` / `StylizedHdrToPixel` / `PainterlyImpasto` / `GlyphAscii`）
- **测试目标**：
  - 验证 **夜间高吸收深色运河（`WaterMaterialPreset::NightCanal`）** 在微风波纹下的 **Hi-Z SSR + Clustered PointLight + Visible LTC Area Light (`RectLight`) 水面镜面光带反射**；
  - 验证 **湿润驳岸与跨河石拱桥（`wet_band_height`）**：运河两侧石质防波堤在水线附近呈现高平滑、低反射率的湿润暗化过渡带；
  - 验证 **全 4 种风格化管线（HDR / Pixel-GS / Painterly 3.0 / ASCII）** 下水面反射、Beer-Lambert 水深吸收、Bloom 辉光与水面高光一致性。

## 2. 核心实体与组件清单

| 实体名称 | 关键组件 | 作用与验证重点 |
|---|---|---|
| `NightCanalWater` | `water_body` (`lake`, `night_canal`) | 11.2m × 46m 深色高镜面运河水体，叠加微弱波纹与 SSR 反射 |
| `CanalCobbleBed` / `CanalSeawall_*` | `sdf`, `material` | 水下鹅卵石河床与两侧驳岸石墙（验证水线湿润带与水底吸收） |
| `CanalBridgeArch` | `arch_build` (`Arch`) | 横跨运河的石拱桥，投影倒映在桥下暗水面上 |
| `QuayHouse_*` | `sdf`, `material` | 运河两岸城市立面建筑群，形成丰富霓虹倒影轮廓 |
| `NeonSign_*` / `TavernWindow_*` | `rect_light` (`visible_in_camera: true`) | 4 块可见青色/洋红霓虹灯牌与暖金酒馆橱窗 LTC 面光源，水面呈狭长拉丝倒影 |
| `CanalLanternLight_*` / `LanternPost_*` | `point_light`, `sdf` | 6 盏沿河铁艺暖色路灯，检验多光源在水面上的聚类 GGX 高光 |
| `CanalGondola` / `GondolaBowLantern` | `sdf`, `buoyancy`, `point_light` | 带船头提灯的运河贡多拉小舟 |
| `CanalWillow_West` / `East` | `vegetation` (`weeping_willow`), `wind_responder` | 垂柳微风摇曳并与夜间月光形成冷暖对比 |
| `MainCamera` / `Cam_BridgeTop` / `Cam_GondolaLevel` | `camera` | 低角度桥拱夜景、高空俯瞰与近水面极限镜面反射视角 |

## 3. Studio 交互与命令行验证

1. 保持默认 `StylizedHdrToPixel` 管线，观察两岸青/洋红 `RectLight` 与暖色街灯如何在深色波纹水面上拉出色彩鲜明的高光灯柱；
2. 依次切换 `None`、`PainterlyImpasto`、`GlyphAscii` 管线，确认水体在像素化、油画笔触（顺流方向流场引导）与字符矩阵模式下均保持稳定可读性与风格融合；

```powershell
cargo run -p splax -- --scene scenes/water_night_canal.ron verify --checks all
cargo run -p splax -- --scene scenes/water_night_canal.ron render shot --out canal_pixel.png --scale 1
cargo run -p splax -- --scene scenes/water_night_canal.ron render debug-sheet --sheet-preset lighting --out canal_sheet.png
```
