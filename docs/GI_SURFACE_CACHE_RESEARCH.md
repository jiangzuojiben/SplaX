# Unity Surface Cache GI 对 SplaX 的参考价值与重构方向

**建议保留 Cluster BVH、World RC 和 SSILVB，先改善方向采样、时域累积和屏幕空间重建，再逐步将近中距离不透明表面的漫反射 GI 迁移到表面缓存。** World RC 继续服务于远场、体积光照和反射回退。

Sponza 对照实验表明，当前采样方向显著影响中庭地面的明暗。屏幕外反弹缓存不足也可能导致暗部能量损失，仍需统计命中覆盖率才能确认。

> **资料与范围**　2026 年 12 月 22 日调研。下列视频和 PDF 对应 Unity 的 Rasmus Rønn Nielsen 在 GPC 2026 的同一场演讲。已阅读 PDF 全部 101 页及讲者备注，并核对 Unity 6.7 官方文档。YouTube 播放和字幕接口访问失败，未独立核实现场演示和问答。下文页码按 PDF 阅读器显示的页序计。SplaX 实验均通过离线 Shader 变体完成，设计建议尚未写入正式渲染管线。

[演讲视频](https://www.youtube.com/watch?v=m15_Quyb4hw) · [完整 PDF](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf) · [Unity 6.7 官方配置文档](https://docs.unity.com/en-us/engine/6000.7/manual/lighting-overview/lighting/surface-cache-gi/volume-override-reference) · [Sponza 交互实验](gi-surface-cache/angles.html)

## 一、Unity 的设计取舍

Unity 把光照估计从屏幕像素转移到世界空间中的表面小片（Patch）。相近且朝向一致的表面共享光照，再由屏幕空间重建每个像素的漫反射照明。场景分辨率与射线预算由此可以分别控制。

| 技术来源 | 借鉴内容 |
|---|---|
| DDGI | 世界空间缓存，降低逐像素追踪成本 |
| EA GIBS | 在几何表面计算和缓存光照 |
| Kajiya Renderer | 级联空间结构与滚动更新 |
| NVIDIA SHARC | 位置和法线联合索引、球谐函数（SH）编码 |
| ReSTIR / RIS | 针对特定光源的重要性采样，以及对候选数量和方差的权衡 |

```mermaid
flowchart TD
    A[G-Buffer 深度与几何法线] --> B[表面 Patch 分配]
    B --> C[级联位置与法线索引]
    C --> D[世界空间 Surface Cache]
    D --> E[半球射线采样]
    D --> F[自发光显式采样]
    D --> G[点光源与聚光灯采样]
    E --> H[SH L1 辐照度]
    F --> H
    G --> H
    H --> I[Patch 时域累积]
    I --> J[空间邻域过滤]
    J --> K[低分辨率随机查询]
    K --> L[À-Trous 降噪]
    L --> M[几何感知上采样]
    M --> N[逐像素法线求值]
    N --> O[最终 PBR 合成]
    I -->|多次反弹| D
```

这套方案覆盖动态几何和动态光照，设计时没有假设设备具备硬件光追、Bindless Resources 或 TAA、DLSS 等外部降噪能力。对支持软件 BVH、移动端和原生分辨率像素风格的 SplaX，这些约束尤其有参考价值。

参考 [PDF 第 9–23 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=9)。

## 二、与当前 SplaX 的对照

| 模块 | SplaX 当前实现 | Unity Surface Cache GI | 建议 |
|---|---|---|---|
| 几何加速 | Cluster BVH + Surfel Cards | 三角形 BVH / 硬件光追 | 保留 |
| 空间结构 | 4 级滚动 Clipmap | 级联表面缓存 | 逐步演进 |
| 光照缓存位置 | 空间网格中心 | 几何表面 | 近场优先重构 |
| 缓存索引 | XYZ | XYZ + Normal | 增加表面朝向 |
| 射线分布 | 固定 Fibonacci 球面 | 均匀半球采样 | 按缓存类型区分 |
| 光照编码 | Geomerics L1 | Irradiance SH L1 | 统一物理定义 |
| 多次反弹 | 上一帧 3D SH Atlas | Patch 自采样 | 改善缓存覆盖 |
| 屏幕外缓存分配 | 主要由可见像素驱动 | Bounce Allocation | 增加受限分配 |
| 时域过滤 | 固定权重与静态冻结 | 方差引导累积 | 优先重构 |
| GI 空间降噪 | 探针插值与可见性权重 | 随机查询 + À-Trous | 补充重建阶段 |
| 近场遮蔽 | SSILVB + Hybrid AO | SSAO | 保留 |
| 光泽反射 | SSR + RT Glossy | 独立 SSR 等 | 保留 |
| 体积光照 | World RC Atlas | 表面缓存不直接支持 | 保留 |

## 三、实测发现：32 条固定射线对方向过于敏感

当前每个探针重复使用相同的 32 条 Fibonacci 球面射线。相邻探针会以相同方向观察场景。对于 Sponza 的狭长天窗，一批探针可能集中命中天空，另一批则完全错过开口。

代码见 [方向生成](../crates/engine-render/shaders/common/world_rc.wgsl#L43) 和 [探针追踪](../crates/engine-render/shaders/world_rc.wgsl#L623)。

### 实验条件

- Sponza 的 `Cam_Atrium_Hero`，896 × 614，Desktop Realistic，Tier 2，取第 8 帧的 Indirect GI 通道。
- 相同相机、材质、太阳、天空光、曝光、缓存更新与合成流程。每条射线最多访问 [128 个 BVH 节点](../crates/engine-render/shaders/world_rc.wgsl#L598)。
- 只改变采样方位角、探针之间是否共用相同方向，以及每个探针的射线数。追踪和 SH 投影使用相同的旋转方向。
- 中庭地面的统计窗口为左上角起算的像素区间 `x ∈ [302, 555)`、`y ∈ [523, 608)`。

![三种采样方式的同角度对照，黄色框标记中庭地面统计区域](gi-surface-cache/angles.png)

[打开交互实验，切换四个角度查看 12 张原图](gi-surface-cache/angles.html)。在本地浏览器中打开 HTML，并将同目录图片保留在原位。

### 同一地面区域的间接光亮度

| 采样方位角 | 32 条，统一方向 | 32 条，按世界网格旋转 | 128 条，统一方向 |
|---|---:|---:|---:|
| 0° | 42.28 | 59.84 | 67.37 |
| 90° | 46.24 | 60.81 | 72.92 |
| 180° | 22.22 | 62.45 | 67.28 |
| 270° | 85.89 | 54.55 | 71.93 |
| **逐像素标准差均值** | **28.20** | **16.75** | **7.30** |

亮度取 PNG 的 0–255 显示值，按 `0.2126R + 0.7152G + 0.0722B` 计算。前四行是区域均值。最后一行先对每个像素在四个方位角下求总体标准差，再对区域内所有像素取平均。该指标衡量对采样方向的敏感度，不能直接说明线性辐照度、时间闪烁或物理准确度。

| 当前 32 条射线 | 32 条，每探针独立旋转 | 128 条高采样对照 |
|---|---|---|
| ![当前 32 条](gi-surface-cache/hero-yaw0-indirect-gi.png) | ![独立旋转 32 条](gi-surface-cache/hero-cell0-indirect-gi.png) | ![高采样 128 条](gi-surface-cache/hero-high0-indirect-gi.png) |
| 地面出现大片明暗分区 | 区域均值趋稳，但出现棋盘状斑块 | 地面光照更加连续，方向敏感度下降 |

同一块地面仅随采样方向变化就出现接近 **3.9 倍**的平均亮度差异。需要区分两个预算：

- **BVH Steps** 控制单条射线的遍历深度。此前的天空漏光修复提高了遍历上限，并拒绝未完成遍历的天空透射。
- **Rays Per Probe** 控制一个探针对周围方向的采样密度。本次实验表明它依然是显著的误差来源。

128 条射线组每次更新的射线数是现有方案的四倍，适合作为质量对照。生产路径应优先尝试跨帧补充方向和方差控制。

## 四、五个值得借鉴的技术方向

### 4.1 从空间探针演进到表面 Patch

Unity 将位置和法线共同量化为索引。法线通过八面体映射分成 4 × 4 个方向，再通过间接表将虚拟索引映射到实际 Patch 数据。分配采用环形缓冲区，分摊整理碎片的开销。参见 [PDF 第 23–33 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=23)。

```text
Position → 空间量化 XYZ → PositionIndex
Normal   → 八面体映射 → 4 × 4 方向量化 → NormalIndex

PatchIndex = PositionIndex × 16 + NormalIndex
```

空间探针位于规则网格中心，需要处理探针落入墙体、背面采样和跨墙插值。表面缓存允许同一位置附近朝向相反的墙面拥有独立的照明记录。平行且距离很近的表面仍可能共享缓存，宜增加平面距离和可见性约束。

Splat 已携带世界位置、几何法线、协方差与覆盖范围、Albedo、材质及自发光信息。可以复用 `BucketSurfel8B` 和 Cluster BVH 提供命中数据。为 Patch 选择射线原点时，应避免依赖 GPU 线程组调度次序。Unity 在低分辨率分配阶段打乱像素顺序，得到近似按投影面积分布的样本。参见 [PDF 第 35–43 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=35)。

按当前 [4 级、每级 64³ 个单元的配置](../crates/engine-render/src/lighting.rs#L69)，每单元一个 u32 的索引表约为 4 MiB。直接扩展 16 个方向后仅索引表就达到 64 MiB，增加 60 MiB。建议先在近场稀疏分配少量活动表面，远场保留空间探针。用稳定几何法线决定 Patch 归属，细节法线留到逐像素求值，避免植被与帷幕褶皱造成过多分桶。

### 4.2 Bounce Allocation 与屏幕外多次反弹

Unity 给出了关闭多次反弹、开启多次反弹、再开启命中点缓存分配的对照。参见 [PDF 第 71–74 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=71)。

| 关闭多次反弹 | 多次反弹与 Bounce Allocation 同时开启 |
|---|---|
| ![Unity 关闭多次反弹](gi-surface-cache/unity-page72.png) | ![Unity 启用多次反弹与命中点分配](gi-surface-cache/unity-page74.png) |

图源为 Rasmus Rønn Nielsen，Unity，GPC 2026 演讲 PDF 第 72 和 74 页。

当前 SplaX 从 [可见像素分配探针](../crates/engine-render/shaders/world_rc.wgsl#L454)，再在 [命中点查询上一帧 Atlas](../crates/engine-render/shaders/world_rc.wgsl#L1010)。[严格查询](../crates/engine-render/shaders/common/world_rc.wgsl#L152) 为降低跨薄墙漏光，限制了向粗层级回退的条件。射线可以命中屏幕外墙面，但那里可能缺少可供下一次反弹读取的缓存。

| 离线消融实验 | 全画面 GI 平均亮度 |
|---|---:|
| 关闭 World RC 多次反弹 | 31.61 |
| 当前实现 | 34.37 |
| 按 Atlas 置信度归一化的实验版本 | 35.01 |

当前机位的多次反弹有贡献，单独归一化对全图均值影响较小。要判断屏幕外缓存覆盖不足是否是暗部能量损失的主因，仍需统计命中点有效率，并保持相同曝光做对照。

```mermaid
flowchart LR
    A[可见表面] --> B[Rank 0 Patch]
    B --> C[追踪 GI 射线]
    C --> D{命中表面有有效缓存吗}
    D -->|有| E[读取间接光]
    D -->|无| F[提交分配请求并去重]
    F --> G[Rank 1 Patch]
    G --> H[下一帧参与光照求解]
    H --> B
```

建议先给可见 Patch 分配 75% 预算，间接命中 Patch 分配 25%。只有 Rank 0 可以请求新 Patch，Rank 1 降频更新且不再递归分配。使用 GPU 队列收集请求并去重。该比例是实验起点，需根据缓存未命中率和移动镜头下的回收压力调整。

[Unity 官方配置说明](https://docs.unity.com/en-us/engine/6000.7/manual/lighting-overview/lighting/surface-cache-gi/volume-override-reference) 也将命中点分配作为可选质量功能，限制为仅可见 Patch 可以发起分配。

### 4.3 低采样率与方差引导的时域累积

当前每个探针重复相同的 32 条方向，按固定权重混合新旧光照。满足静态条件后约 8 帧冻结更新。重复方向无法持续补充缺失角度。参见 [World RC 时域混合](../crates/engine-render/shaders/world_rc.wgsl#L1089) 和 [静态冻结逻辑](../crates/engine-render/src/pipeline.rs#L8211)。

建议每次更新使用 8 或 16 条新方向，按世界坐标和有效采样序号生成确定性低差异序列。每个缓存项可增加如下历史统计。

```rust
struct GiHistory {
    sample_count: u32,
    luminance_mean: f32,
    luminance_m2: f32,
    confidence: f32,
}
```

| 区域 | 建议策略 |
|---|---|
| 新分配缓存 | 高优先级初始化 |
| 天窗、门洞 | 按方差增加采样 |
| 平坦墙面 | 低方差时减少采样 |
| 已收敛的静态区域 | 冻结，保持像素风格画面的稳定性 |
| 动态光源影响区域 | 降低历史权重 |
| 几何变化区域 | 对受影响缓存定向失效 |

现有空间探针仍应使用球面分布。迁移到具有明确朝向的表面 Patch 后，再采用演讲中的均匀半球分布，并同步修改 SH 投影、余弦卷积与归一化。

### 4.4 SH 空间降噪与几何感知重建

Unity 将 GI 降噪独立于最终 TAA。先在 Patch 空间进行方差引导的时域累积和可选邻域过滤，再在低分辨率下随机查询附近 Patch，使用 À-Trous 滤波，最后按几何信息上采样并用逐像素法线求值。参见 [PDF 第 75–86 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=75)。

SplaX 可先用现有 World RC 输出测试以下链路。

```text
World RC / Surface Cache
  → 低分辨率 SH 查询
  → 深度、法线、平面距离权重
  → À-Trous 降噪 2～3 轮
  → 几何感知上采样
  → 全分辨率法线 SH 求值
  → SSILVB + AO 能量合成
  → 材质与间接漫反射合成
```

在乘 Albedo 之前过滤低频光照，保留石材纹理、帷幕图案和像素边界。[gi_ssr_composite.wgsl](../crates/engine-render/shaders/gi_ssr_composite.wgsl#L580) 已将间接光和材质颜色分开。现有 Geomerics L1 与 Unity 的 Irradiance SH L1 在物理含义与求值方式上存在差异，迁移前需要核对编码、余弦卷积和能量归一化，防止重复卷积。

### 4.5 按光源类型选择采样策略

Unity 尝试过以 Patch 为单位的 ReSTIR GI，以及用低阶 SH 引导 RIS。前者缺少足够多的有效相邻候选，后者的目标函数过于平滑。重采样引入的额外方差抵消了收益。环境光和太阳反弹最终采用均匀半球采样。参见 [PDF 第 54–69 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=54)。

| 光源 | SplaX 建议方案 |
|---|---|
| 天空光 | 低差异方向采样，随后验证重要性采样 |
| 太阳反弹 | 表面命中与太阳可见性追踪 |
| 自发光 Splat | 自发光 Cluster 显式采样，与半球采样通过 MIS 合并 |
| 点光源 | 光源采样与连接射线 |
| 聚光灯 | 光锥采样与 RIS |
| 面光源 | 面积采样与可见性追踪 |
| 大量直接光源 | 保留现有 MegaLights / ReSTIR DI |

利用现有自发光 Splat 与 Surfel Card 数据构建自发光 Cluster 列表，可在 Sponza 夜景蜡烛、霓虹灯和动态火焰中验证收益。完整的 ReSTIR GI 暂不列入优先开发项。

## 五、建议架构：Surface Cache 与 World RC 分工

```mermaid
flowchart TD
    A[Gaussian Splat Scene] --> B[Cluster BVH]
    A --> C[2DGS Visibility Buffer]
    C --> D[G-Buffer]
    D --> E[Surface Patch Allocation]
    E --> F[Surface Irradiance Cache]
    B --> G[共享 GI Ray Tracing]
    F --> G
    G --> H[Bounce Allocation]
    H --> F
    G --> I[SH Temporal Accumulation]
    I --> J[Surface GI Filtering]
    J --> K[Diffuse GI Reconstruction]
    B --> L[World RC Clipmap]
    L --> M[远场 GI]
    L --> N[Volumetric Fog]
    L --> O[Volumetric Splats]
    L --> P[RT Glossy Fallback]
    D --> Q[SSILVB Contact GI]
    D --> R[Hybrid AO]
    K --> S[Indirect Diffuse Composite]
    M --> S
    Q --> S
    R --> S
    S --> T[PBR Final]
    P --> T
```

| 模块 | 责任 |
|---|---|
| Surface Cache | 近中距离不透明表面漫反射 GI |
| World RC | 远场、空气空间、体积光照、反射回退 |
| SSILVB | 接触 GI、近距离细节 |
| Hybrid AO | 微小遮蔽 |
| SSR | 屏幕空间高频反射 |
| RT Glossy | 屏幕外光泽反射 |
| Cluster BVH | 各类射线查询共享的几何加速结构 |

Surface Cache、World RC 和 SSILVB 在重叠区域可能重复贡献同一部分能量。近远场应使用覆盖率与置信度加权过渡，保留现有近场覆盖率对远场贡献的约束。

**为什么保留 World RC？** 演讲明确讨论了表面缓存的限制。体积照明和镜面反射需要其他路径支持，动态几何可能包住旧 Patch，相邻平面可能串光。噪声与响应速度之间也存在权衡，超大世界并非该方案的主要设计目标。参见 [PDF 第 91–92 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=91)。

SplaX 已有多个 World RC 的使用方。迁移漫反射时，应继续验证 [体积雾](../crates/engine-render/shaders/volfog_inject.wgsl#L477)、[体积 Splat](../crates/engine-render/shaders/vol_splat_shade.wgsl#L97) 与 [RT Glossy](../crates/engine-render/shaders/rt_glossy_trace.wgsl#L233) 的读数、回退和资源生命周期。

## 六、跨平台性能与质量分档

### Unity 公布的测试

测试场景 Atrio 包含约 450 万个三角形和约 1.6 万个 Patch，开启了 Bounce Allocation。数据来自 [PDF 第 94–98 页](https://static.graphicsprogrammingconference.com/public/2026/talks/scaling-realtime-global-illumination-across-every-device/nielsen-scaling-realtime-global-illumination-across-every-device.pdf#page=94)。

| 设备 | 配置 | 初始 GI 耗时 | 运行两分钟后 |
|---|---|---:|---:|
| RTX 3080 Ti | 2560 × 1440，高质量，硬件 RT | 1.034 ms | 未列出 |
| Samsung S22 / Xclipse 920 | 2340 × 1080，Render Scale 0.5，低质量，硬件 RT | 3.625 ms | 4.880 ms |
| Samsung S24 / Xclipse 940 | 2340 × 1080，Render Scale 0.5，低质量，硬件 RT | 2.768 ms | 2.745 ms |

以上测量不含 BVH 更新。iPhone 12 Mini 无硬件光追演示使用了另一个场景。演讲时 WebGPU 支持仍在开发。SplaX 使用 Splat 软件 BVH，不能直接套用这些耗时。

RTX 3080 Ti 上的屏幕降噪与上采样合计约 0.458 ms，高于光照估计的 0.188 ms。性能分析要分别统计射线追踪、BVH 更新、缓存维护、过滤和重建，移动端还应检查热稳态。

### SplaX 建议实验起点

下表为待验证参数，尚未在各目标设备上完成性能测试。

| 配置 | Mobile Low | WebGPU / Mobile High | Desktop High | Desktop Ultra |
|---|---:|---:|---:|---:|
| 活跃 Patch 上限 | 4K | 8K | 16K | 32K |
| 每次更新射线数 | 2–4 | 4–8 | 8–16 | 16–32 |
| 间接 Patch 分配 | 关闭 | 可选 | 开启 | 开启 |
| À-Trous 轮数 | 1 | 2 | 2 | 3 |
| 多次反弹 | 低频 | 开启 | 开启 | 开启 |
| 远场 World RC | 简化 | 简化 | 完整 | 完整 |
| RT Glossy | 关闭 | 关闭 | 可选 | 开启 |

当前 [World RC Probe Trace](../crates/engine-render/shaders/world_rc.wgsl#L594) 已占用 8 个 Storage Buffer 绑定。增加命中点请求队列、历史缓冲与材质查询时，优先拆分 GPU Pass 或复用缓冲布局。要同时检查 Rust 与 WGSL 的绑定类型、对齐、写入次序和各平台设备限制。

## 七、重构路线与调试视图

| 阶段 | 工作内容 | 验证重点 | 优先级 |
|---|---|---|---|
| Phase 0 | GI 调试通道、能量分解、探针覆盖率 | 建立可复现对照基线 | P0 |
| Phase 1 | 低差异射线序列、方差累积、收敛冻结 | 减少方向敏感度，保持静态稳定 | P0 |
| Phase 2 | SH 空间滤波、À-Trous、几何感知上采样 | 减少斑块，保持薄墙和材质边界 | P0 |
| Phase 3 | Bounce Allocation | 验证屏幕外反弹贡献与缓存压力 | P0 |
| Phase 4 | 位置 + 法线的 Surface Cache | 改善薄墙隔离和表面精度 | P1 |
| Phase 5 | 自发光显式采样、点光源 RIS | 改善夜景与动态灯光 | P1 |
| Phase 6 | World RC 远场与体积光照分工 | 验证近远场过渡、体积和反射 | P1 |
| Phase 7 | 移动端、WebGPU 性能分档 | 真机测试与热稳态测量 | P2 |

### Render Debugger 建议新增的通道

| 调试视图 | 用途 |
|---|---|
| Sky Transmittance | 检查天空遮蔽 |
| Probe Confidence | 判断缓存可靠性 |
| Probe Coverage | 判断空间覆盖 |
| BVH Budget Exhaustion | 检查遍历预算耗尽 |
| Ray Hit Distance | 检查几何命中 |
| Direct Bounce | 单次反弹贡献 |
| Multi Bounce | 多次反弹贡献 |
| Bounce Cache Miss | 屏幕外命中点缓存缺失 |
| GI Variance | 指导自适应采样 |
| Patch ID / Normal Bin | 检查表面分配 |
| History Age | 检查历史滞后 |

当探针与 Atlas 都无有效数据时，[当前合成路径](../crates/engine-render/shaders/gi_ssr_composite.wgsl#L375) 仍会回退到完整天空 SH。应单独显示回退区域，区分缓存缺失和已修复的 BVH 遍历截断漏光。

## 八、结论

先在原有 BVH、Surfel Card、Clipmap 和 RenderGraph 上完成三组可独立验收的实验。

1. **方差引导时域采样**。复用本报告的四角度实验，对照方向敏感度、静态收敛与运动响应。
2. **SH À-Trous 重建**。检查中庭地面是否仍有棋盘状斑块，同时观察柱脚、帷幕和薄墙是否串光。
3. **Bounce Allocation**。统计屏幕外命中点缓存缺失率，比较开关前后的反弹贡献、缓存压力和耗时。

根据这些结果决定哪些近场表面需要迁移到 Patch 缓存。保留 World RC 的空间光照能力，并继续对体积、反射与跨平台性能做回归验证。
