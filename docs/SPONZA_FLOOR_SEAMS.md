# Sponza 地板缝黑块随视角移动的原因与验证

**结论**　相机移动时，可见簇列表会重新排列。渲染器用列表中的临时投影索引打破共面 Splat 的深度平局，导致同一地面位置在深色砖缝和浅色砖面之间切换。仅将大 Splat 路径中的判定依据换成源 Splat 索引，两帧对齐后的砖缝覆盖交并比就从 **47.3% 提高到 94.1%**。

这项改动解决了大部分游动现象。静止时仍能看到断续的黑块，原因是砖缝和砖面的 Splat 覆盖范围相互越界。两项问题需要分别验证。

> 验证范围为 Windows 桌面端、Intel New Sponza Pixel Showcase、Raw Splats 视图。源码位置按提交 `95ebe48` 标注。实验使用临时场景、资产副本和诊断程序，修复尚未写入引擎。

## 1. 黑色来自哪里

![离线复现的 Raw 视图，前景纵向砖缝上分布着断续黑块](sponza-floor-seams/raw.png)

原始 glTF 的一楼地板网格 `floor_1stfloor_01` 使用材质 `floor_01`。取世界坐标 X 约为 −6 m 的截面，其中一条缝的 Z 范围约为 0.4912 到 0.5370 m，宽约 4.6 cm。缝与砖面的顶点高度均接近 Y = 0，但两者映射到贴图的不同区域。缝的底色明显更暗。

为了确认黑色来源，实验在烘焙资产副本中按 Splat 中心 UV 区分颜色。地板纹理层中 U 的小数部分大于 0.94 的样本标为红色，其余标为绿色。红色区域与上图的黑块位置吻合，表明这些像素选中了砖缝的深色样本。该标记只适用于这份资产。

![同一相机位置的来源标记，红色为砖缝样本，绿色为砖面样本](sponza-floor-seams/seam-mask.png)

截图中的 [Raw 输出](../crates/engine-render/shaders/debug_resolve.wgsl#L176) 直接用 G-buffer 底色和透明度混合背景。截图的渲染图也显示 Hybrid AO、延迟光照和 GI/SSR 合成已被裁剪，因此这些阶段不能解释本次 Raw 视图中的黑块。

## 2. 为什么会随相机移动

1. [可见簇压缩](../crates/engine-render/shaders/cluster_cull.wgsl#L571) 把通过剔除的簇写入连续列表。相机移动后，排在前面的簇可能进入或离开视野，后续簇的槽位随之改变。
2. [簇投影](../crates/engine-render/shaders/project_splats_clustered.wgsl#L614) 用 `slot = c_slot * 256u + lid` 定位投影结果。同一批源数据中的 [源索引](../crates/engine-render/shaders/project_splats_clustered.wgsl#L668) 则由 `cluster.first_splat + lid` 确定。两者用途不同。
3. [深度编码](../crates/engine-render/shaders/common/splat_2dgs.wgsl#L72) 根据传入索引生成微小偏移，避免共面样本深度完全相等。[可见性片元着色器](../crates/engine-render/shaders/splat_vis_pass.wgsl#L481) 传入了 `proj_idx`。槽位改变后，两个重叠样本的深度先后顺序可能翻转。
4. [G-buffer 解析](../crates/engine-render/shaders/splat_gbuf_resolve.wgsl#L274) 根据胜出的 Splat 计算 UV 并采样底色。胜出者在砖面和砖缝间切换，就会看到黑块沿缝游动。

## 3. 对照实验

相机沿世界 Z 轴平移 30 cm，保持朝向和焦距不变。将第二帧按地平面映射回第一帧，比较同一地面区域中被标为砖缝的像素。交并比是两帧都显示缝色的像素数除以任一帧显示缝色的像素数，越高表示覆盖越稳定。

| 实验条件 | 砖缝覆盖交并比 | 观察 |
| --- | ---: | --- |
| GPU Radix，原始着色器 | 47.3% | 位置变化明显 |
| GPU Radix，关闭 LOD、Cluster Tree 和 HLOD | 47.3% | 两帧各自的标记与基线一致 |
| CPU Counting，关闭上述 LOD 选项 | 94.1% | 使用固定索引的对照路径明显更稳定 |
| GPU Radix，仅修改大 Splat 片元深度编码的索引 | **94.1%** | 单独替换索引即可复现稳定性提升 |

最后一组保持 GPU 投影、排序和场景参数不变，直接验证了索引对游动的影响。该指标衡量两帧间的稳定性，不能证明砖缝宽度或轮廓已经正确。结果仅覆盖这一组相机位置。

### 复现条件

- 复制 [Sponza 场景](../scenes/sponza_showcase.ron)，保留本地烘焙资产的有效引用。主相机使用 `Cam_Atrium_Hero`，不要只改编辑器相机。
- 主相机位置分别设为 `(-3.0, 2.4, 0.05)` 和 `(-3.0, 2.4, 0.35)`，旋转均为 `(-10.0, 90.0, 0.0)` 度。垂直视场角为 56°，近远裁剪面分别为 0.1 m、150 m。
- 设 `splat_scale = 1.0`，以 820 × 599、缩放 1 输出 Raw。原始资产用于肉眼观察，量化需要第 1 节所述的标记副本。
- 量化时取第一帧从第 380 行开始的像素（从 0 计数），限制世界坐标 |Z| < 1.95 m。按 Y = 0 平面重投影，取最近像素，使用 8 位颜色条件 R > 235 且 G < 20 提取红色标记。

## 4. 修复顺序与验收

### P0　稳定共面深度判定

[大 Splat 顶点着色器](../crates/engine-render/shaders/splat_vis_pass.wgsl#L331) 已将源索引放在 `ids_meta.w`。实验仅对 `fs_main` 做了以下改动。

```diff
 out.vis_id = proj_idx + 1u;
-out.hw_z = encode_vis_hw_z(exact_depth, cam.params.y, cam.params.z, proj_idx);
+out.hw_z = encode_vis_hw_z(exact_depth, cam.params.y, cam.params.z, in.ids_meta.w);
```

正式修复时，建议同步检查 [Fast Early-Z](../crates/engine-render/shaders/splat_vis_pass.wgsl#L177) 和 [大 Splat 顶点深度](../crates/engine-render/shaders/splat_vis_pass.wgsl#L299)，统一深度偏移所用的身份标识。保留 `proj_idx` 供可见性缓冲区寻址。若多个实例共享源数据，需另外验证重叠实例能否稳定区分。

回归测试应覆盖横移、旋转、往返移动，以及投影半径跨过 2.5 px 时的路径切换。另测同一相机返回原位后，砖缝像素是否恢复。快速路径、实例重叠和跨平台表现尚未单独验证。

### P1　减少静止画面中的砖缝外溢

在两条中央砖缝附近的抽样区域，将全局 `splat_scale` 从 1.0 降至 0.65 后，缝外被标红的像素从 1,094 降至 549，但场景其他位置出现了缺口。该实验说明覆盖半径影响外溢，直接缩小全场景的 Splat 会损失覆盖。

建议在 [网格转 Splat 的椭圆拟合](../crates/engine-assets/src/codecs/mesh_to_splats.rs#L1664) 中，沿窄条的短轴限制覆盖，沿长轴保留连续性。对共面且 UV 不连续的边界，检查两侧样本能否越过各自的有效区域。重新烘焙后，分别统计缝外误覆盖和缝内漏覆盖，并检查远景、斜视角及墙面有无新增孔洞。
