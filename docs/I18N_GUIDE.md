# SplaX Engine UI 国际化与语言表开发规范 (I18N Guide)

> **适用范围**：`crates/engine-core/src/i18n.rs`、`crates/engine-editor/src/**`、`apps/studio/src/**`、`apps/harness/src/**` 以及 `assets/i18n/{zh_cn,en_us}/*.json`。  
> **定位**：面向后续引擎开发者与 Coding Agent 的权威 UI 本地化规范。**任何新增或修改 Studio / Harness 面板、工具名称、菜单项、检查器字段、Actor 模板或提示文案的改动，必须严格遵循本规范并通过自动化门禁测试。**

---

## 1. 架构与核心设计原则

SplaX 采用**方案 A：语义化 Key + 按模块拆分的编译期嵌入 JSON 语言表 + 源码内联英文措辞注释**架构：

1. **单一真相来源（SSOT）**：所有面向用户的 UI 文案集中存放在 `assets/i18n/{zh_cn,en_us}/` 下的 5 个模块 JSON 文件中，**严格禁止**在 `.rs` 源码中编写内联双语分支（历史 `tr(zh, en)` / `tr_owned(...)` 已被彻底移除并纳入自动化门禁禁止项）。
2. **默认简体中文 + 运行时无重启切换**：
   - 默认语言为 `UiLanguage::ZhCn`（简体中文），可通过 Studio 的 `Project & Editor Settings`、`Graphics Settings`、`Edit → 界面语言`、菜单栏右侧快捷徽章 (`中文` / `EN`)、`Ctrl+P` 命令面板或 `splax-harness` 顶栏/设置页实时切换为 `UiLanguage::EnUs`（English），下一帧立即生效。
   - 用户偏好自动持久化至 `<user_config_dir>/splax/ui_preferences.ron`（Windows: `%LOCALAPPDATA%/splax/ui_preferences.ron`），并可选同步工程内 `.splax/ui_preferences.ron`；同时支持环境变量 `SPLAX_LANG=zh_cn|en_us` 临时覆盖。
3. **编译期嵌入（无热重载、零运行时磁盘依赖、100% WASM 兼容）**：
   - `crates/engine-core/src/i18n.rs` 通过 `include_str!` 在编译期将全部 5 模块 JSON 嵌入二进制，首次访问时一次性解析至 `OnceLock<LocaleStore>`。
   - `t("semantic.key") -> &'static str` 热路径**零堆分配、零文件 I/O、零 `unsafe`**，且满足 `engine-core`（L0）纯 Rust 架构红线（零 `wgpu` / `egui` / `mlua` / `ureq`）。
4. **单遍模板插值防级联注入**：
   - `tf("semantic.key", &[("var", &val)]) -> String` 使用单遍 `{name}` 扫描器（`{{` → `{`，`}}` → `}`），替换结果中的花括号不会被二次展开。
   - 数值精度（`{:.2}`、`{:+.1}`）与 `Debug` 格式化（`{:?}`）必须在 Rust 调用点完成，JSON 语言表只保留干净的 `{var}` 占位符。

---

## 2. 按模块拆分的 JSON 语言表布局

语言表存放路径：`assets/i18n/<lang>/<module>.json`（当前支持 `zh_cn` 与 `en_us`，所有 JSON 均按 Key 字典序排序、UTF-8 无 BOM、2 空格缩进）。

| 模块文件 | 职责范围与前缀 | 对应 Rust 源码 |
| :--- | :--- | :--- |
| **`common.json`** | 跨 3+ 作用域复用的高频通用词（`common.*`）、语言选择器（`i18n.*`）、渲染/平台枚举标签（`enum.*`）、46 个渲染调试视图与四分屏预设（`debug_view.*`）、全部 65 个已注册 ECS 组件标题（`component.<type_id>`） | `crates/engine-editor/src/i18n.rs` + 全工作区高频通用词 |
| **`studio.json`** | Studio 主外壳与窗口（`studio.*`）、停靠标签页与工作区布局预设（`layout.*`）、菜单栏/主工具栏/实验室/命令面板/快捷键弹窗（`menu.*`、`toolbar.*`、`lab.*`、`palette_cmd.*`、`shortcuts.*`）、工程设置（`project.*`）、世界大纲（`outliner.*`）、66 个 Actor 放置模板（`actor.*`）、资产导入向导（`import.*`）、主壳状态栏与交互（`shell.*`） | `apps/studio/src/main.rs`、`layout.rs`、`menubar.rs`、`project_panel.rs`、`outliner.rs`、`actor_catalog.rs`、`import_dialog.rs`、`shell.rs` |
| **`panels.json`** | 独立编辑器功能面板与视口工具：`graphics.*`、`world.*`、`style.*`、`env.*`、`post.*`、`render_debug.*`、`content.*`、`preview.*`、`audio.*`、`input.*`、`debug.*`、`timeline.*`、`sequencer.*`、`curve.*`、`profiler.*`、`gizmo.*`、`paint.*`、`terrain_tool.*`、`living_world.*` | `crates/engine-editor/src/{graphics_settings,world_settings,style,environment,post_process,render_debug,content_browser,audio,input,debug,timeline,sequencer,curve_ui,profile_canvas,gizmos,paint_tool,terrain_tools,living_world_tools}*.rs`、`asset_preview/*.rs` |
| **`inspector.json`** | 细节面板头部与 8 大分类（`inspector.header.*`、`inspector.cat.*`）、共享检视辅助（`inspector.shared.*`）以及 65 个组件检查器字段（严格按组件 `type_id` 分域：`inspector.<component_type_id>.*`） | `crates/engine-editor/src/inspector/mod.rs`、`crates/engine-editor/src/inspector/components_ui.rs` |
| **`harness.json`** | 独立智能体工作台全部页面与模块化专业工具集：`harness.app.*`、`harness.canvas.*`、`harness.monitor.*`、`harness.templates.*`、`harness.ipc.*`、`harness.tools.*`、`harness.scopes.*`、`harness.lookdev.*`、`harness.looks.*` | `apps/harness/src/*.rs`、`apps/harness/src/tools/*.rs` |

> [!IMPORTANT]
> **全局 Key 唯一约束**：5 个模块在运行期合并为单一索引表，**禁止跨模块出现重复 Key**。若一个短标签在 ≥3 个不同面板/组件中以完全相同的语义复用（如 `"Enabled"` / `"Reset"` / `"Radius"`），应优先复用 `common.json` 中的 `common.*` Key。

---

## 3. 语义化 Key 命名规范

所有 Key 必须使用 **小写 ASCII 蛇形分段 + 点号分层（`a-z0-9_` 与 `.`）**：

```text
<domain>.<sub_scope>.<semantic_slug>
```

### 结构化注册表的强制命名规则

| 场景 | 规范格式 | 示例 |
| :--- | :--- | :--- |
| 通用复用词 | `common.<slug>` | `common.enabled`、`common.reset_all`、`common.cancel` |
| ECS 组件显示名 | `component.<canonical_type_id>` | `component.directional_light`、`component.water_body` |
| Actor 放置模板 | `actor.<template_id>.label` / `actor.<template_id>.desc` | `actor.sdf_box.label`、`actor.water_ocean_fft.desc` |
| 组件检查器字段 | `inspector.<component_type_id>.<slug>` | `inspector.water_body.splat_density`、`inspector.cloth_sheet.wind_scale` |
| Studio 标签页 / 工作区 | `layout.tab.<slug>` / `layout.workspace.<slug>` | `layout.tab.viewport`、`layout.workspace.ue5_default_level_edit` |
| 渲染/平台枚举 | `enum.<enum_name>.<variant_slug>` | `enum.gi_tier.tier_3_world_3d_rc`、`enum.bloom_kernel.optical_airy_default` |
| 渲染调试视图 | `debug_view.{cat\|full\|short\|quad}.<slug>` | `debug_view.full.final_pixel_art`、`debug_view.short.shadows` |
| Harness 模块化工具卡 | `harness.tools.<tool_id>.{title\|subtitle}` | `harness.tools.color_scopes.title`、`harness.tools.cube_lut_io.subtitle` |
| Harness 工作流模板简介 | `harness.templates.desc.<template_id>` | `harness.templates.desc.modeling_strict` |

---

## 4. Rust 源码调用风格与强制英文注释规则

### 4.1 静态文案：`t("key") /* English wording */`

每处 `t(...)` / `tf(...)` / `t_lang(...)` / `tf_lang(...)` 调用**必须在右括号 `)` 后紧跟 `/* 英文措辞 */` 块注释**（该规则由自动化门禁测试强制校验）：

```rust
use crate::i18n::{t, tf};

// 1. 静态标签
if ui.button(t("menu.save_scene_ctrl_s") /* Save Scene   (Ctrl+S) */).clicked() {
    // ...
}

// 2. 强制稳定 egui::Id 的本地化窗口（切勿依赖动态标题作为 Id！）
egui::Window::new(t("shortcuts.keyboard_shortcuts") /* Keyboard Shortcuts */)
    .id(egui::Id::new("splax_shortcuts_modal"))
    .open(open)
    .show(ctx, |ui| { /* ... */ });

// 3. 双语关键词搜索（复用语言表英文条目，禁止手写重复英文表）
let en_title = t_lang(UiLanguage::EnUs, "layout.tab.viewport") /* Viewport */;
```

### 4.2 带参数模板：`tf("key", &[...]) /* English {var} */`

```rust
// 正确：精度与 Debug 格式化在 Rust 调用点完成，JSON 仅保留纯 {name} 占位符
ui.label(
    tf(
        "inspector.transform.world_x_y_z",
        &[
            ("x", &format!("{:.2}", wp.x)),
            ("y", &format!("{:.2}", wp.y)),
            ("z", &format!("{:.2}", wp.z)),
        ],
    ) /* World: ({x}, {y}, {z}) */,
);
```

对应的 JSON 条目（`inspector.json`）：
- `assets/i18n/zh_cn/inspector.json`：`"inspector.transform.world_x_y_z": "世界坐标: ({x}, {y}, {z})"`
- `assets/i18n/en_us/inspector.json`：`"inspector.transform.world_x_y_z": "World: ({x}, {y}, {z})"`

### 4.3 注释转义约定
- 若英文文案包含换行符，注释中写作单行 `\n`（如 `/* Line 1\nLine 2 */`）。
- 若英文文案包含 `/*` 或 `*/`，注释中写作 `/ *` 或 `* /` 防止提前闭合块注释。
- 避免将局部变量命名为 `t` 或 `tf` 导致遮蔽 `i18n::t` / `i18n::tf`；若确需同名，请显式调用 `crate::i18n::t(...)` 或重命名局部变量（如 `scrub_t`、`tier`、`ticket`）。

---

## 5. 标准中英文术语表 (Glossary)

新增或修改文案时请严格保持以下术语一致性：

| 英文原词 | 规范中文译名 | 备注 |
| :--- | :--- | :--- |
| Viewport | 视口 | — |
| Outliner | 世界大纲 | — |
| Details / Inspector | 细节面板 / 检查器 | 面板标题统一为“细节面板” |
| Place Actors | 放置对象 | — |
| Content Browser / Content Drawer | 内容浏览器 / 内容抽屉 | — |
| Asset Viewer | 资产查看器 | — |
| Output Log | 输出日志 | — |
| Profiler | 性能剖析 | — |
| Render Debugger | 渲染调试器 | — |
| Graphics Settings | 图形设置 | — |
| World Settings | 世界设置 | — |
| Environment & Lighting | 环境与光照 | — |
| Post Process | 后期处理 | — |
| Style & Palette | 风格与调色板 | — |
| Agent Harness | 智能体工作台 | 独立窗口 `splax-harness` |
| Sequencer / Anim Timeline | 关卡定序器 / 动画时间轴 | — |
| Audio Mixer / SoundBank | 音频混音器 / 音频库 (SoundBank) | — |
| Enhanced Input | 增强输入 | — |
| Gaussian Splat / 3DGS | 高斯点云 / 3DGS | 渲染专业缩写保留 `3DGS`、`Splat` |
| Procedural SDF / CSG | 程序化 SDF / CSG 布尔组合 | — |
| Painterly Impasto | 绘画笔触（3DGS 原生） | 媒介：雕塑油画 / 厚涂浮雕 / 冷压水彩 / 日漫赛璐璐手绘 |
| Radiance Cascades (World RC) | 世界 3D 辐射级联 (World RC) | — |
| Surfel VCT | 面元体素锥弹射 (Surfel VCT) | — |
| Exposure (EV100) / Tonemapper | 曝光 (EV100) / 色调映射 | 保留 `ACES`、`AgX`、`EV100`、`LUT` |
| Bloom / Halation | 泛光 / 胶片光晕 (Halation) | — |
| Roughness / Metallic / Albedo | 粗糙度 / 金属度 / 基础色（反照率） | — |
| Lookdev / AOV / DI Color Grading | 外观校准 (Lookdev) / AOV / 影视调色 (DI) | — |
| Rework Ticket / Verification Gate | 返工工单 / 校验门禁 | Harness 工作流术语 |
| Play / Pause / Step / Stop | 试玩 / 暂停 / 单步 / 停止 | — |

---

## 6. 严禁翻译红线（必须保持稳定 ASCII / 协议标识）

以下标识属于序列化、UI 持久化、脚本或跨进程协议边界，**绝对禁止翻译**：

1. **`egui` 控件与持久化 ID**：`.id_salt(...)`、`egui::Id::new(...)`、`egui::Grid::new(...)`、`CollapsingHeader::id_salt(...)`、以及 `egui::Window` 的显式 `.id(...)`（本地化窗口标题时必须同时绑定稳定 `.id(egui::Id::new("..."))`）。
2. **ECS / Schema v1 / Serde 键名**：组件 `type_id()`（如 `"directional_light"`）、JSON/RON 字段名与枚举 tag、Prefab 路径。
3. **跨层协议与自动化标识**：CLI 子命令与参数名、OpenRPC 2.0 方法名、MCP 工具名与资源 URI、CVar 名称（如 `r.style_preset`）、`style_preset` ID、资产协议 `res://` / `dyn://`、`coalesce_key` 撤销合并键。
4. **原生语言名称**：语言切换器中的 `"简体中文"` 与 `"English"` 始终保持原生写法，便于任意语言环境下用户识别切回。
5. **字体回退顺序红线**：`crates/engine-editor/src/fonts.rs` 必须保持 `Proportional[0] == "smiley_sans"` 与 `Monospace[0] == "Hack"`、`Monospace[1] == "smiley_sans"`，系统 CJK 字体仅作为回退追加在其后。

---

## 7. 开发者与 AI Agent 标准操作流程 (SOP)

### 场景 A：新增工具 / 面板 / 组件 / 按钮文案
1. **确定归属模块**：按第 2 节表格选择 `common.json` / `studio.json` / `panels.json` / `inspector.json` / `harness.json` 之一。
2. **同步写入双语 JSON**：在 `assets/i18n/zh_cn/<module>.json` 与 `assets/i18n/en_us/<module>.json` 中同时添加**完全一致的 Key**（及完全一致的 `{placeholder}` 集合），保持按 Key 字典序排列。
3. **在 Rust 中调用并附英文注释**：使用 `t("your.key") /* English wording */` 或 `tf("your.key", &[...]) /* English {var} */`。
4. **运行自动化门禁**：
   ```powershell
   cargo test -p engine-core -p engine-editor i18n -- --test-threads=1
   ```

### 场景 B：修改现有工具名称或文案
1. **仅改文案、不改语义**：直接修改 `assets/i18n/zh_cn/<module>.json` 与 `assets/i18n/en_us/<module>.json` 对应 Key 的值，并同步更新 Rust 调用点的 `/* English wording */` 注释。
2. **重命名工具 Key**：同步更新双语 JSON Key 与全部 Rust 引用点，运行门禁确认零缺失键、零孤立键。
3. **删除废弃 UI**：删除 Rust 调用点的同时，务必从双语 JSON 中删除不再使用的孤立 Key（否则门禁测试会立即拦截报错）。

### 场景 C：未来扩展第三种语言（如 `ja_jp`）
1. 复制 `assets/i18n/en_us/` 为 `assets/i18n/ja_jp/` 并翻译 5 个 JSON 模块。
2. 在 `crates/engine-core/src/i18n.rs` 中：为 `UiLanguage` 新增枚举变体、追加 `JA_JP_MODULE_SOURCES` 的 5 个 `include_str!`、扩展 `LocaleStore` 与 `raw_locale_module_sources`。
3. 无需修改任何面板业务代码，运行门禁即可自动校验全部 3,400+ 条目完整对齐。

---

## 8. 自动化质量门禁（CI / 本地必过）

以下两项自动化测试已内置于工作区测试套件中，每次改动后必须通过：

1. **`engine-core::i18n::tests::i18n_embedded_json_tables_are_valid_symmetric_and_collision_free`**
   - 校验全部 10 个编译期嵌入 JSON 文件语法合法、非空、无跨模块 Key 冲突。
   - 校验每个模块 `zh_cn` 与 `en_us` 的 Key 集合 **1:1 完全对称**。
   - 校验每条翻译的 `{placeholder}` 集合在 `zh_cn` 与 `en_us` 之间 **1:1 完全一致**，无非法或未闭合花括号。
2. **`engine-editor::i18n::tests::i18n_locale_table_integrity_gate`**
   - 校验磁盘 `assets/i18n/{zh_cn,en_us}/*.json` 与编译期嵌入内容完全一致。
   - 全量扫描 `crates/engine-editor/src`、`apps/studio/src`、`apps/harness/src`：
     - **零旧版内联调用**：禁止任何 `tr(` / `tr_owned(` / `tr_lang(` 残留。
     - **零缺失 Key**：每一处 `t(...)` / `tf(...)` / `t_lang(...)` / `tf_lang(...)` 的 Key 必须在双语表中同时存在。
     - **实参占位符强匹配**：每一处 `tf(...)` 传入的参数名集合必须与 JSON 模板中的 `{placeholder}` 集合完全一致。
     - **强制英文注释**：每一处调用点后必须紧跟 `/* English wording */` 块注释。
     - **零孤立 Key**：5 个 JSON 模块中的每一条 Key 都必须在源码中被实际引用。
