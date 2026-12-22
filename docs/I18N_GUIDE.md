# SplaX Engine UI 国际化与语言表开发规范 (I18N Guide)

> **适用范围**：`crates/engine-core/src/i18n.rs`、`crates/engine-ui/src/font.rs`、`crates/engine-editor/src/{i18n.rs,fonts.rs}`、`apps/studio/src/**`、`apps/harness/src/**` 以及 `assets/i18n/{zh_cn,en_us}/*.json`。  
> **定位**：面向引擎开发者与 Coding Agent 的权威 UI 本地化规范。**任何新增或修改 Studio / Harness 面板、工具名称、菜单项、属性字段、Actor 模板或提示文案的改动，必须严格遵循本规范并通过自动化 AST 门禁测试。**

---

## 1. 架构分层与核心设计原则

SplaX 采用 **L0 状态持久化与 L4 表驱动词表分离（方案 A）+ 语义化 Key + 源码内联英文措辞注释** 架构：

1. **L0 / L4 硬分层（发行版 Player 零编辑器词表依赖）**：
   - **L0 (`crates/engine-core/src/i18n.rs`)**：仅维护 `UiLanguage`（`ZhCn` 默认 / `EnUs`）、无锁单原子状态机（未初始化哨兵 `0xFF` + CAS 防止启动慢读覆盖手动切换）、纯 `std` 原子写 RON 持久化，以及单遍模板渲染器 `render_template()` / `extract_placeholders()`。不向 `engine-core` 引入 `serde_json` 或 `ron` 运行期依赖，不嵌入任何编辑器 JSON，避免改文案引发 40-crate 重编及三端 Player（含 WebGPU WASM）膨胀。
   - **L4 (`crates/engine-editor/src/i18n.rs`)**：通过 `include_str!` 在编译期嵌入 5 模块双语 JSON 至 `OnceLock<LocaleStore>`（内部 `HashMap` 实现热路径 $O(1)$、零堆分配返回 `&'static str`），并导出 `t()` / `tf()` / `t_dyn()`、语言切换控件、领域枚举与组件标题映射，以及基于 `syn 2` 的自动化 AST 门禁。
   - **独立工作台 (`apps/harness`) 解耦边界**：`splax-harness` 保持不依赖 `engine-editor`；接入 i18n 时直接依赖 `engine-core` 共享语言状态与 RON 持久化，并仅嵌入 `common.json` + `harness.json`（门禁强制校验 `apps/harness/src` 不得跨模块引用 `studio`/`panels`/`inspector` 键）。
   - **发行包说明**：三端 Player 二进制零编辑器词表依赖；若使用 `.splaxpak` 打包包含引擎根目录的工程，请通过打包排除规则过滤 `assets/i18n/**`。
2. **默认简体中文 + 运行时无重启切换**：
   - 默认语言为 `UiLanguage::ZhCn`（简体中文），支持运行时即时切换为 `UiLanguage::EnUs`（English），下一帧生效。
   - 持久化优先级：`SPLAX_LANG` 环境变量（支持 BCP-47/POSIX 如 `zh-Hans-CN`、`zh_CN.UTF-8`、`en-GB`）→ 用户级 `<user_config_dir>/splax/ui_preferences.ron` → 工程级 `<project_root>/.splax/ui_preferences.ron` → `UiLanguage::ZhCn`。
   - Studio 启动时在初始化字体前调用 `init_language_from_disk(vfs.project_root())`，切换工程时在 `project_panel::apply_project_actions` 中显式调用 `reload_language_from_disk(...)`。WASM、Android、iOS 端统一禁用磁盘偏好读写，安全回退默认语言。
3. **单遍模板插值防级联注入**：
   - `tf("semantic.key", &[("var", &val)]) -> String` 使用单遍 `{name}` 扫描器（`{{` → `{`，`}}` → `}`），替换结果中的花括号不会被二次展开。
   - 数值精度（`{:.2}`、`{:+.1}`）与 `Debug` 格式化必须在 Rust 调用点完成，JSON 语言表仅保留干净的 `{var}` 占位符。

---

## 2. 按模块拆分的 JSON 语言表布局与格式红线

路径：`assets/i18n/<lang>/<module>.json`（当前支持 `zh_cn` 与 `en_us`）。

| 模块文件 | 职责范围与前缀 | 对应 Rust 源码 |
| :--- | :--- | :--- |
| **`common.json`** | 跨 3+ 作用域复用的高频通用词（`common.*`）、语言选择器（`i18n.*`）、渲染/平台枚举标签（`enum.*`）、全部 49 个渲染调试视图与四分屏预设（`debug_view.*`，含 `chemistry_field`、`lod_level`、`hlod_clusters`）、全部 66 个注册 ECS 组件 + `transform` 标题（`component.<type_id>`） | `crates/engine-editor/src/i18n.rs` + 全工作区高频通用词 |
| **`studio.json`** | Studio 主外壳与启动闪屏（`studio.*`）、停靠标签页与工作区预设（`layout.*`）、菜单栏/工具栏/实验室/命令面板/快捷键（`menu.*`、`toolbar.*`、`lab.*`、`palette_cmd.*`、`shortcuts.*`）、工程设置（`project.*`）、对象列表与场景列表（`outliner.*`、`scene_list.*`）、Actor 放置目录与面板（`actor.*`、`place_actors.*`）、导入向导（`import.*`）、主壳状态栏与视口工具栏（`shell.*`、`viewport_tools.*`） | `apps/studio/src/{main,splash}.rs`、`layout.rs`、`menubar.rs`、`project_panel.rs`、`outliner.rs`、`scene_list/*.rs`、`actor_catalog.rs`、`place_actors.rs`、`import_dialog.rs`、`shell.rs`、`viewport_tools/*.rs` |
| **`panels.json`** | 独立编辑器功能面板、GM 控制台、角色 3C 面板与模块化 Gizmo：`graphics.*`、`world.*`、`style.*`、`env.*`、`post.*`、`render_debug.*`、`content.*`、`preview.*`、`audio.*`、`input.*`、`debug.*`、`timeline.*`、`sequencer.*`、`curve.*`、`profiler.*`、`gizmo.*`、`paint.*`、`terrain_tool.*`、`living_world.*`、`character_3c.*`、`gm.*` | `crates/engine-editor/src/*_panel.rs`、`character_3c_panel.rs`、`gm_console.rs`、`gizmos/*.rs`、`asset_preview/*.rs` 等 |
| **`inspector.json`** | 属性面板头部与分类（`inspector.header.*`、`inspector.cat.*`）、共享检视辅助（`inspector.shared.*`）与组件属性字段（`inspector.<component_type_id>.*`） | `crates/engine-editor/src/inspector/*.rs` |
| **`harness.json`** | 独立智能体工作台全部页面与工具集：`harness.app.*`、`harness.canvas.*`、`harness.monitor.*`、`harness.templates.*`、`harness.ipc.*`、`harness.tools.*`、`harness.scopes.*`、`harness.lookdev.*`、`harness.looks.*` | `apps/harness/src/{i18n,main,canvas_view,monitor_view,templates_view,ipc_bridge}.rs`、`apps/harness/src/tools/*.rs` |

> [!IMPORTANT]
> **JSON 文件格式与清洗硬红线**（由自动化门禁逐字节强制校验）：
> - **UTF-8 无 BOM**、**LF 换行**（`.gitattributes` 已配置 `assets/i18n/**/*.json text eol=lf`）、**2 空格缩进**、**末尾单个 LF**、**Key 严格 ASCII 字典序**、**禁止 `\u0026` / `\u0027` / `\u003e` 等 HTML Unicode 转义**。
> - **同文件与跨模块零重复 Key**（门禁使用拒绝重复键的自定义 `serde` Visitor 解析）。
> - **严格解耦黑名单**：`assets/i18n/**` 中严禁包含 `element_debug`、`physics_panel`、`engine-element`、`engine-physics` 相关词条（黑名单按完整键段与词边界匹配，不会误杀 `engine-physics-mpm`）。

---

## 3. 语义化 Key 命名规范

所有 Key 必须满足 `^[a-z0-9_]+(\.[a-z0-9_]+)+$`（至少两段小写 ASCII 蛇形分段 + 点号分层）：

```text
<domain>.<sub_scope>.<semantic_slug>
```

| 场景 | 规范格式 | 示例 |
| :--- | :--- | :--- |
| 通用复用词 | `common.<slug>` | `common.enabled`、`common.reset_all`、`common.cancel` |
| ECS 组件显示名 | `component.<canonical_type_id>` | `component.directional_light`、`component.transform` |
| Actor 放置模板 | `actor.<template_id>.label` / `.desc` | `actor.sdf_box.label`、`actor.water_ocean_fft.desc` |
| 组件属性字段 | `inspector.<component_type_id>.<slug>` | `inspector.water_body.splat_density` |
| Studio 标签页 / 工作区 | `layout.tab.<slug>` / `layout.workspace.<slug>` | `layout.tab.viewport`、`layout.workspace.ue5_default_level_edit` |
| 渲染/平台枚举 | `enum.<enum_name>.<variant_slug>` | `enum.gi_tier.tier_3_world_3d_rc` |
| 渲染调试视图 | `debug_view.{cat\|full\|short\|quad}.<slug>` | `debug_view.full.chemistry_field`、`debug_view.short.shadows` |
| Harness 工具卡 / 模板 | `harness.tools.<id>.{title\|subtitle}` / `harness.templates.desc.<id>` | `harness.tools.color_scopes.title` |

---

## 4. Rust 源码调用风格与强制英文注释规则

每一处静态 `t(...)` / `tf(...)` / `t_lang(...)` / `tf_lang(...)` 调用**必须在右括号 `)` 后紧跟非空 `/* English wording */` 块注释**（由 `syn 2` AST 门禁强校验）：

```rust
use crate::i18n::{t, tf};

// 1. 静态标签
if ui.button(t("menu.save_scene_ctrl_s") /* Save Scene (Ctrl+S) */).clicked() {
    // ...
}

// 2. 带参数模板（精度与 Debug 格式化在 Rust 调用点完成）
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

// 3. 强制稳定 egui::Id 的本地化窗口（切勿依赖动态标题作为 Id）
egui::Window::new(t("shortcuts.keyboard_shortcuts") /* Keyboard Shortcuts */)
    .id(egui::Id::new("splax_shortcuts_modal"))
    .open(open)
    .show(ctx, |ui| { /* ... */ });
```

**调用硬约束**：
- **禁止**对 `t`/`tf`/`t_lang`/`tf_lang` 做别名导入（如 `use crate::i18n::t as loc;`），防止绕过静态扫描。
- **禁止**对含 `{placeholder}` 的模板键调用 `t(...)`（必须用 `tf(...)` 并传入完全匹配的去重参数名）。
- **禁止**将动态变量传入 `t(...)`（动态查表请使用 `t_dyn(...)`，且不计作静态引用）。
- **禁止**在生产代码或宏内残留历史 `tr(...)` / `tr_owned(...)` / `tr_lang(...)`。

---

## 5. 标准中英文术语表 (Glossary)

| 英文原词 | 规范中文译名 | 备注 |
| :--- | :--- | :--- |
| Viewport | 视口 | — |
| Outliner | 对象列表 | 统一定稿，不再使用“世界大纲” |
| Details / Inspector | 属性 | 面板标题统一为“属性”，不再混用“细节面板” |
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
| Gaussian Splat / 3DGS | 高斯点云 / 3DGS | 保留 `3DGS`、`Splat` |
| Painterly Impasto | 绘画笔触（3DGS 原生） | 媒介：雕塑油画 / 厚涂浮雕 / 冷压水彩 / 日漫赛璐璐手绘 |
| Radiance Cascades (World RC) | 世界 3D 辐射级联 (World RC) | — |
| Chemistry Field | 化学场诊断（元素反应场） | 短标签：`化学场` |
| Exposure (EV100) / Tonemapper | 曝光 (EV100) / 色调映射 | 保留 `ACES`、`AgX`、`EV100`、`LUT` |
| Play / Pause / Step / Stop | 试玩 / 暂停 / 单步 / 停止 | — |

---

## 6. 严禁翻译红线（稳定 ASCII / 协议标识）

1. **`egui` 控件与持久化 ID**：`.id_salt(...)`、`egui::Id::new(...)`、`egui::Grid::new(...)`、`CollapsingHeader::id_salt(...)`、`egui::Window::id(...)`。
2. **ECS / Schema v1 / Serde 键名**：组件序列化 `type_id`（如 `"splat_asset"`、`"directional_light"`）、JSON/RON 字段名与枚举 tag、Prefab 路径。显示层别名映射仅限 `component_display_title`。
3. **跨层协议与自动化标识**：CLI 子命令与参数名、OpenRPC 2.0 方法名、MCP 工具名与资源 URI、CVar 名称、`style_preset` ID、资产协议 `res://` / `dyn://`、`coalesce_key`。
4. **原生语言名称**：语言切换器中的 `"简体中文 (默认)"` 与 `"English"` 始终保持原生写法。
5. **字体回退链顺序红线**：`crates/engine-editor/src/fonts.rs` 必须保持 `Proportional` 以 `smiley_sans` 为首选（次位为经 `engine_ui::is_valid_cjk_font_bytes` 校验的 `system_cjk_fallback`），`Monospace` 以 `Hack` 为首选、`smiley_sans` 为次选、`system_cjk_fallback` 紧随其后，并完整保留 `Ubuntu-Light` 与 Emoji 链。

---

## 7. 开发者与 AI Agent 标准操作流程 (SOP)

### 场景 A：新增面板 / 工具 / 组件 / 按钮文案（含 REQ-10 迁移）
1. 按第 2 节确定归属模块（`common` / `studio` / `panels` / `inspector` / `harness`）。
2. 在 `assets/i18n/zh_cn/<module>.json` 与 `assets/i18n/en_us/<module>.json` 中**同步写入相同 Key 与相同 `{placeholder}` 集合**，保持 2 空格缩进、字典序、LF 换行、无 `\u0026` 转义。
3. 在 Rust 中调用 `t("...") /* English */` 或 `tf("...", &[...]) /* English {var} */`（同一 PR 同交调用点与双语词条，确保零孤立键门禁立即通过）。
4. 运行本地验证：
   ```bash
   node --test tools/ci/pr-scope.test.mjs
   cargo test --locked --lib -p engine-core i18n -- --test-threads=1
   cargo test --locked --lib -p engine-ui font::tests -- --test-threads=1
   cargo test --locked --lib -p engine-editor i18n::tests -- --test-threads=1
   cargo test --locked --lib -p engine-editor fonts::tests -- --test-threads=1
   ```

### 场景 B：删除废弃 UI 或重命名 Key
- 同步更新/删除双语 JSON 对应条目与 Rust 调用点；否则零孤立键或零缺失键门禁会立即拦截。

### 场景 C：未来扩展第三语种（如 `ja_jp`）
1. 复制 `assets/i18n/en_us/` 为 `assets/i18n/ja_jp/` 并翻译 5 个 JSON 模块。
2. 在 `crates/engine-core/src/i18n.rs` 为 `UiLanguage` 新增枚举变体与 `parse_str` 映射；在 `crates/engine-editor/src/i18n.rs` 追加 `JA_JP_MODULE_SOURCES` 与 `LocaleStore` 字段。
3. 运行门禁自动校验全量键集与占位符 1:1 对齐。

---

## 8. 自动化质量门禁（PR CI 必过）

以下测试已接入 [tools/ci/pr-scope.mjs](../tools/ci/pr-scope.mjs) 与 [tools/ci/pr-tests.sh](../tools/ci/pr-tests.sh)：

1. **`engine-core::i18n::tests::*`**（`CORE=true` 全量运行）：默认语言、BCP-47 解析、单遍 `render_template`、占位符校验、RON 注释/单行/原子替换/部分失败容错、CAS 并发安全。
2. **`engine-ui::font::tests::cjk_font_validator_accepts_embedded_and_rejects_invalid_bytes`**（`EDITOR=true` `run_exact`）：验证内嵌字体通过且损坏/截断/越界 face 安全拒绝。
3. **`engine-editor::i18n::tests::i18n_embedded_json_tables_are_valid_symmetric_and_collision_free`**（`EDITOR=true` `run_exact`）：原始字节 LF/无 BOM/规范格式化、拒绝同文件重键、模块内 `zh_cn ↔ en_us` 键集与占位符 1:1 对称、跨模块唯一、黑名单拦截。
4. **`engine-editor::i18n::tests::i18n_locale_table_integrity_gate`**（`EDITOR=true` `run_exact`）：基于 `syn 2` AST 遍历全部 UI 源码，精确排除 `#[cfg(test)]`，拦截旧版 `tr*`（含宏内）、别名导入、缺失键、占位符失配、空/缺失 `/* English wording */` 注释、Harness 跨模块越权以及任意孤立键。
5. **`engine-editor::i18n::tests::i18n_integrity_scanner_catches_ast_and_edge_cases`**（`EDITOR=true` `run_exact`）：验证扫描器本身对中间测试块、UTF-8 中文、宏内调用、原始字符串、`tf` 嵌套 `t`、注释假参数、空注释与重复参数的边界鲁棒性。
6. **`engine-editor::i18n::tests::editor_i18n_defaults_to_zh_and_switches_live_across_core_tables`**（`EDITOR=true` `run_exact`）：遍历 `DebugView::ALL`（49 项含 `ChemistryField` / `LodLevel` / `HlodClusters`）与真实 66+1 ECS 组件注册表 + 5 处 Inspector 显示别名（缺失哨兵强校验）及实时语言切换。
7. **`engine-editor::fonts::tests::*`**（`EDITOR=true` `run_exact`）：验证 Smiley Sans / 系统 CJK 回退 / `Hack` / `Ubuntu-Light` / Emoji 链顺序以及缺失/损坏候选项可控降级。
