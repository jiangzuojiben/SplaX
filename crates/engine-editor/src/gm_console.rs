//! Runtime GM Command Console (`~` / Backquote toggle) with IDE-style code autocomplete
//! and Runtime 3D Gizmo overlays (`showGzimos` & `showElementGzimos`).

use crate::character_3c_panel::TeleportBookmarkDef;
use crate::element_debug_panel::{ElementDebugPanelState, draw_element_viewport_overlay};
use crate::gizmos::{GizmoSystem, Projector};
use crate::i18n::{UiLanguage, current_language, t, tf};
use crate::theme;
use egui::{Color32, FontId, Key, Pos2, Rect, RichText, Stroke, Vec2};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EffectiveActive, EntityId, GlobalTransform, PointLightComp, Transform};
use engine_element::{ElementType, entity_world_pos};
use engine_gameplay::{CharacterControllerComp, TriggerShape, TriggerVolumeComp};
use engine_runtime::host::EngineHost;
use glam::Vec3;
use std::collections::VecDeque;

const MAX_GM_LOG: usize = 48;
const MAX_GM_HISTORY: usize = 32;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GmLogKind {
    Command,
    Success,
    Info,
    Error,
}

#[derive(Clone, Debug)]
pub struct GmLogEntry {
    pub kind: GmLogKind,
    pub text: String,
}

#[derive(Copy, Clone, Debug)]
pub struct GmCommandSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub signature: &'static str,
    pub arg_completions: &'static [&'static str],
    pub desc_zh: &'static str,
    pub desc_en: &'static str,
}

pub const GM_COMMANDS: &[GmCommandSpec] = &[
    GmCommandSpec {
        name: "showGzimos",
        aliases: &["showGizmos", "gizmos"],
        signature: "[on|off|toggle|1|0]",
        arg_completions: &["on", "off", "toggle", "1", "0"],
        desc_zh: "打开/关闭运行态全部调试 Gizmo（角色胶囊、速度向量、相机死区/弹簧臂、触发器、灯光与元素）",
        desc_en: "Toggle all runtime 3D gizmos (KCC capsule, velocity, Cinemachine guides, triggers, lights, elements)",
    },
    GmCommandSpec {
        name: "showElementGzimos",
        aliases: &["showElementGizmos", "elementGizmos"],
        signature: "[on|off|toggle|1|0]",
        arg_completions: &["on", "off", "toggle", "1", "0"],
        desc_zh: "仅打开/关闭元素物件的元素类别 Gizmo（元素标签、固化/轻质/燃烧状态与风向箭头）",
        desc_en: "Toggle element-category gizmos only (element badges, traits, status & wind arrows on ElementalComp)",
    },
    GmCommandSpec {
        name: "showPhysicsGzimos",
        aliases: &["showPhysicsGizmos", "physicsGizmos", "physGizmos"],
        signature: "[on|off|toggle|1|0]",
        arg_completions: &["on", "off", "toggle", "1", "0"],
        desc_zh: "打开/关闭物理调试 Gizmo（活跃/休眠刚体线框、接触法线、关节、丝带、水流方向与3D风场矢量）",
        desc_en: "Toggle 3D physics debug gizmos (active/sleeping colliders, contact normals, joints, strands, flow & wind)",
    },
    GmCommandSpec {
        name: "spawnRigid",
        aliases: &["drop", "rigid"],
        signature: "<crate|rock|ball|ice>",
        arg_completions: &["crate", "rock", "ball", "ice"],
        desc_zh: "在角色前方空投一个动态物理刚体测试跌落、碰撞与翻滚",
        desc_en: "Spawn a live dynamic rigid body ahead of the character to test tumbling & collisions",
    },
    GmCommandSpec {
        name: "blast",
        aliases: &["explode"],
        signature: "[strength]",
        arg_completions: &["12", "18", "26"],
        desc_zh: "在角色前方引爆物理冲击波（震飞刚体、溅起水波、释放物理火星与风浪）",
        desc_en: "Trigger a radial physics blast ahead of the character (scatters solids, sparks & waves)",
    },
    GmCommandSpec {
        name: "setWind",
        aliases: &["wind"],
        signature: "<speed> [dx] [dz]",
        arg_completions: &["0", "3.5", "8.0", "14.0"],
        desc_zh: "实时调节空中3D物理风场风速与风向（观察丝带、风铃、草丛与火星飘移）",
        desc_en: "Adjust ambient 3D physical wind speed & direction live",
    },
    GmCommandSpec {
        name: "pourWater",
        aliases: &["water"],
        signature: "",
        arg_completions: &[],
        desc_zh: "在角色前方倾倒一汪实时自然流动水体（沿斜坡扩散、推动木箱并熄灭火源）",
        desc_en: "Pour natural flowing shallow water ahead of the character",
    },
    GmCommandSpec {
        name: "setElement",
        aliases: &["dip", "element"],
        signature: "<fire|water|ice|earth|wind|lightning|grass|clear>",
        arg_completions: &[
            "fire",
            "water",
            "ice",
            "earth",
            "wind",
            "lightning",
            "grass",
            "clear",
        ],
        desc_zh: "立即将指定元素蘸取到角色画笔并补满余额",
        desc_en: "Immediately load an element into the character's brush at full charge",
    },
    GmCommandSpec {
        name: "refillBrush",
        aliases: &["refill"],
        signature: "",
        arg_completions: &[],
        desc_zh: "立即补满角色画笔元素可用余额",
        desc_en: "Refill the character's elemental brush charge to 100%",
    },
    GmCommandSpec {
        name: "tpZone",
        aliases: &["tpBookmark", "bookmark", "zone"],
        signature: "<spawn|bookmark_key>",
        arg_completions: &["spawn"],
        desc_zh: "将角色传送至出生点或工程配置 (data/character_3c_presets.ron) 定义的场景书签",
        desc_en: "Teleport to spawn or any project bookmark in data/character_3c_presets.ron",
    },
    GmCommandSpec {
        name: "tp",
        aliases: &["teleport"],
        signature: "<x> <y> <z>",
        arg_completions: &["0 0.1 0"],
        desc_zh: "将角色瞬间传送到指定世界坐标 (x y z)",
        desc_en: "Teleport the active character to world coordinates (x y z)",
    },
    GmCommandSpec {
        name: "setSpeed",
        aliases: &["speed"],
        signature: "<m/s>",
        arg_completions: &["4.6", "6.0", "8.0", "10.0"],
        desc_zh: "实时修改角色行走基础速度（m/s）",
        desc_en: "Set character base walk speed (m/s) live",
    },
    GmCommandSpec {
        name: "setJump",
        aliases: &["jump"],
        signature: "<m/s>",
        arg_completions: &["8.5", "10.0", "12.0", "14.0"],
        desc_zh: "实时修改角色起跳初速度（m/s）",
        desc_en: "Set character jump launch speed (m/s) live",
    },
    GmCommandSpec {
        name: "setGravity",
        aliases: &["gravity"],
        signature: "<m/s²>",
        arg_completions: &["21.5", "15.0", "28.0"],
        desc_zh: "实时修改角色重力加速度（m/s²）",
        desc_en: "Set character gravity acceleration (m/s²) live",
    },
    GmCommandSpec {
        name: "timeScale",
        aliases: &["ts", "slowmo"],
        signature: "<0.1..4.0>",
        arg_completions: &["1.0", "0.5", "0.25", "2.0"],
        desc_zh: "调整运行态时间倍率（支持慢动作观察跳跃与高斯颗粒形态）",
        desc_en: "Adjust simulation time scale (e.g. 0.25 slow-mo to inspect splat projectiles)",
    },
    GmCommandSpec {
        name: "resetMetrics",
        aliases: &["clearMetrics"],
        signature: "",
        arg_completions: &[],
        desc_zh: "清空 3C 实测跳高、跳远与历史峰值移速记录",
        desc_en: "Reset measured jump height, jump span & peak speed telemetry",
    },
    GmCommandSpec {
        name: "reload",
        aliases: &["restart"],
        signature: "",
        arg_completions: &[],
        desc_zh: "重新进入运行态以重置当前测试场景",
        desc_en: "Restart Play mode to cleanly reset the current scene",
    },
    GmCommandSpec {
        name: "help",
        aliases: &["?"],
        signature: "",
        arg_completions: &[],
        desc_zh: "列出全部 GM 指令及当前 Gizmo 开关状态",
        desc_en: "List all available GM commands and active gizmo flags",
    },
    GmCommandSpec {
        name: "clear",
        aliases: &["cls"],
        signature: "",
        arg_completions: &[],
        desc_zh: "清空 GM 控制台输出记录",
        desc_en: "Clear the GM console output log",
    },
];

/// Persistent Runtime GM Console & Gizmo toggle state.
#[derive(Clone, Debug)]
pub struct GmConsoleState {
    pub open: bool,
    pub focus_input_next_frame: bool,
    pub input: String,
    /// Controlled by `showGzimos` (alias `showGizmos`): displays all runtime debug gizmos.
    pub show_all_gizmos: bool,
    /// Controlled by `showElementGzimos` (alias `showElementGizmos`): displays elemental-only category gizmos.
    pub show_element_gizmos: bool,
    /// Controlled by `showPhysicsGzimos` (alias `showPhysicsGizmos`): displays 3D physics debug gizmos.
    pub show_physics_gizmos: bool,
    pub selected_suggestion: usize,
    pub history: Vec<String>,
    pub history_cursor: Option<usize>,
    pub output: VecDeque<GmLogEntry>,
}

impl Default for GmConsoleState {
    fn default() -> Self {
        Self {
            open: false,
            focus_input_next_frame: false,
            input: String::new(),
            show_all_gizmos: false,
            show_element_gizmos: false,
            show_physics_gizmos: false,
            selected_suggestion: 0,
            history: Vec::new(),
            history_cursor: None,
            output: VecDeque::new(),
        }
    }
}

impl GmConsoleState {
    pub fn toggle(&mut self) {
        self.open = !self.open;
        if self.open {
            self.focus_input_next_frame = true;
            self.selected_suggestion = 0;
            self.history_cursor = None;
        }
    }

    pub fn close(&mut self) {
        self.open = false;
        self.focus_input_next_frame = false;
        self.history_cursor = None;
    }

    pub fn push_log(&mut self, kind: GmLogKind, text: impl Into<String>) {
        if self.output.len() >= MAX_GM_LOG {
            self.output.pop_front();
        }
        self.output.push_back(GmLogEntry {
            kind,
            text: text.into(),
        });
    }
}

/// Deferred host actions emitted when a GM command executes.
#[derive(Clone, Debug, Default)]
pub struct GmCommandActions {
    pub set_element: Option<ElementType>,
    pub refill_brush: bool,
    pub teleport_pos: Option<[f32; 3]>,
    pub set_speed: Option<f32>,
    pub set_jump: Option<f32>,
    pub set_gravity: Option<f32>,
    pub set_time_scale: Option<f32>,
    pub reset_metrics: bool,
    pub reload_play: bool,
    pub spawn_rigid: Option<String>,
    pub blast_strength: Option<f32>,
    pub set_wind: Option<(f32, Option<[f32; 3]>)>,
    pub pour_water: bool,
}

#[derive(Clone, Debug)]
pub struct GmSuggestion {
    /// Text inserted into the command line when accepted via `Tab` or click.
    pub insert_text: String,
    /// Primary identifier rendered in bold code style.
    pub display_name: String,
    /// Optional parameter signature hint.
    pub signature: String,
    /// Short localized description.
    pub description: String,
    /// Optional live ON/OFF toggle badge (`Some(true)` = ON, `Some(false)` = OFF).
    pub toggle_badge: Option<bool>,
    pub score: i32,
}

fn fuzzy_score(query_lower: &str, candidate: &str) -> Option<i32> {
    if query_lower.is_empty() {
        return Some(100);
    }
    let cand_lower = candidate.to_ascii_lowercase();
    if cand_lower == query_lower {
        return Some(1000);
    }
    if cand_lower.starts_with(query_lower) {
        return Some(800 - (cand_lower.len() as i32 - query_lower.len() as i32));
    }
    if let Some(pos) = cand_lower.find(query_lower) {
        return Some(550 - pos as i32 * 5);
    }
    // Subsequence / camelCase fuzzy match (e.g. "seg" -> "showElementGzimos", "sg" -> "showGzimos")
    let mut qi = query_lower.chars().peekable();
    let mut matched = 0i32;
    let mut bonus = 0i32;
    let mut prev_matched = false;
    for (idx, ch) in candidate.chars().enumerate() {
        if let Some(&qch) = qi.peek() {
            if ch.to_ascii_lowercase() == qch {
                qi.next();
                matched += 1;
                if prev_matched {
                    bonus += 15;
                }
                if idx == 0 || ch.is_uppercase() {
                    bonus += 24;
                }
                prev_matched = true;
            } else {
                prev_matched = false;
            }
        }
    }
    if qi.peek().is_none() {
        Some(250 + matched * 10 + bonus - candidate.len() as i32)
    } else {
        None
    }
}

fn find_command_spec(token: &str) -> Option<&'static GmCommandSpec> {
    let low = token.to_ascii_lowercase();
    GM_COMMANDS.iter().find(|c| {
        c.name.eq_ignore_ascii_case(&low)
            || c.aliases.iter().any(|a| a.eq_ignore_ascii_case(&low))
    })
}

/// Build IDE-like autocomplete suggestions for either command names or command arguments.
pub fn build_gm_suggestions(
    state: &GmConsoleState,
    raw_input: &str,
    bookmarks: &[TeleportBookmarkDef],
) -> Vec<GmSuggestion> {
    let is_zh = current_language() == UiLanguage::ZhCn;
    let trimmed_start = raw_input.trim_start();
    let has_trailing_space = raw_input.ends_with(' ');
    let tokens: Vec<&str> = trimmed_start.split_whitespace().collect();

    // Case 1: Completing argument for an already recognized command (e.g. `showGzimos o` or `setElement `)
    if !tokens.is_empty() && (tokens.len() >= 2 || has_trailing_space) {
        if let Some(spec) = find_command_spec(tokens[0]) {
            let arg_query = if has_trailing_space {
                ""
            } else {
                tokens[1]
            };
            let qlow = arg_query.to_ascii_lowercase();
            if spec.name == "tpZone" {
                let mut out = Vec::new();
                if let Some(sc) = fuzzy_score(&qlow, "spawn") {
                    out.push(GmSuggestion {
                        insert_text: format!("{} spawn", spec.name),
                        display_name: format!("{} spawn", spec.name),
                        signature: String::new(),
                        description: if is_zh {
                            "场景出生点"
                        } else {
                            "Scene Spawn Point"
                        }
                        .into(),
                        toggle_badge: None,
                        score: sc,
                    });
                }
                for bm in bookmarks {
                    let key_sc = fuzzy_score(&qlow, &bm.key);
                    let lbl_sc = fuzzy_score(&qlow, &bm.label).map(|s| s - 25);
                    if let Some(sc) = key_sc.into_iter().chain(lbl_sc).max() {
                        out.push(GmSuggestion {
                            insert_text: format!("{} {}", spec.name, bm.key),
                            display_name: format!("{} {}", spec.name, bm.key),
                            signature: format!("({:.1}, {:.1}, {:.1})", bm.pos[0], bm.pos[1], bm.pos[2]),
                            description: bm.label.clone(),
                            toggle_badge: None,
                            score: sc,
                        });
                    }
                }
                out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.display_name.cmp(&b.display_name)));
                return out;
            }
            if !spec.arg_completions.is_empty() {
                let mut out = Vec::new();
                for &arg in spec.arg_completions {
                    if let Some(sc) = fuzzy_score(&qlow, arg) {
                        out.push(GmSuggestion {
                            insert_text: format!("{} {}", spec.name, arg),
                            display_name: format!("{} {}", spec.name, arg),
                            signature: String::new(),
                            description: if is_zh { spec.desc_zh } else { spec.desc_en }.into(),
                            toggle_badge: None,
                            score: sc,
                        });
                    }
                }
                out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.display_name.cmp(&b.display_name)));
                return out;
            }
        }
    }

    // Case 2: Completing command name (prefix, substring, alias, or camelCase fuzzy match!)
    let cmd_query = tokens.first().copied().unwrap_or("");
    let qlow = cmd_query.to_ascii_lowercase();
    let mut out = Vec::new();
    for spec in GM_COMMANDS {
        let mut best_score = fuzzy_score(&qlow, spec.name);
        for &alias in spec.aliases {
            if let Some(sc) = fuzzy_score(&qlow, alias) {
                let adj = sc - 15;
                best_score = Some(best_score.map_or(adj, |cur| cur.max(adj)));
            }
        }
        if let Some(score) = best_score {
            let toggle_badge = match spec.name {
                "showGzimos" => Some(state.show_all_gizmos),
                "showElementGzimos" => Some(state.show_element_gizmos),
                "showPhysicsGzimos" => Some(state.show_physics_gizmos),
                _ => None,
            };
            let insert_text = if spec.arg_completions.is_empty() {
                spec.name.to_string()
            } else {
                format!("{} ", spec.name)
            };
            out.push(GmSuggestion {
                insert_text,
                display_name: spec.name.to_string(),
                signature: spec.signature.to_string(),
                description: if is_zh { spec.desc_zh } else { spec.desc_en }.into(),
                toggle_badge,
                score,
            });
        }
    }
    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.display_name.cmp(&b.display_name)));
    out
}

fn parse_bool_toggle(arg: Option<&str>, current: bool) -> Result<bool, String> {
    match arg.map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("toggle") | Some("t") => Ok(!current),
        Some("1") | Some("on") | Some("true") | Some("yes") | Some("open") | Some("开") => {
            Ok(true)
        }
        Some("0") | Some("off") | Some("false") | Some("no") | Some("close") | Some("关") => {
            Ok(false)
        }
        Some(other) => Err(format!("Invalid flag '{other}' (use on / off / 1 / 0 / toggle)")),
    }
}

/// Execute a GM console command line, mutating `GmConsoleState` and emitting `GmCommandActions`.
pub fn execute_gm_command(
    state: &mut GmConsoleState,
    raw_line: &str,
    bookmarks: &[TeleportBookmarkDef],
    spawn_pos: [f32; 3],
    actions: &mut GmCommandActions,
) {
    let line = raw_line.trim();
    if line.is_empty() {
        return;
    }

    if state.history.last().map(|s| s.as_str()) != Some(line) {
        state.history.push(line.to_string());
        if state.history.len() > MAX_GM_HISTORY {
            state.history.remove(0);
        }
    }
    state.history_cursor = None;
    state.push_log(GmLogKind::Command, format!("> {line}"));

    let tokens: Vec<&str> = line.split_whitespace().collect();
    let cmd_raw = tokens[0];
    let args = &tokens[1..];

    // If user typed an unambiguous prefix without spaces, smartly resolve via top suggestion!
    let resolved_spec = find_command_spec(cmd_raw).or_else(|| {
        if args.is_empty() {
            let sugg = build_gm_suggestions(state, cmd_raw, bookmarks);
            sugg.first().and_then(|s| find_command_spec(&s.display_name))
        } else {
            None
        }
    });

    let Some(spec) = resolved_spec else {
        state.push_log(
            GmLogKind::Error,
            tf("gm.err.unknown_cmd", &[("cmd", &cmd_raw)]) /* Unknown GM command '{cmd}'. Type 'help' to see available commands. */,
        );
        return;
    };

    let is_zh = current_language() == UiLanguage::ZhCn;

    match spec.name {
        "showGzimos" => match parse_bool_toggle(args.first().copied(), state.show_all_gizmos) {
            Ok(next) => {
                state.show_all_gizmos = next;
                let st = if next { "ON" } else { "OFF" };
                state.push_log(
                    GmLogKind::Success,
                    if is_zh {
                        format!("showGzimos -> {st}（全部运行态调试 Gizmo 已{}）", if next { "开启" } else { "关闭" })
                    } else {
                        format!("showGzimos -> {st} (All runtime debug gizmos {})", if next { "ENABLED" } else { "DISABLED" })
                    },
                );
            }
            Err(e) => state.push_log(GmLogKind::Error, e),
        },
        "showElementGzimos" => {
            match parse_bool_toggle(args.first().copied(), state.show_element_gizmos) {
                Ok(next) => {
                    state.show_element_gizmos = next;
                    let st = if next { "ON" } else { "OFF" };
                    state.push_log(
                        GmLogKind::Success,
                        if is_zh {
                            format!("showElementGzimos -> {st}（元素类别专用 Gizmo 已{}）", if next { "开启" } else { "关闭" })
                        } else {
                            format!("showElementGzimos -> {st} (Element-category gizmos {})", if next { "ENABLED" } else { "DISABLED" })
                        },
                    );
                }
                Err(e) => state.push_log(GmLogKind::Error, e),
            }
        }
        "showPhysicsGzimos" => {
            match parse_bool_toggle(args.first().copied(), state.show_physics_gizmos) {
                Ok(next) => {
                    state.show_physics_gizmos = next;
                    let st = if next { "ON" } else { "OFF" };
                    state.push_log(
                        GmLogKind::Success,
                        if is_zh {
                            format!("showPhysicsGzimos -> {st}（物理碰撞体/水流/风场 Gizmo 已{}）", if next { "开启" } else { "关闭" })
                        } else {
                            format!("showPhysicsGzimos -> {st} (Physics 3D gizmos {})", if next { "ENABLED" } else { "DISABLED" })
                        },
                    );
                }
                Err(e) => state.push_log(GmLogKind::Error, e),
            }
        }
        "spawnRigid" => {
            let kind = args.first().copied().unwrap_or("crate");
            actions.spawn_rigid = Some(kind.to_string());
            state.push_log(
                GmLogKind::Success,
                if is_zh {
                    format!("已空投动态物理刚体 [{kind}]")
                } else {
                    format!("Spawned dynamic rigid body [{kind}]")
                },
            );
        }
        "blast" => {
            let power = args
                .first()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(16.0)
                .clamp(2.0, 40.0);
            actions.blast_strength = Some(power);
            state.push_log(
                GmLogKind::Success,
                if is_zh {
                    format!("已触发物理冲击波 (强度 {power:.1})")
                } else {
                    format!("Triggered radial physics blast (power {power:.1})")
                },
            );
        }
        "setWind" => {
            let Some(Ok(spd)) = args.first().map(|s| s.parse::<f32>()) else {
                state.push_log(GmLogKind::Error, "Usage: setWind <speed> [dx] [dz]");
                return;
            };
            let dir_opt = if args.len() >= 3 {
                match (args[1].parse::<f32>(), args[2].parse::<f32>()) {
                    (Ok(dx), Ok(dz)) => Some([dx, 0.0, dz]),
                    _ => None,
                }
            } else {
                None
            };
            actions.set_wind = Some((spd.clamp(0.0, 28.0), dir_opt));
            state.push_log(
                GmLogKind::Success,
                if is_zh {
                    format!("3D 物理风场风速 -> {:.1} m/s", spd.clamp(0.0, 28.0))
                } else {
                    format!("Ambient 3D Wind speed -> {:.1} m/s", spd.clamp(0.0, 28.0))
                },
            );
        }
        "pourWater" => {
            actions.pour_water = true;
            state.push_log(
                GmLogKind::Success,
                if is_zh {
                    "已向前方倾倒实时自然流动水体"
                } else {
                    "Poured flowing shallow water ahead"
                },
            );
        }
        "setElement" => {
            let Some(arg) = args.first().copied() else {
                state.push_log(
                    GmLogKind::Error,
                    "Usage: setElement <fire|water|ice|earth|wind|lightning|grass|clear>",
                );
                return;
            };
            let elem = if arg.eq_ignore_ascii_case("clear") || arg.eq_ignore_ascii_case("none") {
                Some(ElementType::Default)
            } else {
                ElementType::parse(arg)
            };
            if let Some(e) = elem {
                actions.set_element = Some(e);
                let lbl = if is_zh { e.label_zh() } else { e.label_en() };
                state.push_log(
                    GmLogKind::Success,
                    if is_zh {
                        format!("画笔元素已设为【{lbl}】并补满余额")
                    } else {
                        format!("Brush element set to [{lbl}] (100% charge)")
                    },
                );
            } else {
                state.push_log(
                    GmLogKind::Error,
                    format!("Unknown element '{arg}' (fire/water/ice/earth/wind/lightning/grass/clear)"),
                );
            }
        }
        "refillBrush" => {
            actions.refill_brush = true;
            state.push_log(
                GmLogKind::Success,
                if is_zh {
                    "画笔元素余额已补满 (100%)"
                } else {
                    "Brush charge refilled (100%)"
                },
            );
        }
        "tpZone" => {
            let Some(z) = args.first().copied() else {
                let mut keys: Vec<&str> = vec!["spawn"];
                keys.extend(bookmarks.iter().map(|b| b.key.as_str()));
                state.push_log(
                    GmLogKind::Error,
                    format!("Usage: tpZone <{}>", keys.join("|")),
                );
                return;
            };
            if z.eq_ignore_ascii_case("spawn") || z == "0" {
                actions.teleport_pos = Some(spawn_pos);
                state.push_log(
                    GmLogKind::Success,
                    format!(
                        "Teleported -> spawn ({:.1}, {:.1}, {:.1})",
                        spawn_pos[0], spawn_pos[1], spawn_pos[2]
                    ),
                );
                return;
            }
            let matched = bookmarks
                .iter()
                .find(|b| b.key.eq_ignore_ascii_case(z))
                .or_else(|| {
                    z.parse::<usize>()
                        .ok()
                        .and_then(|idx| idx.checked_sub(1))
                        .and_then(|i| bookmarks.get(i))
                });
            if let Some(bm) = matched {
                actions.teleport_pos = Some(bm.pos);
                state.push_log(
                    GmLogKind::Success,
                    format!(
                        "Teleported -> [{}] {} ({:.1}, {:.1}, {:.1})",
                        bm.key, bm.label, bm.pos[0], bm.pos[1], bm.pos[2]
                    ),
                );
            } else {
                let mut keys: Vec<&str> = vec!["spawn"];
                keys.extend(bookmarks.iter().map(|b| b.key.as_str()));
                state.push_log(
                    GmLogKind::Error,
                    format!("Unknown bookmark '{z}' (available: {})", keys.join(", ")),
                );
            }
        }
        "tp" => {
            if args.len() < 3 {
                state.push_log(GmLogKind::Error, "Usage: tp <x> <y> <z>");
                return;
            }
            match (
                args[0].parse::<f32>(),
                args[1].parse::<f32>(),
                args[2].parse::<f32>(),
            ) {
                (Ok(x), Ok(y), Ok(z)) if x.is_finite() && y.is_finite() && z.is_finite() => {
                    actions.teleport_pos = Some([x, y, z]);
                    state.push_log(
                        GmLogKind::Success,
                        format!("Teleported -> ({x:.2}, {y:.2}, {z:.2})"),
                    );
                }
                _ => state.push_log(GmLogKind::Error, "Invalid coordinates (expected 3 numbers)"),
            }
        }
        "setSpeed" => {
            if let Some(Ok(v)) = args.first().map(|s| s.parse::<f32>()) {
                let v = v.clamp(0.5, 30.0);
                actions.set_speed = Some(v);
                state.push_log(GmLogKind::Success, format!("Character walk speed -> {v:.2} m/s"));
            } else {
                state.push_log(GmLogKind::Error, "Usage: setSpeed <number>");
            }
        }
        "setJump" => {
            if let Some(Ok(v)) = args.first().map(|s| s.parse::<f32>()) {
                let v = v.clamp(0.0, 35.0);
                actions.set_jump = Some(v);
                state.push_log(GmLogKind::Success, format!("Character jump speed -> {v:.2} m/s"));
            } else {
                state.push_log(GmLogKind::Error, "Usage: setJump <number>");
            }
        }
        "setGravity" => {
            if let Some(Ok(v)) = args.first().map(|s| s.parse::<f32>()) {
                let v = v.clamp(1.0, 80.0);
                actions.set_gravity = Some(v);
                state.push_log(GmLogKind::Success, format!("Character gravity -> {v:.2} m/s²"));
            } else {
                state.push_log(GmLogKind::Error, "Usage: setGravity <number>");
            }
        }
        "timeScale" => {
            if let Some(Ok(v)) = args.first().map(|s| s.parse::<f32>()) {
                let v = v.clamp(0.05, 4.0);
                actions.set_time_scale = Some(v);
                state.push_log(GmLogKind::Success, format!("time.scale -> {v:.2}x"));
            } else {
                state.push_log(GmLogKind::Error, "Usage: timeScale <0.05..4.0>");
            }
        }
        "resetMetrics" => {
            actions.reset_metrics = true;
            state.push_log(
                GmLogKind::Success,
                if is_zh {
                    "已清空 3C 实测跳高/跳远/峰值移速数据"
                } else {
                    "3C jump/speed metrics cleared"
                },
            );
        }
        "reload" => {
            actions.reload_play = true;
            state.push_log(
                GmLogKind::Success,
                if is_zh {
                    "正在重新加载运行态场景..."
                } else {
                    "Reloading Play scene..."
                },
            );
        }
        "clear" => {
            state.output.clear();
        }
        "help" => {
            state.push_log(
                GmLogKind::Info,
                format!(
                    "Gizmos: showGzimos={} | showElementGzimos={}",
                    if state.show_all_gizmos { "ON" } else { "OFF" },
                    if state.show_element_gizmos { "ON" } else { "OFF" }
                ),
            );
            for c in GM_COMMANDS {
                let desc = if is_zh { c.desc_zh } else { c.desc_en };
                state.push_log(GmLogKind::Info, format!("  {} {}  — {}", c.name, c.signature, desc));
            }
        }
        _ => {}
    }
}

/// Draw the sleek drop-down Runtime GM Console overlay (`~` toggle) with IDE-style autocomplete.
pub fn draw_gm_console_overlay(
    ctx: &egui::Context,
    anchor_rect: Rect,
    state: &mut GmConsoleState,
    bookmarks: &[TeleportBookmarkDef],
    spawn_pos: [f32; 3],
    actions: &mut GmCommandActions,
) {
    if !state.open {
        return;
    }

    let suggestions = build_gm_suggestions(state, &state.input, bookmarks);
    if !suggestions.is_empty() {
        state.selected_suggestion = state.selected_suggestion.min(suggestions.len() - 1);
    } else {
        state.selected_suggestion = 0;
    }

    // Intercept Tab / Up / Down / Escape BEFORE TextEdit consumes them so IDE completion feels effortless!
    let mut tab_pressed = false;
    let mut enter_pressed = false;
    let mut up_pressed = false;
    let mut down_pressed = false;
    let mut esc_pressed = false;
    ctx.input_mut(|i| {
        if i.consume_key(egui::Modifiers::NONE, Key::Tab) {
            tab_pressed = true;
        }
        if i.consume_key(egui::Modifiers::NONE, Key::Escape) {
            esc_pressed = true;
        }
        if i.consume_key(egui::Modifiers::NONE, Key::ArrowDown) {
            down_pressed = true;
        }
        if i.consume_key(egui::Modifiers::NONE, Key::ArrowUp) {
            up_pressed = true;
        }
        if i.consume_key(egui::Modifiers::NONE, Key::Enter) {
            enter_pressed = true;
        }
    });

    if esc_pressed {
        state.close();
        return;
    }

    if down_pressed && !suggestions.is_empty() {
        state.selected_suggestion = (state.selected_suggestion + 1) % suggestions.len();
    }
    if up_pressed && !suggestions.is_empty() {
        if state.selected_suggestion == 0 {
            state.selected_suggestion = suggestions.len() - 1;
        } else {
            state.selected_suggestion -= 1;
        }
    }
    if tab_pressed {
        if let Some(s) = suggestions.get(state.selected_suggestion) {
            state.input = s.insert_text.clone();
            state.selected_suggestion = 0;
            state.focus_input_next_frame = true;
        }
    }
    if enter_pressed {
        let cmd_to_run = state.input.clone();
        if !cmd_to_run.trim().is_empty() {
            execute_gm_command(state, &cmd_to_run, bookmarks, spawn_pos, actions);
            state.input.clear();
            state.selected_suggestion = 0;
            state.focus_input_next_frame = true;
        } else if let Some(s) = suggestions.get(state.selected_suggestion) {
            let line = s.insert_text.trim().to_string();
            execute_gm_command(state, &line, bookmarks, spawn_pos, actions);
            state.input.clear();
            state.selected_suggestion = 0;
            state.focus_input_next_frame = true;
        }
    }

    let panel_w = (anchor_rect.width() - 32.0).clamp(420.0, 760.0);
    let pos = Pos2::new(
        anchor_rect.center().x - panel_w * 0.5,
        anchor_rect.min.y + 12.0,
    );

    egui::Area::new(egui::Id::new("splax_runtime_gm_console_area"))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            egui::Frame::window(ui.style())
                .fill(Color32::from_rgba_unmultiplied(13, 17, 25, 242))
                .stroke(Stroke::new(1.5_f32, theme::ACCENT_BLUE))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(panel_w);

                    // ── Header Bar with Quick Gizmo Status Pills ──
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(t("gm.title") /* GM Command Console (~) */)
                                .strong()
                                .size(12.5)
                                .color(theme::ACCENT_BLUE),
                        );
                        ui.separator();

                        // Interactive quick-toggle pills for showGzimos & showElementGzimos!
                        let all_col = if state.show_all_gizmos {
                            theme::PLAY_GREEN
                        } else {
                            theme::TEXT_MUTED
                        };
                        if ui
                            .small_button(
                                RichText::new(format!(
                                    "showGzimos: {}",
                                    if state.show_all_gizmos { "ON" } else { "OFF" }
                                ))
                                .monospace()
                                .color(all_col),
                            )
                            .clicked()
                        {
                            execute_gm_command(state, "showGzimos toggle", bookmarks, spawn_pos, actions);
                        }

                        let elem_col = if state.show_element_gizmos {
                            Color32::from_rgb(255, 198, 88)
                        } else {
                            theme::TEXT_MUTED
                        };
                        if ui
                            .small_button(
                                RichText::new(format!(
                                    "showElementGzimos: {}",
                                    if state.show_element_gizmos { "ON" } else { "OFF" }
                                ))
                                .monospace()
                                .color(elem_col),
                            )
                            .clicked()
                        {
                            execute_gm_command(state, "showElementGzimos toggle", bookmarks, spawn_pos, actions);
                        }

                        let phys_col = if state.show_physics_gizmos {
                            Color32::from_rgb(92, 236, 186)
                        } else {
                            theme::TEXT_MUTED
                        };
                        if ui
                            .small_button(
                                RichText::new(format!(
                                    "showPhysicsGzimos: {}",
                                    if state.show_physics_gizmos { "ON" } else { "OFF" }
                                ))
                                .monospace()
                                .color(phys_col),
                            )
                            .clicked()
                        {
                            execute_gm_command(state, "showPhysicsGzimos toggle", bookmarks, spawn_pos, actions);
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() {
                                state.close();
                            }
                            ui.label(
                                RichText::new(t("gm.shortcuts_hint") /* Tab Complete · ↑↓ Select · Enter Run · ~/Esc Close */)
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                    });

                    ui.add_space(6.0);

                    // ── Command Input Line ──
                    let input_id = egui::Id::new("splax_gm_console_input_box");
                    let resp = ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("GM >")
                                .font(FontId::monospace(14.0))
                                .strong()
                                .color(theme::PLAY_GREEN),
                        );
                        let te = egui::TextEdit::singleline(&mut state.input)
                            .id(input_id)
                            .desired_width(panel_w - 110.0)
                            .font(FontId::monospace(14.0))
                            .hint_text(t("gm.input_hint") /* Type command (e.g. showGzimos, showElementGzimos, setElement fire)... */)
                            .lock_focus(true);
                        let r = ui.add(te);
                        if ui
                            .button(RichText::new(t("gm.run_btn") /* Run */).strong())
                            .clicked()
                        {
                            let line = state.input.clone();
                            execute_gm_command(state, &line, bookmarks, spawn_pos, actions);
                            state.input.clear();
                            state.selected_suggestion = 0;
                            state.focus_input_next_frame = true;
                        }
                        r
                    }).inner;

                    if resp.changed() {
                        // Strip stray backquote/tilde if OS/IME injected one into the text box
                        if state.input.contains('`') || state.input.contains('~') {
                            state.input.retain(|c| c != '`' && c != '~');
                        }
                        state.selected_suggestion = 0;
                    }
                    if state.focus_input_next_frame {
                        resp.request_focus();
                        // Move text cursor to end after Tab autocomplete!
                        if let Some(mut ts) = egui::TextEdit::load_state(ctx, input_id) {
                            let ccursor = egui::text::CCursor::new(state.input.chars().count());
                            ts.cursor.set_char_range(Some(egui::text::CCursorRange::one(ccursor)));
                            ts.store(ctx, input_id);
                        }
                        state.focus_input_next_frame = false;
                    }

                    // ── IDE-Style Code Autocomplete Dropdown ──
                    if !suggestions.is_empty() {
                        ui.add_space(4.0);
                        egui::Frame::NONE
                            .fill(Color32::from_rgb(18, 23, 34))
                            .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                            .corner_radius(4.0)
                            .inner_margin(egui::Margin::same(4))
                            .show(ui, |ui| {
                                let max_show = suggestions.len().min(7);
                                let mut clicked_insert: Option<String> = None;
                                for (idx, s) in suggestions.iter().take(max_show).enumerate() {
                                    let selected = idx == state.selected_suggestion;
                                    let row_bg = if selected {
                                        Color32::from_rgba_unmultiplied(45, 127, 249, 75)
                                    } else {
                                        Color32::TRANSPARENT
                                    };
                                    let row_resp = egui::Frame::NONE
                                        .fill(row_bg)
                                        .corner_radius(3.0)
                                        .inner_margin(egui::Margin::symmetric(6, 3))
                                        .show(ui, |ui| {
                                            ui.set_width(panel_w - 30.0);
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    RichText::new(&s.display_name)
                                                        .font(FontId::monospace(13.0))
                                                        .strong()
                                                        .color(if selected {
                                                            Color32::WHITE
                                                        } else {
                                                            Color32::from_rgb(132, 212, 255)
                                                        }),
                                                );
                                                if !s.signature.is_empty() {
                                                    ui.label(
                                                        RichText::new(&s.signature)
                                                            .font(FontId::monospace(11.5))
                                                            .color(Color32::from_rgb(156, 174, 206)),
                                                    );
                                                }
                                                if let Some(is_on) = s.toggle_badge {
                                                    ui.label(
                                                        RichText::new(if is_on { "[ON]" } else { "[OFF]" })
                                                            .font(FontId::monospace(11.0))
                                                            .strong()
                                                            .color(if is_on {
                                                                theme::PLAY_GREEN
                                                            } else {
                                                                theme::TEXT_MUTED
                                                            }),
                                                    );
                                                }
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        ui.label(
                                                            RichText::new(&s.description)
                                                                .size(11.0)
                                                                .color(theme::TEXT_SECONDARY),
                                                        );
                                                    },
                                                );
                                            });
                                        })
                                        .response
                                        .interact(egui::Sense::click());
                                    if row_resp.hovered() {
                                        state.selected_suggestion = idx;
                                    }
                                    if row_resp.clicked() {
                                        clicked_insert = Some(s.insert_text.clone());
                                    }
                                }
                                if let Some(ins) = clicked_insert {
                                    // If suggestion has no trailing space (full command or argument), execute directly!
                                    if !ins.ends_with(' ') {
                                        execute_gm_command(state, &ins, bookmarks, spawn_pos, actions);
                                        state.input.clear();
                                    } else {
                                        state.input = ins;
                                    }
                                    state.selected_suggestion = 0;
                                    state.focus_input_next_frame = true;
                                }
                            });
                    }

                    // ── Output Log Scroll Area ──
                    if !state.output.is_empty() {
                        ui.add_space(6.0);
                        ui.separator();
                        egui::ScrollArea::vertical()
                            .max_height(135.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for entry in &state.output {
                                    let col = match entry.kind {
                                        GmLogKind::Command => Color32::from_rgb(160, 212, 255),
                                        GmLogKind::Success => theme::PLAY_GREEN,
                                        GmLogKind::Info => theme::TEXT_SECONDARY,
                                        GmLogKind::Error => theme::ERROR_RED,
                                    };
                                    ui.label(
                                        RichText::new(&entry.text)
                                            .font(FontId::monospace(11.5))
                                            .color(col),
                                    );
                                }
                            });
                    }
                });
        });
}

/// Draw runtime GM 3D Gizmos directly over the `RunTime` Game View:
/// - `showGzimos`: All debug gizmos (KCC Capsule + velocity, World Axes, Trigger Volumes, Point Lights,
///   Cinemachine Guides, DebugDrawQueue, AND Elemental Category Gizmos).
/// - `showElementGzimos`: ONLY Elemental Entity Category Gizmos (`ElementalComp` badges + Wind arrows).
pub fn draw_runtime_gm_gizmos(
    ui: &mut egui::Ui,
    display_rect: Rect,
    host: &EngineHost,
    camera: &OrbitCamera,
    gizmos: &GizmoSystem,
    gm: &GmConsoleState,
    selected_entity: Option<EntityId>,
) {
    if !display_rect.is_positive() {
        return;
    }
    let show_all = gm.show_all_gizmos;
    let show_elem = gm.show_element_gizmos;
    if !show_all && !show_elem {
        return;
    }

    let virt_size = host.renderer.virtual_size();
    let world = host.active_world();
    let painter = ui.painter_at(display_rect);
    let proj = Projector::new(camera, display_rect, virt_size.0.max(1), virt_size.1.max(1));

    // 1. General 3D Gizmos (only when `showGzimos` is ON!)
    if show_all {
        // World origin XYZ triad (1.5m arms)
        let origin = Vec3::ZERO;
        for (axis, col, label) in [
            (Vec3::X * 1.5, theme::AXIS_X, "+X"),
            (Vec3::Y * 1.5, theme::AXIS_Y, "+Y"),
            (Vec3::Z * 1.5, theme::AXIS_Z, "+Z"),
        ] {
            if let (Some(p0), Some(p1)) = (proj.project(origin), proj.project(axis)) {
                painter.line_segment([p0, p1], Stroke::new(2.0_f32, col));
                painter.text(
                    p1 + Vec2::new(4.0, -4.0),
                    egui::Align2::LEFT_BOTTOM,
                    label,
                    FontId::monospace(10.5),
                    col,
                );
            }
        }

        // Character Controller KCC Capsule Wireframe + Velocity Vector + Live Metrics
        for (_, (&cid, cc)) in world.ecs.query::<(&EntityId, &CharacterControllerComp)>().iter() {
            let active = world
                .get_comp::<EffectiveActive>(cid)
                .map(|a| a.0)
                .unwrap_or(true);
            if !active {
                continue;
            }
            let base = entity_world_pos(world, cid);
            let r = cc.radius.max(0.08);
            let h = cc.height.max(r * 2.0 + 0.05);
            let snap = cc.inspect_snapshot();
            let col = if snap.grounded {
                Color32::from_rgb(76, 236, 136)
            } else {
                Color32::from_rgb(255, 198, 76)
            };

            // Bottom, middle, and top horizontal rings
            for y_off in [0.02, r, h - r, h] {
                draw_wire_ring(&painter, &proj, base + Vec3::new(0.0, y_off, 0.0), r, 16, col, 1.5);
            }
            // 4 vertical capsule struts
            for k in 0..4 {
                let ang = (k as f32) * std::f32::consts::FRAC_PI_2;
                let off = Vec3::new(ang.cos() * r, 0.0, ang.sin() * r);
                if let (Some(a), Some(b)) = (
                    proj.project(base + off + Vec3::new(0.0, r, 0.0)),
                    proj.project(base + off + Vec3::new(0.0, h - r, 0.0)),
                ) {
                    painter.line_segment([a, b], Stroke::new(1.4_f32, col));
                }
            }
            // Velocity vector arrow
            let vel = Vec3::from_array(snap.velocity);
            if vel.length() > 0.15 {
                let v_start = base + Vec3::new(0.0, h * 0.5, 0.0);
                let v_end = v_start + vel * 0.25;
                if let (Some(p0), Some(p1)) = (proj.project(v_start), proj.project(v_end)) {
                    let vcol = Color32::from_rgb(84, 224, 255);
                    painter.line_segment([p0, p1], Stroke::new(2.2_f32, vcol));
                    painter.circle_filled(p1, 3.0, vcol);
                }
            }
            if let Some(sp) = proj.project(base + Vec3::new(0.0, h + 0.32, 0.0)) {
                let lbl = format!(
                    "KCC r={:.2} h={:.2} | v={:.1}m/s | H={:.2}m D={:.2}m",
                    r, h, snap.horizontal_speed, snap.last_jump_height, snap.last_jump_distance
                );
                painter.text(
                    sp,
                    egui::Align2::CENTER_BOTTOM,
                    lbl,
                    FontId::monospace(10.5),
                    col,
                );
            }
        }

        // Trigger Volumes wireframe
        for (_, (&tid, tv)) in world.ecs.query::<(&EntityId, &TriggerVolumeComp)>().iter() {
            let active = world
                .get_comp::<EffectiveActive>(tid)
                .map(|a| a.0)
                .unwrap_or(true);
            if !active || !tv.enabled {
                continue;
            }
            let pos = entity_world_pos(world, tid);
            let tcol = Color32::from_rgba_unmultiplied(236, 92, 245, 190);
            match tv.shape {
                TriggerShape::Box { half_extents } => {
                    let mat = world
                        .get_comp::<GlobalTransform>(tid)
                        .map(|g| g.0)
                        .or_else(|| world.get_comp::<Transform>(tid).map(|t| t.to_mat4()))
                        .unwrap_or_else(|| glam::Mat4::from_translation(pos));
                    draw_wire_obb(&painter, &proj, mat, Vec3::from_array(half_extents), tcol);
                }
                TriggerShape::Sphere { radius } => {
                    draw_wire_ring(&painter, &proj, pos, radius, 20, tcol, 1.4);
                }
                TriggerShape::Capsule { radius, half_height }
                | TriggerShape::Cylinder { radius, half_height } => {
                    draw_wire_ring(&painter, &proj, pos + Vec3::Y * half_height, radius, 16, tcol, 1.3);
                    draw_wire_ring(&painter, &proj, pos - Vec3::Y * half_height, radius, 16, tcol, 1.3);
                }
            }
        }

        // Point Lights gizmo circles
        for (_, (&lid, pl)) in world.ecs.query::<(&EntityId, &PointLightComp)>().iter() {
            let pos = entity_world_pos(world, lid);
            let lcol = Color32::from_rgb(255, 226, 112);
            if let Some(sp) = proj.project(pos) {
                painter.circle_stroke(sp, 6.0, Stroke::new(1.5_f32, lcol));
            }
            draw_wire_ring(
                &painter,
                &proj,
                pos,
                pl.radius.clamp(0.3, 12.0),
                18,
                Color32::from_rgba_unmultiplied(255, 226, 112, 90),
                1.0,
            );
        }

        // Cinemachine Guides & DebugDrawQueue
        if let Some(tele) = host.active_camera_telemetry() {
            GizmoSystem::draw_cinemachine_runtime_guides(ui, display_rect, camera, &tele);
        }
        gizmos.draw_debug_draw_queue(ui, display_rect, camera, virt_size, &host.debug_draw);
    }

    // 2. Elemental Category Gizmos (drawn when EITHER `showElementGzimos` OR `showGzimos` is ON!)
    if show_elem || show_all {
        let elem_state = ElementDebugPanelState {
            show_viewport_overlay: true,
            ..Default::default()
        };
        draw_element_viewport_overlay(
            ui,
            display_rect,
            camera,
            virt_size,
            world,
            selected_entity,
            &elem_state,
            host.mode.is_playing(),
        );
    }

    // 3. Compact Top-Right Active Gizmo Mode Pill inside RunTime
    let badge_text = match (show_all, show_elem) {
        (true, true) => "GM: showGzimos [ON] · showElementGzimos [ON]  (~)",
        (true, false) => "GM: showGzimos [ON]  (~)",
        (false, true) => "GM: showElementGzimos [ON]  (~)",
        (false, false) => "",
    };
    if !badge_text.is_empty() {
        let galley = painter.layout_no_wrap(
            badge_text.to_string(),
            FontId::monospace(11.0),
            Color32::from_rgb(228, 242, 255),
        );
        let pad = Vec2::new(8.0, 4.0);
        let size = galley.size() + pad * 2.0;
        let rect = Rect::from_min_size(
            Pos2::new(display_rect.max.x - size.x - 10.0, display_rect.min.y + 10.0),
            size,
        );
        painter.rect_filled(rect, 4.0, Color32::from_rgba_unmultiplied(12, 16, 26, 200));
        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(
                1.0_f32,
                if show_all {
                    theme::PLAY_GREEN
                } else {
                    Color32::from_rgb(255, 198, 88)
                },
            ),
            egui::StrokeKind::Inside,
        );
        painter.galley(rect.min + pad, galley, Color32::WHITE);
    }
}

fn draw_wire_ring(
    painter: &egui::Painter,
    proj: &Projector,
    center: Vec3,
    radius: f32,
    segs: usize,
    col: Color32,
    width: f32,
) {
    let mut prev: Option<Pos2> = None;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let pt = center + Vec3::new(ang.cos() * radius, 0.0, ang.sin() * radius);
        let cur = proj.project(pt);
        if let (Some(a), Some(b)) = (prev, cur) {
            painter.line_segment([a, b], Stroke::new(width, col));
        }
        prev = cur;
    }
}

fn draw_wire_obb(
    painter: &egui::Painter,
    proj: &Projector,
    mat: glam::Mat4,
    he: Vec3,
    col: Color32,
) {
    let corners: [Vec3; 8] = [
        Vec3::new(-he.x, -he.y, -he.z),
        Vec3::new(he.x, -he.y, -he.z),
        Vec3::new(he.x, -he.y, he.z),
        Vec3::new(-he.x, -he.y, he.z),
        Vec3::new(-he.x, he.y, -he.z),
        Vec3::new(he.x, he.y, -he.z),
        Vec3::new(he.x, he.y, he.z),
        Vec3::new(-he.x, he.y, he.z),
    ]
    .map(|c| mat.transform_point3(c));
    let edges: [(usize, usize); 12] = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (a, b) in edges {
        if let (Some(p0), Some(p1)) = (proj.project(corners[a]), proj.project(corners[b])) {
            painter.line_segment([p0, p1], Stroke::new(1.3_f32, col));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gm_autocomplete_and_gizmo_toggles_work_cleanly() {
        let mut st = GmConsoleState::default();
        let mut act = GmCommandActions::default();
        let bookmarks = vec![TeleportBookmarkDef {
            key: "plaza".into(),
            label: "Central Plaza".into(),
            pos: [4.0, 0.2, -3.0],
            scene: None,
        }];
        let spawn = [0.0, 0.1, 0.0];

        // Fuzzy / prefix autocomplete surfaces both showGzimos and showElementGzimos
        let s1 = build_gm_suggestions(&st, "show", &bookmarks);
        assert!(s1.iter().any(|s| s.display_name == "showGzimos"));
        assert!(s1.iter().any(|s| s.display_name == "showElementGzimos"));

        let s2 = build_gm_suggestions(&st, "elem", &bookmarks);
        assert!(s2.iter().any(|s| s.display_name == "showElementGzimos"));
        assert!(s2.iter().any(|s| s.display_name == "setElement"));

        let s2b = build_gm_suggestions(&st, "showE", &bookmarks);
        assert_eq!(s2b.first().map(|s| s.display_name.as_str()), Some("showElementGzimos"));

        // Argument autocomplete for showGzimos
        let s3 = build_gm_suggestions(&st, "showGzimos ", &bookmarks);
        assert!(s3.iter().any(|s| s.insert_text == "showGzimos on"));
        assert!(s3.iter().any(|s| s.insert_text == "showGzimos off"));

        // Dynamic project bookmark autocomplete for tpZone
        let s4 = build_gm_suggestions(&st, "tpZone ", &bookmarks);
        assert!(s4.iter().any(|s| s.insert_text == "tpZone spawn"));
        assert!(s4.iter().any(|s| s.insert_text == "tpZone plaza"));

        // Execute showGzimos on / off / toggle (and standard alias showGizmos)
        execute_gm_command(&mut st, "showGzimos on", &bookmarks, spawn, &mut act);
        assert!(st.show_all_gizmos);
        assert!(!st.show_element_gizmos);

        execute_gm_command(&mut st, "showGzimos off", &bookmarks, spawn, &mut act);
        assert!(!st.show_all_gizmos);

        execute_gm_command(&mut st, "showElementGzimos 1", &bookmarks, spawn, &mut act);
        assert!(st.show_element_gizmos);
        assert!(!st.show_all_gizmos);

        execute_gm_command(&mut st, "showElementGzimos", &bookmarks, spawn, &mut act);
        assert!(!st.show_element_gizmos);

        // setElement & dynamic tpZone emit expected actions
        execute_gm_command(&mut st, "setElement lightning", &bookmarks, spawn, &mut act);
        assert_eq!(act.set_element, Some(ElementType::Lightning));

        execute_gm_command(&mut st, "tpZone plaza", &bookmarks, spawn, &mut act);
        assert_eq!(act.teleport_pos, Some([4.0, 0.2, -3.0]));
    }
}
