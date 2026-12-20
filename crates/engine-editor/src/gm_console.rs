//! Runtime GM Command Console (`~` / Backtick toggle) with IDE-style fuzzy autocomplete,
//! command history navigation, structured logging, CVarRegistry passthrough, and
//! Unity-style Runtime 3D Gizmo control (`showGizmos`).
//!
//! Strictly decoupled from legacy element/physics systems and zero-invasive to core engine crates.

use crate::bookmarks::{ProjectBookmarkCache, TeleportBookmarkDef};
use crate::gizmos::{GizmoCategory, GizmoSystem, entity_world_pos};
use crate::i18n::t;
use crate::theme;
use egui::{Color32, FontId, Key, Pos2, Rect, RichText, Stroke};
use engine_command::command::{CommandSource, EngineCommand};
use engine_debug::{CVarRegistry, CVarValue};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, EntityId, Name, PointLightComp, RectLightComp,
    SpotLightComp, Transform,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::{CharacterControllerComp, NavAgentComp, TriggerShape, TriggerVolumeComp};
use engine_runtime::host::EngineHost;
use std::collections::VecDeque;

const MAX_GM_LOG: usize = 64;
const MAX_GM_HISTORY: usize = 32;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GmLogKind {
    Command,
    Success,
    Info,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq)]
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
    pub description: &'static str,
}

impl GmCommandSpec {
    /// Localized user-facing description from `panels.json` (`gm.cmd.*`), while keeping command
    /// names, aliases, signatures, CVars, and URIs verbatim in English.
    pub fn localized_description(&self) -> &'static str {
        match self.name {
            "showGizmos" => t("gm.cmd.show_gizmos.desc") /* Toggle runtime 3D gizmos globally or per category (axes/lights/cameras/gameplay/triggers/nav/audio/physics/skeleton/splines/volumes/debugdraw) */,
            "tpZone" => t("gm.cmd.tp_zone.desc") /* Teleport active character to spawn or a project bookmark (res://data/character_3c_presets.ron) */,
            "tp" => t("gm.cmd.tp.desc") /* Teleport active character to world coordinates (x y z) */,
            "timeScale" => t("gm.cmd.time_scale.desc") /* Set Play-mode simulation time scale via CVar time.scale */,
            "reload" => t("gm.cmd.reload.desc") /* Cleanly restart Play mode (stop_play -> enter_play) */,
            "entities" => t("gm.cmd.entities.desc") /* Inspect active world entities (list matching names or detail a specific EntityId) */,
            "camera" => t("gm.cmd.camera.desc") /* Inspect active camera position, target, projection, and VirtualCamera state */,
            "triggers" => t("gm.cmd.triggers.desc") /* List active TriggerVolumeComp sensors, shapes, positions, and live overlap counts */,
            "help" => t("gm.cmd.help.desc") /* List GM commands, active Gizmo state, and CVar passthrough usage */,
            "clear" => t("gm.cmd.clear.desc") /* Clear GM console output log */,
            _ => self.description,
        }
    }
}

/// Core generic Runtime GM command table (element/physics & 3C-tuner commands intentionally excluded).
pub const GM_COMMANDS: &[GmCommandSpec] = &[
    GmCommandSpec {
        name: "showGizmos",
        aliases: &["showGzimos", "gizmos"],
        signature: "[on|off|toggle|<category> [on|off|toggle]]",
        arg_completions: &["on", "off", "toggle", "1", "0"],
        description: "Toggle runtime 3D gizmos globally or per category (axes/lights/cameras/gameplay/triggers/nav/audio/physics/skeleton/splines/volumes/debugdraw)",
    },
    GmCommandSpec {
        name: "tpZone",
        aliases: &["tpBookmark", "bookmark", "zone"],
        signature: "<spawn|bookmark_key>",
        arg_completions: &["spawn"],
        description: "Teleport active character to spawn or a project bookmark (res://data/character_3c_presets.ron)",
    },
    GmCommandSpec {
        name: "tp",
        aliases: &["teleport"],
        signature: "<x> <y> <z>",
        arg_completions: &["0 0.5 0"],
        description: "Teleport active character to world coordinates (x y z)",
    },
    GmCommandSpec {
        name: "timeScale",
        aliases: &["ts", "slowmo"],
        signature: "<0.05..4.0>",
        arg_completions: &["1.0", "0.5", "0.25", "2.0"],
        description: "Set Play-mode simulation time scale via CVar time.scale",
    },
    GmCommandSpec {
        name: "reload",
        aliases: &["restart"],
        signature: "",
        arg_completions: &[],
        description: "Cleanly restart Play mode (stop_play -> enter_play)",
    },
    GmCommandSpec {
        name: "entities",
        aliases: &["entity", "ls"],
        signature: "[filter|id]",
        arg_completions: &[],
        description: "Inspect active world entities (list matching names or detail a specific EntityId)",
    },
    GmCommandSpec {
        name: "camera",
        aliases: &["cam"],
        signature: "",
        arg_completions: &[],
        description: "Inspect active camera position, target, projection, and VirtualCamera state",
    },
    GmCommandSpec {
        name: "triggers",
        aliases: &["tv"],
        signature: "",
        arg_completions: &[],
        description: "List active TriggerVolumeComp sensors, shapes, positions, and live overlap counts",
    },
    GmCommandSpec {
        name: "help",
        aliases: &["?"],
        signature: "[filter]",
        arg_completions: &[],
        description: "List GM commands, active Gizmo state, and CVar passthrough usage",
    },
    GmCommandSpec {
        name: "clear",
        aliases: &["cls"],
        signature: "",
        arg_completions: &[],
        description: "Clear GM console output log",
    },
];

/// Persistent Runtime GM Console state owned by `EditorShell`.
#[derive(Clone, Debug)]
pub struct GmConsoleState {
    pub open: bool,
    pub focus_input_next_frame: bool,
    pub input: String,
    pub selected_suggestion: usize,
    pub history: Vec<String>,
    pub history_cursor: Option<usize>,
    pub output: VecDeque<GmLogEntry>,
    pub bookmarks: ProjectBookmarkCache,
}

impl Default for GmConsoleState {
    fn default() -> Self {
        Self {
            open: false,
            focus_input_next_frame: false,
            input: String::new(),
            selected_suggestion: 0,
            history: Vec::new(),
            history_cursor: None,
            output: VecDeque::new(),
            bookmarks: ProjectBookmarkCache::default(),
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

    /// Cleanly reset transient console UI state on Play -> Edit exit.
    pub fn on_exit_play(&mut self) {
        self.open = false;
        self.focus_input_next_frame = false;
        self.input.clear();
        self.selected_suggestion = 0;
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

    fn record_history(&mut self, line: &str) {
        if self.history.last().map(|s| s.as_str()) != Some(line) {
            self.history.push(line.to_string());
            if self.history.len() > MAX_GM_HISTORY {
                self.history.remove(0);
            }
        }
        self.history_cursor = None;
    }

    /// Navigate command history upward (older commands). Returns true if input changed.
    pub fn history_prev(&mut self) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let next = match self.history_cursor {
            None => self.history.len() - 1,
            Some(0) => 0,
            Some(idx) => idx - 1,
        };
        self.history_cursor = Some(next);
        self.input = self.history[next].clone();
        self.focus_input_next_frame = true;
        true
    }

    /// Navigate command history downward (newer commands or clear at bottom). Returns true if input changed.
    pub fn history_next(&mut self) -> bool {
        let Some(cur) = self.history_cursor else {
            return false;
        };
        if cur + 1 < self.history.len() {
            let next = cur + 1;
            self.history_cursor = Some(next);
            self.input = self.history[next].clone();
        } else {
            self.history_cursor = None;
            self.input.clear();
        }
        self.focus_input_next_frame = true;
        true
    }
}

/// Deferred host mutations emitted by GM commands and dispatched by `EditorShell` after UI frame.
#[derive(Clone, Debug, Default)]
pub struct GmDeferredActions {
    pub teleport: Option<(EntityId, [f32; 3])>,
    pub set_time_scale: Option<f32>,
    pub reload_play: bool,
    pub cvar_lines: Vec<String>,
    pub sync_gizmo_cvar: Vec<(GizmoCategory, bool)>,
}

#[derive(Clone, Debug)]
pub struct GmSuggestion {
    pub insert_text: String,
    pub display_name: String,
    pub signature: String,
    pub description: String,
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
    // Subsequence / camelCase fuzzy match (e.g. "sg" -> "showGizmos", "tpz" -> "tpZone")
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
                if idx == 0 || ch.is_uppercase() || ch == '.' {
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

/// Resolve the active character entity for `tp` / `tpZone`:
/// prefers `selected` if it has `CharacterControllerComp`, else first `PlayerInputComp` character,
/// else first `CharacterControllerComp` entity.
pub fn resolve_active_character(world: &GameWorld, selected: Option<EntityId>) -> Option<EntityId> {
    if let Some(sid) = selected {
        if let Some(e) = world.hecs_entity(sid) {
            if world.ecs.get::<&CharacterControllerComp>(e).is_ok() {
                return Some(sid);
            }
        }
    }
    let mut chars: Vec<(EntityId, bool)> = world
        .ecs
        .query::<(&EntityId, &CharacterControllerComp)>()
        .iter()
        .map(|(e, (&id, _))| {
            let has_input = world.ecs.get::<&engine_input::PlayerInputComp>(e).is_ok();
            (id, has_input)
        })
        .collect();
    chars.sort_by_key(|(id, _)| id.0);
    chars
        .iter()
        .find(|(_, has_input)| *has_input)
        .or_else(|| chars.first())
        .map(|(id, _)| *id)
}

/// Resolve a character's Edit-mode spawn position (fallback to current Play transform or origin).
pub fn resolve_character_spawn_pos(host: &EngineHost, char_id: Option<EntityId>) -> [f32; 3] {
    let Some(cid) = char_id else {
        return [0.0, 0.1, 0.0];
    };
    host.state
        .world
        .hecs_entity(cid)
        .and_then(|e| host.state.world.ecs.get::<&Transform>(e).ok().map(|t| t.pos))
        .or_else(|| {
            entity_world_pos(host.active_world(), cid).map(|p| p.to_array())
        })
        .unwrap_or([0.0, 0.1, 0.0])
}

/// Build IDE-style autocomplete suggestions for GM commands, dynamic arguments, and `CVarRegistry`.
pub fn build_gm_suggestions(
    gizmos: &GizmoSystem,
    cvars: &CVarRegistry,
    raw_input: &str,
    bookmarks: &[TeleportBookmarkDef],
) -> Vec<GmSuggestion> {
    let trimmed_start = raw_input.trim_start();
    let has_trailing_space = raw_input.ends_with(' ');
    let tokens: Vec<&str> = trimmed_start.split_whitespace().collect();

    // Case 1: Completing argument for a recognized GM command
    if !tokens.is_empty() && (tokens.len() >= 2 || has_trailing_space) {
        if let Some(spec) = find_command_spec(tokens[0]) {
            let arg_query = if has_trailing_space { "" } else { tokens[1] };
            let qlow = arg_query.to_ascii_lowercase();

            if spec.name == "showGizmos" {
                let mut out = Vec::new();
                // If user already typed `showGizmos <cat> ...`, suggest on/off/toggle for that category
                if tokens.len() >= 2
                    && (tokens.len() >= 3 || has_trailing_space)
                    && GizmoCategory::from_token(tokens[1]).is_some()
                {
                    let cat_tok = tokens[1];
                    let flag_q = if has_trailing_space {
                        ""
                    } else {
                        tokens.get(2).copied().unwrap_or("")
                    }
                    .to_ascii_lowercase();
                    for &arg in &["on", "off", "toggle"] {
                        if let Some(sc) = fuzzy_score(&flag_q, arg) {
                            out.push(GmSuggestion {
                                insert_text: format!("showGizmos {cat_tok} {arg}"),
                                display_name: format!("showGizmos {cat_tok} {arg}"),
                                signature: String::new(),
                                description: format!("Set category '{cat_tok}' to {arg}"),
                                toggle_badge: None,
                                score: sc,
                            });
                        }
                    }
                    out.sort_by(|a, b| {
                        b.score
                            .cmp(&a.score)
                            .then_with(|| a.display_name.cmp(&b.display_name))
                    });
                    return out;
                }

                for &arg in spec.arg_completions {
                    if let Some(sc) = fuzzy_score(&qlow, arg) {
                        out.push(GmSuggestion {
                            insert_text: format!("showGizmos {arg}"),
                            display_name: format!("showGizmos {arg}"),
                            signature: String::new(),
                            description: spec.description.into(),
                            toggle_badge: None,
                            score: sc + 10,
                        });
                    }
                }
                for &cat in GizmoCategory::ALL {
                    let mut best = fuzzy_score(&qlow, cat.key());
                    for &alias in cat.aliases() {
                        if let Some(sc) = fuzzy_score(&qlow, alias) {
                            let adj = sc - 10;
                            best = Some(best.map_or(adj, |cur| cur.max(adj)));
                        }
                    }
                    if let Some(sc) = best {
                        out.push(GmSuggestion {
                            insert_text: format!("showGizmos {}", cat.key()),
                            display_name: format!("showGizmos {}", cat.key()),
                            signature: "[on|off|toggle]".into(),
                            description: format!("Category: {}", cat.label()),
                            toggle_badge: Some(gizmos.runtime_filter.is_enabled(cat)),
                            score: sc,
                        });
                    }
                }
                out.sort_by(|a, b| {
                    b.score
                        .cmp(&a.score)
                        .then_with(|| a.display_name.cmp(&b.display_name))
                });
                return out;
            }

            if spec.name == "tpZone" {
                let mut out = Vec::new();
                if let Some(sc) = fuzzy_score(&qlow, "spawn") {
                    out.push(GmSuggestion {
                        insert_text: "tpZone spawn".into(),
                        display_name: "tpZone spawn".into(),
                        signature: String::new(),
                        description: t("gm.suggestion.scene_spawn_point") /* Scene Spawn Point */.into(),
                        toggle_badge: None,
                        score: sc + 5,
                    });
                }
                for bm in bookmarks {
                    let key_sc = fuzzy_score(&qlow, &bm.key);
                    let lbl_sc = fuzzy_score(&qlow, &bm.label).map(|s| s - 25);
                    if let Some(sc) = key_sc.into_iter().chain(lbl_sc).max() {
                        out.push(GmSuggestion {
                            insert_text: format!("tpZone {}", bm.key),
                            display_name: format!("tpZone {}", bm.key),
                            signature: format!(
                                "({:.1}, {:.1}, {:.1})",
                                bm.pos[0], bm.pos[1], bm.pos[2]
                            ),
                            description: bm.label.clone(),
                            toggle_badge: None,
                            score: sc,
                        });
                    }
                }
                out.sort_by(|a, b| {
                    b.score
                        .cmp(&a.score)
                        .then_with(|| a.display_name.cmp(&b.display_name))
                });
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
                            description: spec.localized_description().into(),
                            toggle_badge: None,
                            score: sc,
                        });
                    }
                }
                out.sort_by(|a, b| {
                    b.score
                        .cmp(&a.score)
                        .then_with(|| a.display_name.cmp(&b.display_name))
                });
                return out;
            }
        }
    }

    // Case 2: Completing command name OR registered CVar name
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
            let toggle_badge = if spec.name == "showGizmos" {
                Some(gizmos.runtime_enabled)
            } else {
                None
            };
            let insert_text = if spec.signature.is_empty() {
                spec.name.to_string()
            } else {
                format!("{} ", spec.name)
            };
            out.push(GmSuggestion {
                insert_text,
                display_name: spec.name.to_string(),
                signature: spec.signature.to_string(),
                description: spec.localized_description().to_string(),
                toggle_badge,
                score: score + 20, // Keep primary GM commands slightly ahead of CVars on tie
            });
        }
    }

    // Include registered CVars from `engine-debug::CVarRegistry` for seamless passthrough
    for entry in cvars.list(None) {
        if let Some(sc) = fuzzy_score(&qlow, &entry.name) {
            let toggle_badge = match entry.value {
                CVarValue::Bool(b) => Some(b),
                _ => None,
            };
            out.push(GmSuggestion {
                insert_text: format!("{} ", entry.name),
                display_name: entry.name.clone(),
                signature: format!("= {}", entry.value.as_string()),
                description: format!("[CVar] {}", entry.help),
                toggle_badge,
                score: sc,
            });
        }
    }

    out.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.display_name.cmp(&b.display_name))
    });
    out
}

/// Execute a GM command line against read-only host inspection + mutable `GizmoSystem`,
/// queueing any host-mutating actions into `actions`.
pub fn execute_gm_command(
    state: &mut GmConsoleState,
    gizmos: &mut GizmoSystem,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    bookmarks: &[TeleportBookmarkDef],
    raw_line: &str,
    actions: &mut GmDeferredActions,
) {
    let world = host.active_world();
    let spawn_pos = resolve_character_spawn_pos(host, resolve_active_character(world, selected_entity));
    let cam = host.effective_camera();
    execute_gm_command_core(
        state,
        gizmos,
        world,
        &host.debug_cvars,
        &cam,
        host.preview_game_camera,
        host.camera_brain.active_vcam,
        host.camera_brain.forced_vcam,
        selected_entity,
        spawn_pos,
        bookmarks,
        raw_line,
        actions,
    );
}

#[allow(clippy::too_many_arguments)]
fn execute_gm_command_core(
    state: &mut GmConsoleState,
    gizmos: &mut GizmoSystem,
    world: &GameWorld,
    cvars: &CVarRegistry,
    camera: &engine_core::camera::OrbitCamera,
    preview_game_camera: bool,
    active_vcam: Option<u64>,
    forced_vcam: Option<u64>,
    selected_entity: Option<EntityId>,
    spawn_pos: [f32; 3],
    bookmarks: &[TeleportBookmarkDef],
    raw_line: &str,
    actions: &mut GmDeferredActions,
) {
    let line = raw_line.trim();
    if line.is_empty() {
        return;
    }

    state.record_history(line);
    state.push_log(GmLogKind::Command, format!("> {line}"));

    let tokens: Vec<&str> = line.split_whitespace().collect();
    let cmd_raw = tokens[0];
    let args = &tokens[1..];

    // Check direct CVar / `cvar.list` / `cvar.reset` match first if not a built-in GM command
    if find_command_spec(cmd_raw).is_none() {
        let low = cmd_raw.to_ascii_lowercase();
        if cvars.get(&low).is_some()
            || low == "cvar.list"
            || low == "cvar.reset"
            || low == "list"
        {
            if args.is_empty() {
                if let Some(entry) = cvars.get(&low) {
                    state.push_log(
                        GmLogKind::Info,
                        format!(
                            "{} = {} (default: {}) — {}",
                            entry.name,
                            entry.value.as_string(),
                            entry.default_value.as_string(),
                            entry.help
                        ),
                    );
                    return;
                }
            }
            actions.cvar_lines.push(line.to_string());
            return;
        }
    }

    // Resolve built-in GM command (with unambiguous single-token autocomplete fallback)
    let resolved_spec = find_command_spec(cmd_raw).or_else(|| {
        if args.is_empty() {
            let sugg = build_gm_suggestions(gizmos, cvars, cmd_raw, bookmarks);
            sugg.first().and_then(|s| find_command_spec(&s.display_name))
        } else {
            None
        }
    });

    let Some(spec) = resolved_spec else {
        state.push_log(
            GmLogKind::Error,
            format!("Unknown GM command or CVar '{cmd_raw}'. Type 'help' to list commands."),
        );
        return;
    };

    match spec.name {
        "showGizmos" => {
            if let Some(first) = args.first().copied() {
                if let Some(cat) = GizmoCategory::from_token(first) {
                    let cur = gizmos.runtime_filter.is_enabled(cat);
                    match parse_bool_toggle(args.get(1).copied(), cur) {
                        Ok(next) => {
                            gizmos.runtime_filter.set_enabled(cat, next);
                            if next {
                                gizmos.runtime_enabled = true;
                            }
                            actions.sync_gizmo_cvar.push((cat, next));
                            state.push_log(
                                GmLogKind::Success,
                                format!(
                                    "showGizmos {} -> {} (master={})",
                                    cat.key(),
                                    if next { "ON" } else { "OFF" },
                                    if gizmos.runtime_enabled { "ON" } else { "OFF" }
                                ),
                            );
                        }
                        Err(e) => state.push_log(GmLogKind::Error, e),
                    }
                    return;
                }
            }
            match parse_bool_toggle(args.first().copied(), gizmos.runtime_enabled) {
                Ok(next) => {
                    gizmos.runtime_enabled = next;
                    state.push_log(
                        GmLogKind::Success,
                        format!(
                            "showGizmos -> {} (Runtime 3D Gizmos {}/{})",
                            if next { "ON" } else { "OFF" },
                            gizmos.runtime_filter.enabled_count(),
                            GizmoCategory::COUNT
                        ),
                    );
                }
                Err(e) => state.push_log(GmLogKind::Error, e),
            }
        }
        "tpZone" => {
            let Some(cid) = resolve_active_character(world, selected_entity) else {
                state.push_log(
                    GmLogKind::Error,
                    "No CharacterControllerComp entity found in active scene.",
                );
                return;
            };
            let Some(z) = args.first().copied() else {
                let mut keys: Vec<&str> = vec!["spawn"];
                keys.extend(bookmarks.iter().map(|b| b.key.as_str()));
                state.push_log(GmLogKind::Error, format!("Usage: tpZone <{}>", keys.join("|")));
                return;
            };
            if z.eq_ignore_ascii_case("spawn") || z == "0" {
                actions.teleport = Some((cid, spawn_pos));
                state.push_log(
                    GmLogKind::Success,
                    format!(
                        "Teleported #{} -> spawn ({:.1}, {:.1}, {:.1})",
                        cid.0, spawn_pos[0], spawn_pos[1], spawn_pos[2]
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
                actions.teleport = Some((cid, bm.pos));
                state.push_log(
                    GmLogKind::Success,
                    format!(
                        "Teleported #{} -> [{}] {} ({:.1}, {:.1}, {:.1})",
                        cid.0, bm.key, bm.label, bm.pos[0], bm.pos[1], bm.pos[2]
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
            let Some(cid) = resolve_active_character(world, selected_entity) else {
                state.push_log(
                    GmLogKind::Error,
                    "No CharacterControllerComp entity found in active scene.",
                );
                return;
            };
            match (
                args[0].parse::<f32>(),
                args[1].parse::<f32>(),
                args[2].parse::<f32>(),
            ) {
                (Ok(x), Ok(y), Ok(z)) if x.is_finite() && y.is_finite() && z.is_finite() => {
                    actions.teleport = Some((cid, [x, y, z]));
                    state.push_log(
                        GmLogKind::Success,
                        format!("Teleported #{} -> ({x:.2}, {y:.2}, {z:.2})", cid.0),
                    );
                }
                _ => state.push_log(
                    GmLogKind::Error,
                    "Invalid coordinates (expected 3 finite numbers)",
                ),
            }
        }
        "timeScale" => {
            if let Some(Ok(v)) = args.first().map(|s| s.parse::<f32>()) {
                if v.is_finite() {
                    let clamped = v.clamp(0.05, 4.0);
                    actions.set_time_scale = Some(clamped);
                    state.push_log(GmLogKind::Success, format!("time.scale -> {clamped:.2}x"));
                } else {
                    state.push_log(GmLogKind::Error, "Usage: timeScale <0.05..4.0>");
                }
            } else {
                let cur = cvars.get_f32("time.scale", 1.0);
                state.push_log(
                    GmLogKind::Info,
                    format!("time.scale = {cur:.2}x (usage: timeScale <0.05..4.0>)"),
                );
            }
        }
        "reload" => {
            actions.reload_play = true;
            state.push_log(GmLogKind::Success, "Reloading Play scene...");
        }
        "entities" => {
            run_entities_query(state, world, args.first().copied());
        }
        "camera" => {
            run_camera_query(state, camera, preview_game_camera, active_vcam, forced_vcam);
        }
        "triggers" => {
            run_triggers_query(state, world);
        }
        "clear" => {
            state.output.clear();
        }
        "help" => {
            let filter = args.first().map(|s| s.to_ascii_lowercase());
            state.push_log(
                GmLogKind::Info,
                format!(
                    "Runtime Gizmos: showGizmos={} ({}/{}) | Tip: any CVar (e.g. r.debug_view, sim.pause, cvar.list) works directly.",
                    if gizmos.runtime_enabled { "ON" } else { "OFF" },
                    gizmos.runtime_filter.enabled_count(),
                    GizmoCategory::COUNT,
                ),
            );
            for c in GM_COMMANDS {
                let desc = c.localized_description();
                if let Some(ref f) = filter {
                    let hit = c.name.to_ascii_lowercase().contains(f)
                        || c.description.to_ascii_lowercase().contains(f)
                        || desc.to_ascii_lowercase().contains(f)
                        || c.aliases.iter().any(|a| a.to_ascii_lowercase().contains(f));
                    if !hit {
                        continue;
                    }
                }
                state.push_log(
                    GmLogKind::Info,
                    format!("  {} {}  — {}", c.name, c.signature, desc),
                );
            }
        }
        _ => {}
    }
}

fn run_entities_query(state: &mut GmConsoleState, world: &GameWorld, arg: Option<&str>) {
    // Detailed inspect if numeric EntityId given
    if let Some(raw_id) = arg.and_then(|s| s.trim_start_matches('#').parse::<u64>().ok()) {
        let id = EntityId(raw_id);
        let Some(e) = world.hecs_entity(id) else {
            state.push_log(GmLogKind::Error, format!("Entity #{raw_id} not found."));
            return;
        };
        let name = world
            .ecs
            .get::<&Name>(e)
            .map(|n| n.0.clone())
            .unwrap_or_else(|_| format!("Entity_{raw_id}"));
        let pos = entity_world_pos(world, id).unwrap_or(glam::Vec3::ZERO);
        let active = world.is_effective_active(id);
        let mut tags = Vec::new();
        if world.ecs.get::<&CharacterControllerComp>(e).is_ok() {
            tags.push("KCC");
        }
        if world.ecs.get::<&TriggerVolumeComp>(e).is_ok() {
            tags.push("Trigger");
        }
        if world.ecs.get::<&CameraComp>(e).is_ok() {
            tags.push("Camera");
        }
        if world
            .ecs
            .get::<&engine_cinematics::VirtualCameraComp>(e)
            .is_ok()
        {
            tags.push("VCam");
        }
        if world.ecs.get::<&PointLightComp>(e).is_ok()
            || world.ecs.get::<&SpotLightComp>(e).is_ok()
            || world.ecs.get::<&DirectionalLightComp>(e).is_ok()
            || world.ecs.get::<&RectLightComp>(e).is_ok()
        {
            tags.push("Light");
        }
        if world.ecs.get::<&NavAgentComp>(e).is_ok() {
            tags.push("NavAgent");
        }
        state.push_log(
            GmLogKind::Info,
            format!(
                "#{raw_id} '{name}' active={active} pos=({:.2}, {:.2}, {:.2}) comps=[{}]",
                pos.x,
                pos.y,
                pos.z,
                tags.join(", ")
            ),
        );
        return;
    }

    let filter = arg.map(|s| s.to_ascii_lowercase());
    let mut matched = Vec::new();
    for &id in world.entity_ids() {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let name = world
            .ecs
            .get::<&Name>(e)
            .map(|n| n.0.clone())
            .unwrap_or_else(|_| format!("Entity_{}", id.0));
        if let Some(ref f) = filter {
            if !name.to_ascii_lowercase().contains(f) {
                continue;
            }
        }
        let pos = entity_world_pos(world, id).unwrap_or(glam::Vec3::ZERO);
        let active = world.is_effective_active(id);
        matched.push((id, name, pos, active));
    }

    let total = matched.len();
    state.push_log(
        GmLogKind::Info,
        format!("Entities: {total} matched (showing up to 20)"),
    );
    for (id, name, pos, active) in matched.into_iter().take(20) {
        let act_tag = if active { "" } else { " [OFF]" };
        state.push_log(
            GmLogKind::Info,
            format!(
                "  #{} {}{}  ({:.2}, {:.2}, {:.2})",
                id.0, name, act_tag, pos.x, pos.y, pos.z
            ),
        );
    }
}

fn run_camera_query(
    state: &mut GmConsoleState,
    cam: &engine_core::camera::OrbitCamera,
    preview_game_camera: bool,
    active_vcam: Option<u64>,
    forced_vcam: Option<u64>,
) {
    let eye = cam.eye_position();
    state.push_log(
        GmLogKind::Info,
        format!(
            "Camera: eye=({:.2}, {:.2}, {:.2}) target=({:.2}, {:.2}, {:.2}) fov={:.1}° proj={:?} game_cam={}",
            eye.x,
            eye.y,
            eye.z,
            cam.target.x,
            cam.target.y,
            cam.target.z,
            cam.fov_y_deg,
            cam.projection,
            preview_game_camera,
        ),
    );
    state.push_log(
        GmLogKind::Info,
        format!(
            "CameraBrain: active_vcam={:?} forced_vcam={:?}",
            active_vcam, forced_vcam
        ),
    );
}

fn run_triggers_query(state: &mut GmConsoleState, world: &GameWorld) {
    let mut rows = Vec::new();
    for (e, (&id, tv)) in world.ecs.query::<(&EntityId, &TriggerVolumeComp)>().iter() {
        let name = world
            .ecs
            .get::<&Name>(e)
            .map(|n| n.0.clone())
            .unwrap_or_else(|_| format!("Entity_{}", id.0));
        let pos = entity_world_pos(world, id).unwrap_or(glam::Vec3::ZERO);
        let shape = match tv.shape {
            TriggerShape::Box { .. } => "Box",
            TriggerShape::Sphere { .. } => "Sphere",
            TriggerShape::Capsule { .. } => "Capsule",
            TriggerShape::Cylinder { .. } => "Cylinder",
        };
        let active = world.is_effective_active(id) && tv.enabled;
        rows.push((id, name, shape, pos, active, tv.runtime.overlapping.len()));
    }
    rows.sort_by_key(|r| r.0.0);
    if rows.is_empty() {
        state.push_log(GmLogKind::Info, "Triggers: none in active world.");
        return;
    }
    state.push_log(GmLogKind::Info, format!("Triggers ({}):", rows.len()));
    for (id, name, shape, pos, active, overlaps) in rows.into_iter().take(20) {
        state.push_log(
            GmLogKind::Info,
            format!(
                "  #{} {} [{}] {} pos=({:.1}, {:.1}, {:.1}) overlaps={}",
                id.0,
                name,
                shape,
                if active { "ON" } else { "OFF" },
                pos.x,
                pos.y,
                pos.z,
                overlaps
            ),
        );
    }
}

/// Dispatch deferred GM host mutations cleanly on `&mut EngineHost` after UI rendering.
pub fn dispatch_gm_actions(
    actions: GmDeferredActions,
    gm_state: &mut GmConsoleState,
    gizmos: &mut GizmoSystem,
    host: &mut EngineHost,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    for (cat, on) in actions.sync_gizmo_cvar {
        gizmos.set_runtime_category(cat, on, &mut host.debug_cvars);
    }
    if let Some(ts) = actions.set_time_scale {
        let _ = host
            .debug_cvars
            .set("time.scale", CVarValue::Float(ts));
        host.sync_debug_cvars();
    }
    for line in actions.cvar_lines {
        let res = host.debug_cvars.execute_line(&line);
        host.sync_debug_cvars();
        if !res.output.is_empty() {
            gm_state.push_log(
                if res.ok {
                    GmLogKind::Success
                } else {
                    GmLogKind::Error
                },
                res.output,
            );
        }
    }
    if let Some((entity, pos)) = actions.teleport {
        if let Err(err) = host.execute_command(
            device,
            queue,
            CommandSource::Ui,
            EngineCommand::CharTeleport {
                entity,
                pos,
                edit_persistent: false,
            },
            None,
        ) {
            gm_state.push_log(GmLogKind::Error, format!("Teleport failed: {err}"));
        }
    }
    if actions.reload_play {
        if host.mode.is_playing() {
            host.stop_play();
        }
        host.enter_play();
    }
}

/// Draw the sleek drop-down Runtime GM Console overlay (`~` toggle) with IDE-style autocomplete
/// and command history navigation.
#[allow(clippy::too_many_arguments)]
pub fn draw_gm_console_overlay(
    ctx: &egui::Context,
    anchor_rect: Rect,
    state: &mut GmConsoleState,
    gizmos: &mut GizmoSystem,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    actions: &mut GmDeferredActions,
) {
    if !state.open {
        return;
    }

    state.bookmarks.ensure_loaded(host.project.vfs.as_ref());
    let bookmarks = state.bookmarks.active_for_scene(&host.current_scene_uri);

    let suggestions = build_gm_suggestions(gizmos, &host.debug_cvars, &state.input, &bookmarks);
    if !suggestions.is_empty() {
        state.selected_suggestion = state.selected_suggestion.min(suggestions.len() - 1);
    } else {
        state.selected_suggestion = 0;
    }

    // Intercept Tab / Up / Down / Escape / Enter BEFORE TextEdit consumes them
    let mut tab_pressed = false;
    let mut enter_pressed = false;
    let mut up_pressed = false;
    let mut down_pressed = false;
    let mut alt_up = false;
    let mut alt_down = false;
    let mut esc_pressed = false;
    ctx.input_mut(|i| {
        if i.consume_key(egui::Modifiers::NONE, Key::Tab) {
            tab_pressed = true;
        }
        if i.consume_key(egui::Modifiers::NONE, Key::Escape) {
            esc_pressed = true;
        }
        if i.consume_key(egui::Modifiers::ALT, Key::ArrowUp) {
            alt_up = true;
        }
        if i.consume_key(egui::Modifiers::ALT, Key::ArrowDown) {
            alt_down = true;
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

    // History navigation: Alt+Up/Down always navigates history; plain Up on empty input or while
    // already browsing history navigates history; otherwise Up/Down navigates autocomplete suggestions.
    let history_mode = alt_up
        || alt_down
        || state.history_cursor.is_some()
        || (up_pressed && state.input.trim().is_empty() && !state.history.is_empty());

    if history_mode {
        if alt_up || up_pressed {
            state.history_prev();
        } else if alt_down || down_pressed {
            state.history_next();
        }
    } else {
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
    }

    if tab_pressed {
        if let Some(s) = suggestions.get(state.selected_suggestion) {
            state.input = s.insert_text.clone();
            state.selected_suggestion = 0;
            state.history_cursor = None;
            state.focus_input_next_frame = true;
        }
    }
    if enter_pressed {
        let cmd_to_run = state.input.clone();
        if !cmd_to_run.trim().is_empty() {
            execute_gm_command(
                state,
                gizmos,
                host,
                selected_entity,
                &bookmarks,
                &cmd_to_run,
                actions,
            );
            state.input.clear();
            state.selected_suggestion = 0;
            state.focus_input_next_frame = true;
        } else if let Some(s) = suggestions.get(state.selected_suggestion) {
            let line = s.insert_text.trim().to_string();
            execute_gm_command(
                state,
                gizmos,
                host,
                selected_entity,
                &bookmarks,
                &line,
                actions,
            );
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
                .stroke(Stroke::new(1.5, theme::ACCENT_BLUE))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(panel_w);

                    // ── Header Bar with Quick Gizmo Status Pill ──
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(t("gm_console.header_title") /* GM Command Console (~) */)
                                .strong()
                                .size(12.5)
                                .color(theme::ACCENT_BLUE),
                        );
                        ui.separator();

                        let giz_col = if gizmos.runtime_enabled {
                            theme::PLAY_GREEN
                        } else {
                            theme::TEXT_MUTED
                        };
                        if ui
                            .small_button(
                                RichText::new(if gizmos.runtime_enabled {
                                    t("gm_console.show_gizmos_on") /* showGizmos: ON */
                                } else {
                                    t("gm_console.show_gizmos_off") /* showGizmos: OFF */
                                })
                                .monospace()
                                .color(giz_col),
                            )
                            .clicked()
                        {
                            execute_gm_command(
                                state,
                                gizmos,
                                host,
                                selected_entity,
                                &bookmarks,
                                "showGizmos toggle",
                                actions,
                            );
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() {
                                state.close();
                            }
                            ui.label(
                                RichText::new(
                                    t("gm_console.hotkeys_hint") /* Tab Complete · ↑↓ Select · Alt+↑↓ History · Enter Run · ~/Esc Close */,
                                )
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                            );
                        });
                    });

                    ui.add_space(6.0);

                    // ── Command Input Line ──
                    let input_id = egui::Id::new("splax_gm_console_input_box");
                    let resp = ui
                        .horizontal(|ui| {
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
                                .hint_text(
                                    t("gm_console.input_hint") /* Type GM command or CVar (e.g. showGizmos, tpZone, entities, timeScale 0.5)... */,
                                )
                                .lock_focus(true);
                            let r = ui.add(te);
                            if ui
                                .button(RichText::new(t("gm_console.run_btn") /* Run */).strong())
                                .clicked()
                            {
                                let line = state.input.clone();
                                execute_gm_command(
                                    state,
                                    gizmos,
                                    host,
                                    selected_entity,
                                    &bookmarks,
                                    &line,
                                    actions,
                                );
                                state.input.clear();
                                state.selected_suggestion = 0;
                                state.focus_input_next_frame = true;
                            }
                            r
                        })
                        .inner;

                    if resp.changed() {
                        // Strip stray backquote/tilde if OS/IME injected one into the text box
                        if state.input.contains('`') || state.input.contains('~') {
                            state.input.retain(|c| c != '`' && c != '~');
                        }
                        state.selected_suggestion = 0;
                        state.history_cursor = None;
                    }
                    if state.focus_input_next_frame {
                        resp.request_focus();
                        if let Some(mut ts) = egui::TextEdit::load_state(ctx, input_id) {
                            let ccursor = egui::text::CCursor::new(state.input.chars().count());
                            ts.cursor
                                .set_char_range(Some(egui::text::CCursorRange::one(ccursor)));
                            ts.store(ctx, input_id);
                        }
                        state.focus_input_next_frame = false;
                    }

                    // ── IDE-Style Code Autocomplete Dropdown ──
                    if !suggestions.is_empty() && state.history_cursor.is_none() {
                        ui.add_space(4.0);
                        egui::Frame::NONE
                            .fill(Color32::from_rgb(18, 23, 34))
                            .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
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
                                                            .color(Color32::from_rgb(
                                                                156, 174, 206,
                                                            )),
                                                    );
                                                }
                                                if let Some(is_on) = s.toggle_badge {
                                                    ui.label(
                                                        RichText::new(if is_on {
                                                            "[ON]"
                                                        } else {
                                                            "[OFF]"
                                                        })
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
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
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
                                    if !ins.ends_with(' ') {
                                        execute_gm_command(
                                            state,
                                            gizmos,
                                            host,
                                            selected_entity,
                                            &bookmarks,
                                            &ins,
                                            actions,
                                        );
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
                            .max_height(145.0)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gm_autocomplete_fuzzy_bookmarks_categories_and_cvars() {
        let gizmos = GizmoSystem::default();
        let cvars = CVarRegistry::with_builtin_engine_cvars();
        let bookmarks = vec![TeleportBookmarkDef {
            key: "plaza".into(),
            label: "Central Plaza".into(),
            pos: [4.0, 0.2, -3.0],
            yaw_deg: None,
            scene: None,
        }];

        // Fuzzy & camelCase match for showGizmos and legacy typo alias showGzimos
        let s1 = build_gm_suggestions(&gizmos, &cvars, "sg", &bookmarks);
        assert!(s1.iter().any(|s| s.display_name == "showGizmos"));

        let s_alias = build_gm_suggestions(&gizmos, &cvars, "showGzimos", &bookmarks);
        assert_eq!(
            s_alias.first().map(|s| s.display_name.as_str()),
            Some("showGizmos")
        );

        // No legacy element or physics commands present
        let s_all = build_gm_suggestions(&gizmos, &cvars, "", &bookmarks);
        assert!(!s_all.iter().any(|s| s.display_name.contains("Element")));
        assert!(!s_all.iter().any(|s| s.display_name == "spawnRigid"));
        assert!(!s_all.iter().any(|s| s.display_name == "pourWater"));
        assert!(!s_all.iter().any(|s| s.display_name == "setSpeed"));

        // Argument autocomplete for showGizmos includes flags + GizmoCategory keys
        let s_giz = build_gm_suggestions(&gizmos, &cvars, "showGizmos ", &bookmarks);
        assert!(s_giz.iter().any(|s| s.insert_text == "showGizmos on"));
        assert!(s_giz.iter().any(|s| s.insert_text == "showGizmos triggers"));
        assert!(s_giz.iter().any(|s| s.insert_text == "showGizmos gameplay"));

        // Dynamic bookmark autocomplete for tpZone
        let s_tp = build_gm_suggestions(&gizmos, &cvars, "tpZone ", &bookmarks);
        assert!(s_tp.iter().any(|s| s.insert_text == "tpZone spawn"));
        assert!(s_tp.iter().any(|s| s.insert_text == "tpZone plaza"));

        // Built-in CVar passthrough autocomplete
        let s_cvar = build_gm_suggestions(&gizmos, &cvars, "r.debug", &bookmarks);
        assert!(s_cvar.iter().any(|s| s.display_name == "r.debug_view"));
    }

    #[test]
    fn gm_history_navigation_deduplication_and_exit_play_cleanup() {
        let mut st = GmConsoleState::default();
        st.record_history("showGizmos on");
        st.record_history("showGizmos on"); // deduplicated consecutive
        st.record_history("camera");
        assert_eq!(st.history.len(), 2);

        assert!(st.history_prev());
        assert_eq!(st.input, "camera");
        assert!(st.history_prev());
        assert_eq!(st.input, "showGizmos on");
        assert!(st.history_next());
        assert_eq!(st.input, "camera");
        assert!(st.history_next());
        assert_eq!(st.input, "");
        assert_eq!(st.history_cursor, None);

        // Ring cap on output log
        for i in 0..(MAX_GM_LOG + 10) {
            st.push_log(GmLogKind::Info, format!("line {i}"));
        }
        assert_eq!(st.output.len(), MAX_GM_LOG);

        // Play -> Edit cleanup
        st.open = true;
        st.input = "tp 1 2 3".into();
        st.on_exit_play();
        assert!(!st.open);
        assert!(st.input.is_empty());
        assert_eq!(st.history_cursor, None);
    }

    #[test]
    fn parse_bool_toggle_handles_all_variants() {
        assert_eq!(parse_bool_toggle(None, false), Ok(true));
        assert_eq!(parse_bool_toggle(Some("toggle"), true), Ok(false));
        assert_eq!(parse_bool_toggle(Some("1"), false), Ok(true));
        assert_eq!(parse_bool_toggle(Some("0"), true), Ok(false));
        assert_eq!(parse_bool_toggle(Some("开"), false), Ok(true));
        assert_eq!(parse_bool_toggle(Some("关"), true), Ok(false));
        assert!(parse_bool_toggle(Some("maybe"), false).is_err());
    }

    #[test]
    fn execute_gm_commands_end_to_end_on_pure_cpu_world() {
        use engine_ecs::world::{EntityBlueprint, SceneMeta};

        let mut world = GameWorld::new(SceneMeta {
            name: "gm_test".into(),
            ..Default::default()
        });
        let hero = world.spawn_blueprint(EntityBlueprint {
            name: "Hero".into(),
            transform: Transform {
                pos: [1.0, 0.5, 2.0],
                ..Default::default()
            },
            ..Default::default()
        });
        if let Some(he) = world.hecs_entity(hero) {
            let _ = world.ecs.insert_one(he, CharacterControllerComp::default());
        }
        let trig = world.spawn_blueprint(EntityBlueprint {
            name: "GoalTrigger".into(),
            transform: Transform {
                pos: [5.0, 1.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        if let Some(te) = world.hecs_entity(trig) {
            let _ = world.ecs.insert_one(te, TriggerVolumeComp::default());
        }
        world.rebuild_children_and_transforms();

        let mut st = GmConsoleState::default();
        let mut gizmos = GizmoSystem::default();
        let cvars = CVarRegistry::with_builtin_engine_cvars();
        let cam = engine_core::camera::OrbitCamera::new_isometric();
        let bookmarks = vec![TeleportBookmarkDef {
            key: "plaza".into(),
            label: "Central Plaza".into(),
            pos: [10.0, 0.2, -3.0],
            yaw_deg: None,
            scene: None,
        }];
        let mut act = GmDeferredActions::default();

        let run = |line: &str,
                       st: &mut GmConsoleState,
                       giz: &mut GizmoSystem,
                       act: &mut GmDeferredActions| {
            execute_gm_command_core(
                st,
                giz,
                &world,
                &cvars,
                &cam,
                false,
                None,
                None,
                None,
                [1.0, 0.5, 2.0],
                &bookmarks,
                line,
                act,
            );
        };

        // showGizmos global & category toggles + legacy typo alias
        run("showGzimos on", &mut st, &mut gizmos, &mut act);
        assert!(gizmos.runtime_enabled);
        run("showGizmos triggers off", &mut st, &mut gizmos, &mut act);
        assert!(!gizmos.runtime_filter.is_enabled(GizmoCategory::Triggers));
        assert_eq!(act.sync_gizmo_cvar.last(), Some(&(GizmoCategory::Triggers, false)));
        run("showGizmos off", &mut st, &mut gizmos, &mut act);
        assert!(!gizmos.runtime_enabled);

        // tp valid & invalid NaN coordinates
        run("tp 3.5 1.0 -2.0", &mut st, &mut gizmos, &mut act);
        assert_eq!(act.teleport, Some((hero, [3.5, 1.0, -2.0])));
        act.teleport = None;
        run("tp NaN 0 0", &mut st, &mut gizmos, &mut act);
        assert!(act.teleport.is_none());
        assert_eq!(st.output.back().map(|e| e.kind), Some(GmLogKind::Error));

        // tpZone bookmark & spawn
        run("tpZone plaza", &mut st, &mut gizmos, &mut act);
        assert_eq!(act.teleport, Some((hero, [10.0, 0.2, -3.0])));
        run("tpZone spawn", &mut st, &mut gizmos, &mut act);
        assert_eq!(act.teleport, Some((hero, [1.0, 0.5, 2.0])));

        // timeScale clamping & reload
        run("timeScale 0.25", &mut st, &mut gizmos, &mut act);
        assert_eq!(act.set_time_scale, Some(0.25));
        run("reload", &mut st, &mut gizmos, &mut act);
        assert!(act.reload_play);

        // Read-only queries: entities, triggers, camera
        run("entities Hero", &mut st, &mut gizmos, &mut act);
        assert!(st.output.iter().any(|l| l.text.contains("Hero")));
        run("triggers", &mut st, &mut gizmos, &mut act);
        assert!(st.output.iter().any(|l| l.text.contains("GoalTrigger")));
        run("camera", &mut st, &mut gizmos, &mut act);
        assert!(st.output.iter().any(|l| l.text.contains("Camera:")));

        // CVar passthrough
        run("r.debug_view normals", &mut st, &mut gizmos, &mut act);
        assert!(act.cvar_lines.iter().any(|l| l == "r.debug_view normals"));
    }
}
