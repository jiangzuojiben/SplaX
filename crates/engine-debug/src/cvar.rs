//! Unreal/Quake-style typed Console Variables (`CVarRegistry`) & interactive command parser.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum CVarValue {
    Bool(bool),
    Int(i64),
    Float(f32),
    String(String),
}

impl CVarValue {
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Int(i) => Some(*i != 0),
            Self::Float(f) => Some(f.abs() > 1e-6),
            Self::String(s) => {
                let t = s.trim();
                if t == "1"
                    || t.eq_ignore_ascii_case("true")
                    || t.eq_ignore_ascii_case("on")
                    || t.eq_ignore_ascii_case("yes")
                {
                    Some(true)
                } else if t == "0"
                    || t.eq_ignore_ascii_case("false")
                    || t.eq_ignore_ascii_case("off")
                    || t.eq_ignore_ascii_case("no")
                {
                    Some(false)
                } else {
                    None
                }
            }
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Float(f) if f.is_finite() => Some(*f as i64),
            Self::Float(_) => None,
            Self::Bool(b) => Some(if *b { 1 } else { 0 }),
            Self::String(s) => s.trim().parse::<i64>().ok(),
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(f) if f.is_finite() => Some(*f),
            Self::Float(_) => None,
            Self::Int(i) => Some(*i as f32),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::String(s) => s.trim().parse::<f32>().ok().filter(|v| v.is_finite()),
        }
    }

    pub fn as_string(&self) -> String {
        match self {
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => format!("{f:.4}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string(),
            Self::String(s) => s.clone(),
        }
    }

    /// Parse a CLI/console string token preserving the target CVar's existing type.
    pub fn parse_for_template(&self, token: &str) -> Result<Self, String> {
        let t = token.trim();
        match self {
            Self::Bool(_) => match t.to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => Ok(Self::Bool(true)),
                "0" | "false" | "off" | "no" => Ok(Self::Bool(false)),
                _ => Err(format!("Expected boolean (true/false/1/0), got '{t}'")),
            },
            Self::Int(_) => t
                .parse::<i64>()
                .map(Self::Int)
                .map_err(|_| format!("Expected integer, got '{t}'")),
            Self::Float(_) => t
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .map(Self::Float)
                .ok_or_else(|| format!("Expected finite float, got '{t}'")),
            Self::String(_) => Ok(Self::String(t.trim_matches('"').to_string())),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CVarFlags {
    #[serde(default)]
    pub read_only: bool,
    /// Blocked in shipping builds unless `allow_cheats` is explicitly enabled.
    #[serde(default)]
    pub cheat: bool,
    /// Persisted to `user://debug_cvars.ron` when saving overrides.
    #[serde(default)]
    pub archive: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CVarEntry {
    pub name: String,
    pub value: CVarValue,
    pub default_value: CVarValue,
    pub help: String,
    #[serde(default)]
    pub flags: CVarFlags,
    #[serde(default)]
    pub min_num: Option<f64>,
    #[serde(default)]
    pub max_num: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ConsoleExecResult {
    pub ok: bool,
    pub output: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed_cvar: Option<String>,
}

/// Persisted archive CVar overrides (`user://debug_cvars.ron`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CVarArchive {
    pub values: BTreeMap<String, CVarValue>,
}

/// Central CVar store & interactive console command interpreter.
#[derive(Clone, Debug)]
pub struct CVarRegistry {
    entries: BTreeMap<String, CVarEntry>,
    pub shipping_mode: bool,
    pub allow_cheats_in_shipping: bool,
    pub dirty_cvars: Vec<String>,
}

impl Default for CVarRegistry {
    fn default() -> Self {
        Self::with_builtin_engine_cvars()
    }
}

impl CVarRegistry {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            shipping_mode: false,
            allow_cheats_in_shipping: false,
            dirty_cvars: Vec::new(),
        }
    }

    pub fn with_builtin_engine_cvars() -> Self {
        let mut r = Self::new();
        let archive = CVarFlags {
            archive: true,
            ..Default::default()
        };
        let cheat = CVarFlags {
            cheat: true,
            ..Default::default()
        };
        let cheat_archive = CVarFlags {
            cheat: true,
            archive: true,
            ..Default::default()
        };

        // Logging CVars
        r.register("log.level", CVarValue::String("info".into()), "Global minimum log level (trace|debug|info|warn|error)", archive, None, None);
        r.register("log.file_enabled", CVarValue::Bool(true), "Enable rotating user://logs/splax.jsonl file sink", archive, None, None);

        // Rendering CVars
        r.register("r.debug_view", CVarValue::String("final".into()), "Active GPU DebugView (final|raw|normals|depth|kind|shadows|ao|gi|reflections|...)", CVarFlags::default(), None, None);
        r.register("r.pixel_scale", CVarValue::Int(2), "Pixel art upscaling factor (1..=6)", archive, Some(1.0), Some(6.0));
        r.register("r.style_preset", CVarValue::String("stylized_pbr_pixel".into()), "Active render style preset (none|pixel|oil|impasto|watercolor)", archive, None, None);

        // Studio Debug Draw CVars (2B: Studio viewport only)
        r.register("debug.draw", CVarValue::Bool(true), "Master toggle for 3D DebugDraw primitives in Studio viewport", archive, None, None);
        r.register("debug.draw.kcc", CVarValue::Bool(false), "Auto-draw KCC capsule & velocity vector in Studio viewport", archive, None, None);
        r.register("debug.draw.nav", CVarValue::Bool(false), "Auto-draw NavAgent active path & goal in Studio viewport", archive, None, None);
        r.register("debug.draw.triggers", CVarValue::Bool(false), "Auto-draw TriggerVolume wireframes in Studio viewport", archive, None, None);
        r.register("debug.draw.audio", CVarValue::Bool(false), "Auto-draw AudioSource attenuation radii in Studio viewport", archive, None, None);
        r.register("debug.draw.volumes", CVarValue::Bool(false), "Auto-draw VolumeComp bounding boxes in Studio viewport", archive, None, None);
        r.register("debug.draw.camera", CVarValue::Bool(true), "Show Camera-category 3D DebugDraw primitives in Studio viewport", archive, None, None);

        // Simulation / Time / Profiler CVars
        r.register("time.scale", CVarValue::Float(1.0), "Play-mode simulation time scale (0.05..=4.0, cheat)", cheat, Some(0.05), Some(4.0));
        r.register("sim.pause", CVarValue::Bool(false), "Pause Play-mode simulation ticks", cheat, None, None);
        r.register("prof.enabled", CVarValue::Bool(true), "Enable per-stage CPU FrameProfiler sampling", archive, None, None);
        r.register("debug.cheats", CVarValue::Bool(false), "Allow cheat CVars in shipping mode (requires project allowlist)", cheat_archive, None, None);

        r
    }

    pub fn register(
        &mut self,
        name: impl Into<String>,
        default_value: CVarValue,
        help: impl Into<String>,
        flags: CVarFlags,
        min_num: Option<f64>,
        max_num: Option<f64>,
    ) {
        let name = name.into().to_ascii_lowercase();
        self.entries.insert(
            name.clone(),
            CVarEntry {
                name,
                value: default_value.clone(),
                default_value,
                help: help.into(),
                flags,
                min_num,
                max_num,
            },
        );
    }

    pub fn get(&self, name: &str) -> Option<&CVarEntry> {
        if !name
            .bytes()
            .any(|b| !b.is_ascii() || b.is_ascii_uppercase() || b.is_ascii_whitespace())
        {
            self.entries.get(name)
        } else {
            self.entries.get(&name.trim().to_ascii_lowercase())
        }
    }

    pub fn get_bool(&self, name: &str, fallback: bool) -> bool {
        self.get(name)
            .and_then(|e| e.value.as_bool())
            .unwrap_or(fallback)
    }

    pub fn get_i64(&self, name: &str, fallback: i64) -> i64 {
        self.get(name)
            .and_then(|e| e.value.as_i64())
            .unwrap_or(fallback)
    }

    pub fn get_f32(&self, name: &str, fallback: f32) -> f32 {
        self.get(name)
            .and_then(|e| e.value.as_f32())
            .unwrap_or(fallback)
    }

    pub fn get_string(&self, name: &str) -> Option<String> {
        self.get(name).map(|e| e.value.as_string())
    }

    pub fn set(&mut self, name: &str, raw_value: CVarValue) -> Result<CVarValue, String> {
        let key = name.trim().to_ascii_lowercase();
        let Some(entry) = self.entries.get_mut(&key) else {
            return Err(format!("Unknown CVar '{name}'"));
        };
        if entry.flags.read_only {
            return Err(format!("CVar '{key}' is read-only"));
        }
        if entry.flags.cheat && self.shipping_mode && !self.allow_cheats_in_shipping {
            return Err(format!(
                "CVar '{key}' is blocked in shipping mode (cheat flag)"
            ));
        }
        let coerced = match (&entry.default_value, raw_value) {
            (CVarValue::Bool(_), v) => CVarValue::Bool(
                v.as_bool()
                    .ok_or_else(|| format!("CVar '{key}' expects boolean"))?,
            ),
            (CVarValue::Int(_), v) => {
                let mut i = v
                    .as_i64()
                    .ok_or_else(|| format!("CVar '{key}' expects integer"))?;
                if let Some(lo) = entry.min_num {
                    i = i.max(lo as i64);
                }
                if let Some(hi) = entry.max_num {
                    i = i.min(hi as i64);
                }
                CVarValue::Int(i)
            }
            (CVarValue::Float(_), v) => {
                let mut f = v
                    .as_f32()
                    .ok_or_else(|| format!("CVar '{key}' expects finite float"))?;
                if let Some(lo) = entry.min_num {
                    f = f.max(lo as f32);
                }
                if let Some(hi) = entry.max_num {
                    f = f.min(hi as f32);
                }
                CVarValue::Float(f)
            }
            (CVarValue::String(_), v) => CVarValue::String(v.as_string()),
        };
        entry.value = coerced.clone();
        if !self.dirty_cvars.contains(&key) {
            self.dirty_cvars.push(key);
        }
        Ok(coerced)
    }

    pub fn set_from_str(&mut self, name: &str, token: &str) -> Result<CVarValue, String> {
        let key = name.trim().to_ascii_lowercase();
        let template = self
            .entries
            .get(&key)
            .map(|e| e.default_value.clone())
            .ok_or_else(|| format!("Unknown CVar '{name}'"))?;
        let parsed = template.parse_for_template(token)?;
        self.set(&key, parsed)
    }

    pub fn reset_all(&mut self) {
        for (k, e) in &mut self.entries {
            if e.value != e.default_value {
                e.value = e.default_value.clone();
                if !self.dirty_cvars.contains(k) {
                    self.dirty_cvars.push(k.clone());
                }
            }
        }
    }

    pub fn drain_dirty(&mut self) -> Vec<String> {
        std::mem::take(&mut self.dirty_cvars)
    }

    pub fn list(&self, prefix: Option<&str>) -> Vec<CVarEntry> {
        let p = prefix.map(|s| s.trim().to_ascii_lowercase());
        self.entries
            .values()
            .filter(|e| {
                p.as_deref()
                    .map(|pre| pre.is_empty() || e.name.starts_with(pre) || e.name.contains(pre))
                    .unwrap_or(true)
            })
            .cloned()
            .collect()
    }

    pub fn export_archive(&self) -> CVarArchive {
        let mut values = BTreeMap::new();
        for (k, e) in &self.entries {
            if e.flags.archive && e.value != e.default_value {
                values.insert(k.clone(), e.value.clone());
            }
        }
        CVarArchive { values }
    }

    pub fn import_archive(&mut self, archive: &CVarArchive) {
        for (k, v) in &archive.values {
            let _ = self.set(k, v.clone());
        }
    }

    pub fn save_archive_ron(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(&self.export_archive(), ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed serializing debug_cvars.ron: {e}"))
    }

    pub fn load_archive_ron(&mut self, text: &str) -> Result<(), String> {
        let arch = ron::from_str::<CVarArchive>(text)
            .or_else(|r| serde_json::from_str::<CVarArchive>(text).map_err(|j| format!("RON: {r}; JSON: {j}")))?;
        self.import_archive(&arch);
        Ok(())
    }

    /// Parse & execute an interactive console line such as `"time.scale 0.25"`, `"r.debug_view normals"`,
    /// `"log.level debug"`, `"cvar.list r."`, `"cvar.reset"`, or `"help"`.
    pub fn execute_line(&mut self, line: &str) -> ConsoleExecResult {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return ConsoleExecResult {
                ok: true,
                output: String::new(),
                changed_cvar: None,
            };
        }
        let mut parts = trimmed.split_whitespace();
        let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
        let rest: Vec<&str> = parts.collect();

        match cmd.as_str() {
            "help" => {
                let names: Vec<String> = self.entries.keys().cloned().collect();
                ConsoleExecResult {
                    ok: true,
                    output: format!(
                        "Commands: help | cvar.list [prefix] | cvar.reset | <cvar> [value]\nCVars ({}): {}",
                        names.len(),
                        names.join(", ")
                    ),
                    changed_cvar: None,
                }
            }
            "cvar.list" | "list" => {
                let prefix = rest.first().copied();
                let items = self.list(prefix);
                let lines: Vec<String> = items
                    .iter()
                    .map(|e| format!("{} = {}  ({})", e.name, e.value.as_string(), e.help))
                    .collect();
                ConsoleExecResult {
                    ok: true,
                    output: lines.join("\n"),
                    changed_cvar: None,
                }
            }
            "cvar.reset" | "reset" => {
                self.reset_all();
                ConsoleExecResult {
                    ok: true,
                    output: "Reset all CVars to default values".into(),
                    changed_cvar: None,
                }
            }
            _ => {
                if let Some(entry) = self.entries.get(&cmd) {
                    if rest.is_empty() {
                        ConsoleExecResult {
                            ok: true,
                            output: format!(
                                "{} = {} (default: {}) — {}",
                                entry.name,
                                entry.value.as_string(),
                                entry.default_value.as_string(),
                                entry.help
                            ),
                            changed_cvar: None,
                        }
                    } else {
                        let val_str = rest.join(" ");
                        match self.set_from_str(&cmd, &val_str) {
                            Ok(new_v) => ConsoleExecResult {
                                ok: true,
                                output: format!("{cmd} = {}", new_v.as_string()),
                                changed_cvar: Some(cmd),
                            },
                            Err(e) => ConsoleExecResult {
                                ok: false,
                                output: e,
                                changed_cvar: None,
                            },
                        }
                    }
                } else {
                    ConsoleExecResult {
                        ok: false,
                        output: format!("Unknown console command or CVar '{cmd}'. Type 'help'."),
                        changed_cvar: None,
                    }
                }
            }
        }
    }
}
