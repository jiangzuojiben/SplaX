use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const PROJECT_MANIFEST_FILENAME: &str = "splax.project.ron";
pub const PROJECT_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const ENGINE_VERSION_STR: &str = env!("CARGO_PKG_VERSION");

fn default_schema_version() -> u32 {
    PROJECT_MANIFEST_SCHEMA_VERSION
}
fn default_engine_version() -> String {
    format!("^{ENGINE_VERSION_STR}")
}
fn default_project_name() -> String {
    "UntitledSplaXGame".to_string()
}
fn default_startup_scene() -> String {
    "res://scenes/main.ron".to_string()
}
fn default_window_w() -> u32 {
    1280
}
fn default_window_h() -> u32 {
    720
}
fn default_true() -> bool {
    true
}
fn default_memory_limit_mb() -> u32 {
    64
}
fn default_audio_backend() -> String {
    "auto".to_string()
}

/// Standalone `splax-player` window configuration loaded from `splax.project.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindowConfig {
    #[serde(default = "default_project_name")]
    pub title: String,
    #[serde(default = "default_window_w")]
    pub width: u32,
    #[serde(default = "default_window_h")]
    pub height: u32,
    #[serde(default = "default_true")]
    pub resizable: bool,
    #[serde(default)]
    pub fullscreen: bool,
    #[serde(default)]
    pub icon: Option<String>,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: default_project_name(),
            width: default_window_w(),
            height: default_window_h(),
            resizable: true,
            fullscreen: false,
            icon: None,
        }
    }
}

/// Standard project subdirectory layout relative to the project root (`res://`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectPaths {
    #[serde(default = "default_scenes_dir")]
    pub scenes: String,
    #[serde(default = "default_scripts_dir")]
    pub scripts: String,
    #[serde(default = "default_assets_dir")]
    pub assets: String,
    #[serde(default = "default_prefabs_dir")]
    pub prefabs: String,
    #[serde(default = "default_palettes_dir")]
    pub palettes: String,
    #[serde(default = "default_audio_dir")]
    pub audio: String,
    #[serde(default = "default_input_dir")]
    pub input: String,
    #[serde(default = "default_plugins_dir")]
    pub plugins: String,
}

fn default_scenes_dir() -> String {
    "scenes".to_string()
}
fn default_scripts_dir() -> String {
    "scripts".to_string()
}
fn default_assets_dir() -> String {
    "assets".to_string()
}
fn default_prefabs_dir() -> String {
    "prefabs".to_string()
}
fn default_palettes_dir() -> String {
    "palettes".to_string()
}
fn default_audio_dir() -> String {
    "audio".to_string()
}
fn default_input_dir() -> String {
    "input".to_string()
}
fn default_plugins_dir() -> String {
    "plugins".to_string()
}

impl Default for ProjectPaths {
    fn default() -> Self {
        Self {
            scenes: default_scenes_dir(),
            scripts: default_scripts_dir(),
            assets: default_assets_dir(),
            prefabs: default_prefabs_dir(),
            palettes: default_palettes_dir(),
            audio: default_audio_dir(),
            input: default_input_dir(),
            plugins: default_plugins_dir(),
        }
    }
}

/// Data-driven Input Action Map (replaces hardcoded WASD/Space/Shift in Rust).
/// Maps logical action names (e.g. `"move_forward"`, `"jump"`, `"interact"`, `"attack"`) to key/mouse tokens.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputActionMap {
    #[serde(default)]
    pub actions: BTreeMap<String, Vec<String>>,
}

impl Default for InputActionMap {
    fn default() -> Self {
        let mut actions = BTreeMap::new();
        actions.insert(
            "move_forward".into(),
            vec!["w".into(), "up".into(), "arrowup".into()],
        );
        actions.insert(
            "move_back".into(),
            vec!["s".into(), "down".into(), "arrowdown".into()],
        );
        actions.insert(
            "move_left".into(),
            vec!["a".into(), "left".into(), "arrowleft".into()],
        );
        actions.insert(
            "move_right".into(),
            vec!["d".into(), "right".into(), "arrowright".into()],
        );
        actions.insert("jump".into(), vec!["space".into()]);
        actions.insert(
            "sprint".into(),
            vec!["shift".into(), "shiftleft".into(), "shiftright".into()],
        );
        actions.insert("interact".into(), vec!["e".into()]);
        actions.insert("primary_fire".into(), vec!["mouse_left".into()]);
        actions.insert("secondary_fire".into(), vec!["mouse_right".into()]);
        actions.insert("pause".into(), vec!["escape".into()]);
        Self { actions }
    }
}

impl InputActionMap {
    pub fn keys_for(&self, action: &str) -> &[String] {
        self.actions.get(action).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn is_any_active(&self, action: &str, active_keys: &std::collections::HashSet<String>) -> bool {
        self.keys_for(action)
            .iter()
            .any(|k| active_keys.contains(k.as_str()) || active_keys.contains(&k.to_ascii_lowercase()))
    }
}

/// Data-driven GameplayCue -> Audio/Wwise event route (replaces hardcoded `dispatch_gameplay_cue_audio` rules).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioCueRoute {
    /// Exact tag or case-insensitive prefix/substring match (e.g. `"Cue.Footstep"`, `"Cue.Combat.Fireball"`).
    pub cue_pattern: String,
    /// Target Wwise / Native Audio event to post (e.g. `"Play_Footstep"`, `"Play_Fireball"`).
    pub event_name: String,
    /// Optional Wwise Switch group to populate from surface material probe (e.g. `"Surface"`).
    #[serde(default)]
    pub surface_switch_group: Option<String>,
}

/// Data-driven RTPC modulation binding for Native Wwise emulation (replaces hardcoded `PlayerSpeed`/`FireIntensity`/`MasterVolume`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RtpcBindingDef {
    pub rtpc_name: String,
    /// Target bus name (when `property == "bus_volume_db"`) or event substring filter.
    pub target: String,
    /// Property to modulate: `"bus_volume_db"` | `"event_pitch"` | `"event_volume_db"`.
    pub property: String,
    #[serde(default)]
    pub in_min: f32,
    #[serde(default = "default_one")]
    pub in_max: f32,
    #[serde(default)]
    pub out_min: f32,
    #[serde(default = "default_one")]
    pub out_max: f32,
}

fn default_one() -> f32 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectAudioConfig {
    #[serde(default = "default_audio_backend")]
    pub backend: String,
    #[serde(default)]
    pub soundbanks_root: String,
    #[serde(default)]
    pub manifest_path: Option<String>,
    #[serde(default)]
    pub cue_routing: Vec<AudioCueRoute>,
    #[serde(default)]
    pub rtpc_bindings: Vec<RtpcBindingDef>,
}

impl Default for ProjectAudioConfig {
    fn default() -> Self {
        Self {
            backend: default_audio_backend(),
            soundbanks_root: "res://audio/GeneratedSoundBanks".to_string(),
            manifest_path: None,
            cue_routing: Vec::new(),
            rtpc_bindings: Vec::new(),
        }
    }
}

/// Luau scripting, Godot-style Autoload singletons & sandbox security configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectScriptConfig {
    /// Global Autoload singleton script module paths (persist across `ctx.scene.load()`).
    #[serde(default)]
    pub autoloads: Vec<String>,
    /// Global GameplayCue handler module paths (replaces hardcoded `"cues/combat_cues"`).
    #[serde(default)]
    pub cue_handlers: Vec<String>,
    /// Strict Luau VM memory cap in MiB (prevents OOM crashes in closed-source host).
    #[serde(default = "default_memory_limit_mb")]
    pub memory_limit_mb: u32,
    /// Deterministic PRNG seed for `math.randomseed()` on every Play reset (`None` = default 0xC0DEC1A0).
    #[serde(default)]
    pub deterministic_seed: Option<u64>,
    /// Optional `.luaurc`-style require aliases (e.g. `"@game" -> "scripts"`).
    #[serde(default)]
    pub require_aliases: BTreeMap<String, String>,
}

impl Default for ProjectScriptConfig {
    fn default() -> Self {
        Self {
            autoloads: Vec::new(),
            cue_handlers: Vec::new(),
            memory_limit_mb: default_memory_limit_mb(),
            deterministic_seed: Some(0xC0DE_C1A0),
            require_aliases: BTreeMap::new(),
        }
    }
}

/// Lossless raw configuration fragment for `ProjectManifest::render_defaults` so L1 `engine-vfs`
/// stays strictly decoupled from L0.5 `engine-render-config` while L3 `engine-runtime` decodes
/// typed `RenderSettings` (preserving all RON enum variants such as `CustomLutDomain`) losslessly.
#[derive(Clone, Debug, PartialEq)]
pub enum RawRenderDefaults {
    /// Exact verbatim RON expression captured from `render_defaults: Some(<expr>)`.
    Ron(String),
    /// Exact JSON value captured from a JSON project manifest.
    Json(serde_json::Value),
}

/// Configurable engine-to-GAS/Chemistry/Anim conventions (zero hardcoded RPG strings in Rust!).
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema)]
pub struct GameplayConventions {
    #[serde(default = "default_move_speed_attr")]
    pub kcc_speed_attribute: String,
    #[serde(default = "default_immobile_tags")]
    pub kcc_immobile_tags: Vec<String>,
    /// Data-driven GAS tag -> KCC horizontal speed multiplier mappings (replaces hardcoded tag substring heuristics).
    #[serde(default = "default_slow_tags")]
    pub kcc_slow_tags: BTreeMap<String, f32>,
    #[serde(default = "default_anim_speed")]
    pub anim_param_speed: String,
    #[serde(default = "default_anim_grounded")]
    pub anim_param_grounded: String,
    #[serde(default = "default_anim_vertical_vel")]
    pub anim_param_vertical_vel: String,
    #[serde(default = "default_anim_moving")]
    pub anim_param_moving: String,
    #[serde(default = "default_true")]
    pub chemistry_auto_gas_tags: bool,
    #[serde(default = "default_true")]
    pub anim_notify_auto_terrain_trails: bool,
}

fn deserialize_present_slow_tags<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, f32>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    BTreeMap::<String, f32>::deserialize(deserializer).map(Some)
}

impl<'de> Deserialize<'de> for GameplayConventions {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(default = "default_move_speed_attr")]
            kcc_speed_attribute: String,
            #[serde(default = "default_immobile_tags")]
            kcc_immobile_tags: Vec<String>,
            #[serde(default, deserialize_with = "deserialize_present_slow_tags")]
            kcc_slow_tags: Option<BTreeMap<String, f32>>,
            #[serde(default = "default_anim_speed")]
            anim_param_speed: String,
            #[serde(default = "default_anim_grounded")]
            anim_param_grounded: String,
            #[serde(default = "default_anim_vertical_vel")]
            anim_param_vertical_vel: String,
            #[serde(default = "default_anim_moving")]
            anim_param_moving: String,
            #[serde(default = "default_true")]
            chemistry_auto_gas_tags: bool,
            #[serde(default = "default_true")]
            anim_notify_auto_terrain_trails: bool,
        }
        let wire = Wire::deserialize(deserializer)?;
        let (kcc_immobile_tags, kcc_slow_tags) = match wire.kcc_slow_tags {
            // Explicit modern config: preserve author's exact immobile & slow tag maps verbatim!
            Some(explicit_slow) => (wire.kcc_immobile_tags, explicit_slow),
            // Legacy manifest without `kcc_slow_tags`: migrate legacy default Frozen tags from
            // `kcc_immobile_tags` into `kcc_slow_tags` (0.45x) so persisted legacy projects keep
            // 45% movement speed instead of becoming fully immobile!
            None => {
                let mut slow = default_slow_tags();
                let mut immobile = Vec::with_capacity(wire.kcc_immobile_tags.len());
                for tag in wire.kcc_immobile_tags {
                    if tag == "State.Debuff.Frozen" || tag == "State.Frozen" {
                        slow.entry(tag).or_insert(0.45);
                    } else {
                        immobile.push(tag);
                    }
                }
                (immobile, slow)
            }
        };
        Ok(Self {
            kcc_speed_attribute: wire.kcc_speed_attribute,
            kcc_immobile_tags,
            kcc_slow_tags,
            anim_param_speed: wire.anim_param_speed,
            anim_param_grounded: wire.anim_param_grounded,
            anim_param_vertical_vel: wire.anim_param_vertical_vel,
            anim_param_moving: wire.anim_param_moving,
            chemistry_auto_gas_tags: wire.chemistry_auto_gas_tags,
            anim_notify_auto_terrain_trails: wire.anim_notify_auto_terrain_trails,
        })
    }
}

fn default_move_speed_attr() -> String {
    "MoveSpeed".to_string()
}
fn default_immobile_tags() -> Vec<String> {
    vec![
        "State.Debuff.Stun".to_string(),
        "State.Movement.Rooted".to_string(),
    ]
}
fn default_slow_tags() -> BTreeMap<String, f32> {
    let mut map = BTreeMap::new();
    map.insert("State.Debuff.Frozen".to_string(), 0.45);
    map.insert("State.Frozen".to_string(), 0.45);
    map
}
fn default_anim_speed() -> String {
    "Speed".to_string()
}
fn default_anim_grounded() -> String {
    "Grounded".to_string()
}
fn default_anim_vertical_vel() -> String {
    "VerticalVel".to_string()
}
fn default_anim_moving() -> String {
    "Moving".to_string()
}

impl Default for GameplayConventions {
    fn default() -> Self {
        Self {
            kcc_speed_attribute: default_move_speed_attr(),
            kcc_immobile_tags: default_immobile_tags(),
            kcc_slow_tags: default_slow_tags(),
            anim_param_speed: default_anim_speed(),
            anim_param_grounded: default_anim_grounded(),
            anim_param_vertical_vel: default_anim_vertical_vel(),
            anim_param_moving: default_anim_moving(),
            chemistry_auto_gas_tags: true,
            anim_notify_auto_terrain_trails: true,
        }
    }
}

/// Shipping runtime policy for `splax-player`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ShippingConfig {
    /// Disable localhost IPC in shipping builds unless explicitly enabled (`--dev-ipc` overrides).
    #[serde(default)]
    pub ipc_enabled: bool,
    /// Disable filesystem hot-reload polling in shipping builds.
    #[serde(default)]
    pub hot_reload: bool,
    /// Disable editor free-orbit mouse camera hijack in `splax-player` (default `false` -> use game `CameraComp`!).
    #[serde(default)]
    pub free_orbit_camera: bool,
}

impl Default for ShippingConfig {
    fn default() -> Self {
        Self {
            ipc_enabled: false,
            hot_reload: false,
            free_orbit_camera: false,
        }
    }
}

fn default_log_level() -> String {
    "info".to_string()
}
fn default_max_log_mb() -> u32 {
    4
}

/// Unified logging, rotating JSONL file sink & shipping debug/cheat gate configuration (`splax.project.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectDebugConfig {
    /// Minimum log level (`"trace"` | `"debug"` | `"info"` | `"warn"` | `"error"`).
    #[serde(default = "default_log_level")]
    pub log_level: String,
    /// Enable automatic rotating JSONL log file (`user://logs/splax.jsonl`) in Studio & Player.
    #[serde(default = "default_true")]
    pub log_to_file: bool,
    /// Max size per rotated `.jsonl` log file in MiB (default 4 MiB × 3 files).
    #[serde(default = "default_max_log_mb")]
    pub max_log_file_mb: u32,
    /// Allow `cheat`-flagged CVars (e.g. `time.scale`) in shipping `.splaxpak` builds (default `false`).
    #[serde(default)]
    pub allow_cheats_in_shipping: bool,
}

impl Default for ProjectDebugConfig {
    fn default() -> Self {
        Self {
            log_level: default_log_level(),
            log_to_file: true,
            max_log_file_mb: default_max_log_mb(),
            allow_cheats_in_shipping: false,
        }
    }
}

/// Assetized VFX recipes & Contact Response Matrix configuration (`splax.project.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectVfxConfig {
    /// Optional VFS path to `.contacts.ron` matrix (blank projects stay silent when `None`).
    #[serde(default)]
    pub contact_matrix: Option<String>,
    /// Explicitly opt in to mounting the built-in starter contact matrix preset (`false` by default).
    #[serde(default)]
    pub use_starter_contact_matrix: bool,
    /// Optional `.vfx.ron` recipe URIs to preload on project open.
    #[serde(default)]
    pub preload_recipes: Vec<String>,
    #[serde(default = "default_max_vfx_particles")]
    pub max_particles: u32,
    #[serde(default = "default_max_contact_marks")]
    pub max_contact_marks: u32,
}

fn default_max_vfx_particles() -> u32 {
    8192
}
fn default_max_contact_marks() -> u32 {
    512
}

impl Default for ProjectVfxConfig {
    fn default() -> Self {
        Self {
            contact_matrix: None,
            use_starter_contact_matrix: false,
            preload_recipes: Vec::new(),
            max_particles: default_max_vfx_particles(),
            max_contact_marks: default_max_contact_marks(),
        }
    }
}

fn deserialize_ignored_render_defaults<'de, D>(
    deserializer: D,
) -> Result<Option<RawRenderDefaults>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _ = serde::de::IgnoredAny::deserialize(deserializer)?;
    Ok(None)
}

/// Canonical external game project manifest (`splax.project.ron`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ProjectManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default = "default_engine_version")]
    pub engine_version: String,
    #[serde(default = "default_project_name")]
    pub name: String,
    #[serde(default = "default_startup_scene")]
    pub startup_scene: String,
    #[serde(default)]
    pub window: WindowConfig,
    #[serde(default)]
    pub paths: ProjectPaths,
    #[serde(default)]
    pub input_actions: InputActionMap,
    /// Optional Enhanced Input configuration asset path (e.g. `"res://input/default.input.ron"`).
    /// When `None`, `input_actions` is automatically upgraded into a default `InputConfigAsset`.
    #[serde(default)]
    pub input_asset: Option<String>,
    #[serde(default)]
    pub audio: ProjectAudioConfig,
    #[serde(default)]
    pub scripts: ProjectScriptConfig,
    #[serde(default)]
    pub conventions: GameplayConventions,
    /// Raw project-level render defaults decoded into `RenderSettings` by L3 `engine-runtime`,
    /// keeping L1 `engine-vfs` completely decoupled from high-churn `engine-render-config` while
    /// preserving verbatim RON enum variants and JSON objects across load/save round-trips.
    #[serde(
        default,
        skip_serializing,
        deserialize_with = "deserialize_ignored_render_defaults"
    )]
    #[schemars(with = "Option<serde_json::Value>")]
    pub render_defaults: Option<RawRenderDefaults>,
    #[serde(default)]
    pub shipping: ShippingConfig,
    #[serde(default)]
    pub debug: ProjectDebugConfig,
    #[serde(default)]
    pub vfx: ProjectVfxConfig,
}

impl Default for ProjectManifest {
    fn default() -> Self {
        Self {
            schema_version: PROJECT_MANIFEST_SCHEMA_VERSION,
            engine_version: default_engine_version(),
            name: default_project_name(),
            startup_scene: default_startup_scene(),
            window: WindowConfig::default(),
            paths: ProjectPaths::default(),
            input_actions: InputActionMap::default(),
            input_asset: None,
            audio: ProjectAudioConfig::default(),
            scripts: ProjectScriptConfig::default(),
            conventions: GameplayConventions::default(),
            render_defaults: None,
            shipping: ShippingConfig::default(),
            debug: ProjectDebugConfig::default(),
            vfx: ProjectVfxConfig::default(),
        }
    }
}

impl ProjectManifest {
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read project manifest '{}': {e}", path.display()))?;
        Self::from_str_auto(&text, path)
    }

    pub fn from_str_auto(text: &str, path_hint: &Path) -> Result<Self, String> {
        let is_json = path_hint
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("json"))
            .unwrap_or(false)
            || text.trim_start().starts_with('{');
        let mut manifest: Self = if is_json {
            let mut m: Self = serde_json::from_str(text)
                .map_err(|e| format!("Invalid JSON project manifest: {e}"))?;
            if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(text)
            {
                if let Some(val) = map.get("render_defaults") {
                    if !val.is_null() {
                        m.render_defaults = Some(RawRenderDefaults::Json(val.clone()));
                    }
                }
            }
            m
        } else {
            let mut m: Self = ron::from_str(text)
                .map_err(|e| format!("Invalid RON project manifest: {e}"))?;
            if let Some(raw_inner) = extract_ron_option_field(text, "render_defaults") {
                if raw_inner.starts_with('"') {
                    if let Ok(json_str) = ron::from_str::<String>(&raw_inner) {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&json_str) {
                            m.render_defaults = Some(RawRenderDefaults::Json(val));
                        }
                    }
                } else {
                    m.render_defaults = Some(RawRenderDefaults::Ron(raw_inner));
                }
            }
            m
        };
        manifest.sanitize();
        Ok(manifest)
    }

    /// Serialize to compact RON while preserving `render_defaults` (both verbatim RON enums
    /// and format-tagged JSON payloads) losslessly — used by shipping `.splaxpak` cooking.
    pub fn to_ron_string(&self) -> Result<String, String> {
        let base = ron::to_string(self)
            .map_err(|e| format!("Failed to serialize splax.project.ron: {e}"))?;
        let text = self.splice_render_defaults_ron(base, false);
        ron::from_str::<serde::de::IgnoredAny>(&text)
            .map_err(|e| format!("Serialized compact splax.project.ron failed RON validation: {e}"))?;
        Ok(text)
    }

    /// Serialize to pretty-printed RON while preserving `render_defaults` losslessly.
    pub fn to_ron_string_pretty(&self) -> Result<String, String> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(6)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        let base = ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| format!("Failed to serialize splax.project.ron: {e}"))?;
        let text = self.splice_render_defaults_ron(base, true);
        ron::from_str::<serde::de::IgnoredAny>(&text)
            .map_err(|e| format!("Serialized splax.project.ron failed RON validation: {e}"))?;
        Ok(text)
    }

    fn splice_render_defaults_ron(&self, mut text: String, pretty: bool) -> String {
        if let Some(ref rd) = self.render_defaults {
            let raw_expr = match rd {
                RawRenderDefaults::Ron(s) => {
                    let clean = sanitize_extracted_ron_expr(s);
                    (!clean.is_empty()).then_some(clean)
                }
                // F03: Preserve JSON render_defaults losslessly across JSON -> save_ron -> load_from_path
                // by storing the compact JSON text inside a RON string literal (`Some("...")`), which
                // `from_str_auto` restores back to `RawRenderDefaults::Json(Value)`.
                RawRenderDefaults::Json(v) => serde_json::to_string(v)
                    .ok()
                    .and_then(|json_str| ron::to_string(&json_str).ok()),
            };
            if let Some(expr) = raw_expr {
                if let Some(last_paren) = text.rfind(')') {
                    let prefix = text[..last_paren].trim_end();
                    let needs_comma = !prefix.ends_with(',') && !prefix.ends_with('(');
                    if pretty {
                        let sep = if needs_comma { ",\n" } else { "\n" };
                        text = format!("{prefix}{sep}    render_defaults: Some({expr}),\n)\n");
                    } else {
                        let sep = if needs_comma { "," } else { "" };
                        text = format!("{prefix}{sep}render_defaults:Some({expr}))");
                    }
                }
            }
        }
        text
    }

    pub fn save_ron(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create dir '{}': {e}", parent.display()))?;
            }
        }
        let text = self.to_ron_string_pretty()?;
        std::fs::write(path, text)
            .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
    }

    pub fn sanitize(&mut self) {
        if self.schema_version == 0 {
            self.schema_version = PROJECT_MANIFEST_SCHEMA_VERSION;
        }
        if self.name.trim().is_empty() {
            self.name = default_project_name();
        }
        if self.window.title.trim().is_empty() {
            self.window.title = self.name.clone();
        }
        self.window.width = self.window.width.clamp(320, 7680);
        self.window.height = self.window.height.clamp(200, 4320);
        self.scripts.memory_limit_mb = self.scripts.memory_limit_mb.clamp(8, 2048);
    }
}

/// Scan a RON string literal (`"..."`, `b"..."`, `r"..."`, `r#"..."#`, `br"..."`, `br#"..."#`)
/// starting at `pos`, returning `Some(end_pos)` if a string literal starts there.
fn scan_ron_string_or_raw(bytes: &[u8], pos: usize) -> Option<usize> {
    let n = bytes.len();
    if pos >= n {
        return None;
    }
    // Standard `"..."`
    if bytes[pos] == b'"' {
        let mut p = pos + 1;
        while p < n {
            if bytes[p] == b'\\' {
                p = (p + 2).min(n);
            } else if bytes[p] == b'"' {
                return Some(p + 1);
            } else {
                p += 1;
            }
        }
        return Some(n);
    }
    // Byte string `b"..."`
    if bytes[pos] == b'b' && pos + 1 < n && bytes[pos + 1] == b'"' {
        return scan_ron_string_or_raw(bytes, pos + 1);
    }
    // Raw string `r#*"..."#*` or raw byte string `br#*"..."#*`
    let r_pos = if bytes[pos] == b'r' {
        Some(pos)
    } else if bytes[pos] == b'b' && pos + 1 < n && bytes[pos + 1] == b'r' {
        Some(pos + 1)
    } else {
        None
    };
    if let Some(rp) = r_pos {
        let mut p = rp + 1;
        let mut hashes = 0usize;
        while p < n && bytes[p] == b'#' {
            hashes += 1;
            p += 1;
        }
        if p < n && bytes[p] == b'"' {
            p += 1;
            while p < n {
                if bytes[p] == b'"' {
                    let mut h = 0usize;
                    let mut q = p + 1;
                    while h < hashes && q < n && bytes[q] == b'#' {
                        h += 1;
                        q += 1;
                    }
                    if h == hashes {
                        return Some(q);
                    }
                }
                p += 1;
            }
            return Some(n);
        }
    }
    None
}

fn scan_ron_char(bytes: &[u8], pos: usize) -> usize {
    let n = bytes.len();
    if pos < n && bytes[pos] == b'\'' {
        let mut p = pos + 1;
        while p < n {
            if bytes[p] == b'\\' {
                p = (p + 2).min(n);
            } else if bytes[p] == b'\'' {
                return p + 1;
            } else {
                p += 1;
            }
        }
        return n;
    }
    pos
}

/// Strip RON `//...` line comments and nested `/* ... */` block comments (respecting normal,
/// byte, raw, and char literals) and strip a single trailing comma at depth 0 (from `Some(expr,)`).
/// Guarantees the returned expression can be safely spliced into `Some({expr})` on a single line!
fn sanitize_extracted_ron_expr(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if let Some(end) = scan_ron_string_or_raw(bytes, i) {
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        if bytes[i] == b'\'' {
            let end = scan_ron_char(bytes, i);
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut cdepth = 1usize;
            while i + 1 < n && cdepth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    cdepth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    cdepth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        // Copy exact UTF-8 char
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    let trimmed = out.trim();
    // Handle `Some(<expr>,)` trailing comma at top level inside `Some(...)`
    if let Some(without_comma) = trimmed.strip_suffix(',') {
        without_comma.trim_end().to_string()
    } else {
        trimmed.to_string()
    }
}

/// Extract the exact verbatim RON inner expression of a top-level `Option<T>` struct field
/// (e.g. `render_defaults: Some((...))`, `render_defaults: Some /*note*/ ((...) // line\n ,) /*note*/`,
/// or `render_defaults: (...)`), preserving every enum variant and nested structure with
/// zero type erasure and full RON raw-string / char / comment / trailing-comma tolerance!
fn extract_ron_option_field(src: &str, field_name: &str) -> Option<String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut depth = 0i32;

    let skip_ws_and_comments = |mut pos: usize| -> usize {
        loop {
            while pos < n && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'/' {
                pos += 2;
                while pos < n && bytes[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                pos += 2;
                let mut cdepth = 1usize;
                while pos + 1 < n && cdepth > 0 {
                    if bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                        cdepth += 1;
                        pos += 2;
                    } else if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                        cdepth -= 1;
                        pos += 2;
                    } else {
                        pos += 1;
                    }
                }
                continue;
            }
            break;
        }
        pos
    };

    while i < n {
        i = skip_ws_and_comments(i);
        if i >= n {
            break;
        }
        if let Some(end) = scan_ron_string_or_raw(bytes, i) {
            i = end;
            continue;
        }
        if bytes[i] == b'\'' {
            i = scan_ron_char(bytes, i);
            continue;
        }
        match bytes[i] {
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth -= 1;
                i += 1;
            }
            c if depth == 1 && (c.is_ascii_alphabetic() || c == b'_') => {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &src[start..i];
                let after_ident = skip_ws_and_comments(i);
                if ident == field_name && after_ident < n && bytes[after_ident] == b':' {
                    let val_start = skip_ws_and_comments(after_ident + 1);
                    if val_start >= n {
                        return None;
                    }
                    // Check for leading `None` or `Some` identifier using true token boundaries
                    if (bytes[val_start].is_ascii_alphabetic() || bytes[val_start] == b'_')
                        && scan_ron_string_or_raw(bytes, val_start).is_none()
                    {
                        let mut id_end = val_start;
                        while id_end < n
                            && (bytes[id_end].is_ascii_alphanumeric() || bytes[id_end] == b'_')
                        {
                            id_end += 1;
                        }
                        let head_ident = &src[val_start..id_end];
                        if head_ident == "None" {
                            return None;
                        }
                        if head_ident == "Some" {
                            let lp = skip_ws_and_comments(id_end);
                            if lp < n && bytes[lp] == b'(' {
                                let inner_start = skip_ws_and_comments(lp + 1);
                                let mut j = inner_start;
                                let mut pdepth = 1i32;
                                while j < n {
                                    j = skip_ws_and_comments(j);
                                    if j >= n {
                                        break;
                                    }
                                    if let Some(end) = scan_ron_string_or_raw(bytes, j) {
                                        j = end;
                                        continue;
                                    }
                                    if bytes[j] == b'\'' {
                                        j = scan_ron_char(bytes, j);
                                        continue;
                                    }
                                    match bytes[j] {
                                        b'(' | b'[' | b'{' => {
                                            pdepth += 1;
                                            j += 1;
                                        }
                                        b')' | b']' | b'}' => {
                                            pdepth -= 1;
                                            if pdepth == 0 {
                                                let clean = sanitize_extracted_ron_expr(&src[inner_start..j]);
                                                return (!clean.is_empty()).then_some(clean);
                                            }
                                            j += 1;
                                        }
                                        _ => j += 1,
                                    }
                                }
                                return None;
                            }
                        }
                    }

                    // Implicit-Some form (`render_defaults: (...)`): scan to matching `,` or `)` at vdepth 0
                    let mut j = val_start;
                    let mut last_token_end = val_start;
                    let mut vdepth = 0i32;
                    while j < n {
                        let next = skip_ws_and_comments(j);
                        if next >= n {
                            break;
                        }
                        if let Some(end) = scan_ron_string_or_raw(bytes, next) {
                            j = end;
                            last_token_end = j;
                            continue;
                        }
                        if bytes[next] == b'\'' {
                            j = scan_ron_char(bytes, next);
                            last_token_end = j;
                            continue;
                        }
                        match bytes[next] {
                            b'(' | b'[' | b'{' => {
                                vdepth += 1;
                                j = next + 1;
                                last_token_end = j;
                            }
                            b')' | b']' | b'}' => {
                                if vdepth == 0 {
                                    break;
                                }
                                vdepth -= 1;
                                j = next + 1;
                                last_token_end = j;
                            }
                            b',' if vdepth == 0 => break,
                            _ => {
                                j = next + 1;
                                last_token_end = j;
                            }
                        }
                    }
                    let clean = sanitize_extracted_ron_expr(&src[val_start..last_token_end]);
                    if clean.is_empty() || clean == "None" {
                        return None;
                    }
                    return Some(clean);
                }
            }
            _ => i += 1,
        }
    }
    None
}
