//! SplaX Engine Table-Driven UI Internationalization (`i18n`) & Language Preference Persistence.
//!
//! - **Single Source of Truth**: All UI strings live in modular JSON locale tables under
//!   `assets/i18n/{zh_cn,en_us}/{common,studio,panels,inspector,harness}.json`, embedded at
//!   compile time via `include_str!` (zero runtime disk dependency, zero hot-reload complexity,
//!   100% WebGPU/WASM compatible).
//! - **Default Language**: Simplified Chinese (`UiLanguage::ZhCn`), live-switchable at runtime
//!   to `UiLanguage::EnUs` (effective immediately on the next rendered frame).
//! - **Zero-Alloc Hot Path**: `t("semantic.key") -> &'static str` returns a `&'static str`
//!   backed by a `OnceLock<LocaleStore>` with zero per-frame heap allocation.
//! - **Template Formatting**: `tf("semantic.key", &[("var", &val)]) -> String` performs
//!   single-pass `{name}` interpolation (with `{{`/`}}` literal brace escaping), preventing
//!   cascading substitution bugs.
//! - **Persistence**: Saves user language choice to `<user_config_dir>/splax/ui_preferences.ron`
//!   (and optionally syncs `<project_root>/.splax/ui_preferences.ron`) so both `splax-studio`
//!   and `splax-harness` stay automatically synchronized.
//! - See `docs/I18N_GUIDE.md` for key naming conventions, `/* English wording */` comment rules,
//!   glossary, and developer SOP.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Ordered list of modular locale JSON files shipped under `assets/i18n/<lang>/<module>.json`.
pub const LOCALE_MODULES: &[&str] = &["common", "studio", "panels", "inspector", "harness"];

const ZH_CN_MODULE_SOURCES: &[(&str, &str)] = &[
    ("common", include_str!("../../../assets/i18n/zh_cn/common.json")),
    ("studio", include_str!("../../../assets/i18n/zh_cn/studio.json")),
    ("panels", include_str!("../../../assets/i18n/zh_cn/panels.json")),
    ("inspector", include_str!("../../../assets/i18n/zh_cn/inspector.json")),
    ("harness", include_str!("../../../assets/i18n/zh_cn/harness.json")),
];

const EN_US_MODULE_SOURCES: &[(&str, &str)] = &[
    ("common", include_str!("../../../assets/i18n/en_us/common.json")),
    ("studio", include_str!("../../../assets/i18n/en_us/studio.json")),
    ("panels", include_str!("../../../assets/i18n/en_us/panels.json")),
    ("inspector", include_str!("../../../assets/i18n/en_us/inspector.json")),
    ("harness", include_str!("../../../assets/i18n/en_us/harness.json")),
];

/// Supported SplaX Studio & Agent Harness display languages.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UiLanguage {
    /// Simplified Chinese (default).
    #[default]
    ZhCn,
    /// English (US).
    EnUs,
}

impl UiLanguage {
    pub const ALL: [UiLanguage; 2] = [UiLanguage::ZhCn, UiLanguage::EnUs];

    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::ZhCn => 0,
            Self::EnUs => 1,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::EnUs,
            _ => Self::ZhCn,
        }
    }

    /// Canonical persistence / CLI code (`"zh_cn"` or `"en_us"`).
    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::ZhCn => "zh_cn",
            Self::EnUs => "en_us",
        }
    }

    /// Native display name shown inside language pickers regardless of active UI language.
    #[inline]
    pub const fn native_label(self) -> &'static str {
        match self {
            Self::ZhCn => "简体中文",
            Self::EnUs => "English",
        }
    }

    /// Compact toolbar/status-bar badge (`"中文"` or `"EN"`).
    #[inline]
    pub const fn short_badge(self) -> &'static str {
        match self {
            Self::ZhCn => "中文",
            Self::EnUs => "EN",
        }
    }

    /// Parse flexible language tags (`zh`, `zh_cn`, `zh-CN`, `cn`, `en`, `en_us`, `en-US`, ...).
    pub fn parse_str(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "zh" | "zh_cn" | "zh-cn" | "zh_hans" | "zh-hans" | "cn" | "chinese" | "中文"
            | "简体中文" => Some(Self::ZhCn),
            "en" | "en_us" | "en-us" | "english" => Some(Self::EnUs),
            _ => None,
        }
    }
}

/// Return raw compile-time embedded `(module_name, json_str)` slices for a language.
/// Useful for automated integrity verification tests and tooling.
pub fn raw_locale_module_sources(lang: UiLanguage) -> &'static [(&'static str, &'static str)] {
    match lang {
        UiLanguage::ZhCn => ZH_CN_MODULE_SOURCES,
        UiLanguage::EnUs => EN_US_MODULE_SOURCES,
    }
}

struct LocaleStore {
    zh_cn: BTreeMap<String, String>,
    en_us: BTreeMap<String, String>,
}

impl LocaleStore {
    fn load() -> Self {
        Self {
            zh_cn: parse_module_sources("zh_cn", ZH_CN_MODULE_SOURCES),
            en_us: parse_module_sources("en_us", EN_US_MODULE_SOURCES),
        }
    }

    #[inline]
    fn table(&self, lang: UiLanguage) -> &BTreeMap<String, String> {
        match lang {
            UiLanguage::ZhCn => &self.zh_cn,
            UiLanguage::EnUs => &self.en_us,
        }
    }
}

fn parse_module_sources(
    lang_code: &str,
    sources: &[(&'static str, &'static str)],
) -> BTreeMap<String, String> {
    let mut merged = BTreeMap::new();
    for &(module_name, raw_json) in sources {
        let map: BTreeMap<String, String> = serde_json::from_str(raw_json).unwrap_or_else(|e| {
            panic!("Failed parsing embedded i18n table assets/i18n/{lang_code}/{module_name}.json: {e}")
        });
        for (k, v) in map {
            if merged.insert(k.clone(), v).is_some() {
                panic!(
                    "Duplicate i18n key '{k}' detected while loading assets/i18n/{lang_code}/{module_name}.json"
                );
            }
        }
    }
    merged
}

static LOCALES: OnceLock<LocaleStore> = OnceLock::new();

#[inline]
fn locales() -> &'static LocaleStore {
    LOCALES.get_or_init(LocaleStore::load)
}

/// Relative project preference path shared between `splax-studio` and `splax-harness`.
pub const UI_PREFERENCES_REL_PATH: &str = ".splax/ui_preferences.ron";

static ACTIVE_LANG: AtomicU8 = AtomicU8::new(0); // 0 = UiLanguage::ZhCn (default)
static LANG_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Return the currently active UI language (defaults to `UiLanguage::ZhCn`).
#[inline]
pub fn current_language() -> UiLanguage {
    UiLanguage::from_u8(ACTIVE_LANG.load(Ordering::Relaxed))
}

/// Returns `true` when Simplified Chinese (`UiLanguage::ZhCn`) is currently active.
#[inline]
pub fn is_zh() -> bool {
    current_language() == UiLanguage::ZhCn
}

/// Set the active UI language in memory (effective immediately on the next rendered frame).
#[inline]
pub fn set_language(lang: UiLanguage) {
    ACTIVE_LANG.store(lang.to_u8(), Ordering::Relaxed);
    LANG_INITIALIZED.store(true, Ordering::Relaxed);
}

/// Zero-allocation lookup of a localized static UI string by semantic key for the active language.
///
/// Falls back to `en_us`, then to `key` itself if missing.
/// Always annotate call sites with the English wording comment, e.g.:
/// `t("layout.tab.viewport") /* Viewport */`.
#[inline]
pub fn t(key: &'static str) -> &'static str {
    t_lang(current_language(), key)
}

/// Zero-allocation lookup of a localized static UI string for an explicit `UiLanguage`.
#[inline]
pub fn t_lang(lang: UiLanguage, key: &'static str) -> &'static str {
    let store = locales();
    if let Some(val) = store.table(lang).get(key) {
        return val.as_str();
    }
    if lang != UiLanguage::EnUs {
        if let Some(val) = store.en_us.get(key) {
            return val.as_str();
        }
    }
    key
}

/// Dynamic-key lookup returning `Option<&'static str>` for the active UI language.
#[inline]
pub fn t_dyn(key: &str) -> Option<&'static str> {
    t_dyn_lang(current_language(), key)
}

/// Dynamic-key lookup returning `Option<&'static str>` for an explicit `UiLanguage`.
#[inline]
pub fn t_dyn_lang(lang: UiLanguage, key: &str) -> Option<&'static str> {
    let store = locales();
    store
        .table(lang)
        .get(key)
        .or_else(|| store.en_us.get(key))
        .map(String::as_str)
}

/// Format a localized template string by semantic key for the active language.
///
/// Uses a single-pass `{name}` placeholder scanner (`{{` -> `{`, `}}` -> `}`) so substituted
/// values containing braces are never re-expanded. Pre-format numeric precision or `Debug`
/// values at the Rust call site (e.g., `("fps", &format!("{fps:.1}"))`) so locale JSON tables
/// stay format-specifier-free.
pub fn tf(key: &'static str, args: &[(&str, &dyn fmt::Display)]) -> String {
    tf_lang(current_language(), key, args)
}

/// Format a localized template string for an explicit `UiLanguage`.
pub fn tf_lang(lang: UiLanguage, key: &'static str, args: &[(&str, &dyn fmt::Display)]) -> String {
    render_template(t_lang(lang, key), args)
}

/// Single-pass `{name}` template renderer supporting `{{` and `}}` literal brace escapes.
pub fn render_template(template: &str, args: &[(&str, &dyn fmt::Display)]) -> String {
    let mut out = String::with_capacity(template.len() + args.len() * 8);
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    out.push('{');
                    i += 2;
                    continue;
                }
                if let Some(rel_end) = template[i + 1..].find('}') {
                    let end = i + 1 + rel_end;
                    let name = &template[i + 1..end];
                    if let Some((_, val)) = args.iter().find(|(k, _)| *k == name) {
                        let _ = write!(&mut out, "{val}");
                    } else {
                        // Preserve unresolved placeholder verbatim for immediate visibility
                        out.push_str(&template[i..=end]);
                    }
                    i = end + 1;
                } else {
                    out.push('{');
                    i += 1;
                }
            }
            b'}' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                    out.push('}');
                    i += 2;
                } else {
                    out.push('}');
                    i += 1;
                }
            }
            _ => {
                let ch = template[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

/// OS-appropriate user-global preferences path:
/// - Windows: `%LOCALAPPDATA%/splax/ui_preferences.ron`
/// - macOS: `~/Library/Application Support/splax/ui_preferences.ron`
/// - Linux: `$XDG_CONFIG_HOME/splax/ui_preferences.ron` or `~/.config/splax/ui_preferences.ron`
pub fn user_preferences_path() -> Option<PathBuf> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(all(not(target_arch = "wasm32"), target_os = "windows"))]
    {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(|base| PathBuf::from(base).join("splax").join("ui_preferences.ron"))
    }
    #[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
    {
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("splax")
                .join("ui_preferences.ron")
        })
    }
    #[cfg(all(
        not(target_arch = "wasm32"),
        not(target_os = "windows"),
        not(target_os = "macos")
    ))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
            return Some(PathBuf::from(xdg).join("splax").join("ui_preferences.ron"));
        }
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("splax")
                .join("ui_preferences.ron")
        })
    }
}

/// Project-local preferences path (`<project_root>/.splax/ui_preferences.ron`).
pub fn project_preferences_path(project_root: &Path) -> PathBuf {
    project_root.join(UI_PREFERENCES_REL_PATH)
}

/// Serialize `UiLanguage` into a clean, human-readable RON preferences file (zero extra deps).
#[cfg(not(target_arch = "wasm32"))]
fn serialize_preferences_ron(lang: UiLanguage) -> String {
    format!(
        "// SplaX UI Preferences (auto-generated; valid values: \"zh_cn\" | \"en_us\")\n(\n    schema_version: 1,\n    language: \"{}\",\n)\n",
        lang.code()
    )
}

/// Parse `language` field from a `ui_preferences.ron` file.
#[cfg(not(target_arch = "wasm32"))]
fn parse_preferences_ron(text: &str) -> Option<UiLanguage> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("language") {
            let rest = rest.trim_start();
            let rest = rest
                .strip_prefix(':')
                .or_else(|| rest.strip_prefix('='))?
                .trim();
            let cleaned = rest
                .trim_end_matches(',')
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            if let Some(lang) = UiLanguage::parse_str(cleaned) {
                return Some(lang);
            }
        }
    }
    None
}

fn read_language_file(path: &Path) -> Option<UiLanguage> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = path;
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let text = std::fs::read_to_string(path).ok()?;
        parse_preferences_ron(&text)
    }
}

fn write_language_file(path: &Path, lang: UiLanguage) -> Result<(), String> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (path, lang);
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!("Failed creating preferences dir '{}': {e}", parent.display())
                })?;
            }
        }
        std::fs::write(path, serialize_preferences_ron(lang))
            .map_err(|e| format!("Failed writing preferences '{}': {e}", path.display()))
    }
}

/// Load persisted language preference (precedence: `SPLAX_LANG` env → user-global preferences
/// → project preferences → default `UiLanguage::ZhCn`) and install it as the active language.
pub fn init_language_from_disk(project_root: Option<&Path>) -> UiLanguage {
    if LANG_INITIALIZED.load(Ordering::Relaxed) {
        return current_language();
    }
    reload_language_from_disk(project_root)
}

/// Force-reload persisted language preference from disk/environment (defaults to `ZhCn`).
pub fn reload_language_from_disk(project_root: Option<&Path>) -> UiLanguage {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(env_lang) = std::env::var("SPLAX_LANG") {
        if let Some(parsed) = UiLanguage::parse_str(&env_lang) {
            set_language(parsed);
            return parsed;
        }
    }

    if let Some(user_path) = user_preferences_path() {
        if let Some(lang) = read_language_file(&user_path) {
            set_language(lang);
            return lang;
        }
    }

    if let Some(root) = project_root {
        if let Some(lang) = read_language_file(&project_preferences_path(root)) {
            set_language(lang);
            return lang;
        }
    }

    set_language(UiLanguage::ZhCn);
    UiLanguage::ZhCn
}

/// Switch active UI language immediately and persist to user-global (and optional project) preferences.
pub fn set_and_save_language(
    lang: UiLanguage,
    project_root: Option<&Path>,
) -> Result<PathBuf, String> {
    set_language(lang);
    let mut primary_saved: Option<PathBuf> = None;

    if let Some(user_path) = user_preferences_path() {
        write_language_file(&user_path, lang)?;
        primary_saved = Some(user_path);
    }

    if let Some(root) = project_root {
        let proj_path = project_preferences_path(root);
        if write_language_file(&proj_path, lang).is_ok() && primary_saved.is_none() {
            primary_saved = Some(proj_path);
        }
    }

    Ok(primary_saved.unwrap_or_else(|| PathBuf::from(UI_PREFERENCES_REL_PATH)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn extract_placeholders(template: &str) -> Result<BTreeSet<String>, String> {
        let mut set = BTreeSet::new();
        let bytes = template.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'{' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                        i += 2;
                        continue;
                    }
                    let Some(rel_end) = template[i + 1..].find('}') else {
                        return Err(format!("Unclosed '{{' in template: {template:?}"));
                    };
                    let end = i + 1 + rel_end;
                    let name = &template[i + 1..end];
                    if name.is_empty()
                        || !name
                            .chars()
                            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                    {
                        return Err(format!(
                            "Invalid placeholder '{{{name}}}' in template: {template:?}"
                        ));
                    }
                    set.insert(name.to_string());
                    i = end + 1;
                }
                b'}' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                        i += 2;
                        continue;
                    }
                    return Err(format!("Unmatched '}}' in template: {template:?}"));
                }
                _ => {
                    let ch = template[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                }
            }
        }
        Ok(set)
    }

    #[test]
    fn default_language_is_zh_cn_and_table_lookup_works() {
        assert_eq!(UiLanguage::default(), UiLanguage::ZhCn);
        assert_eq!(UiLanguage::ZhCn.code(), "zh_cn");
        assert_eq!(UiLanguage::EnUs.code(), "en_us");
        assert_eq!(UiLanguage::parse_str("zh-CN"), Some(UiLanguage::ZhCn));
        assert_eq!(UiLanguage::parse_str("en_us"), Some(UiLanguage::EnUs));
        assert_eq!(UiLanguage::parse_str("invalid"), None);

        assert_eq!(t_lang(UiLanguage::ZhCn, "layout.tab.viewport"), "视口");
        assert_eq!(t_lang(UiLanguage::EnUs, "layout.tab.viewport"), "Viewport");
        assert_eq!(
            t_lang(UiLanguage::ZhCn, "__nonexistent_key__"),
            "__nonexistent_key__"
        );
        assert_eq!(t_dyn_lang(UiLanguage::EnUs, "common.enabled"), Some("Enabled"));

        // Single-pass template formatting (non-cascading + escaped braces)
        assert_eq!(
            render_template("Hello {a}, {{literal}} and {b}!", &[("a", &"{b}"), ("b", &"World")]),
            "Hello {b}, {literal} and World!"
        );

        // Preferences RON roundtrip
        let tmp = std::env::temp_dir().join(format!(
            "splax_i18n_prefs_test_{}.ron",
            std::process::id()
        ));
        write_language_file(&tmp, UiLanguage::EnUs).expect("write en_us");
        assert_eq!(read_language_file(&tmp), Some(UiLanguage::EnUs));
        write_language_file(&tmp, UiLanguage::ZhCn).expect("write zh_cn");
        assert_eq!(read_language_file(&tmp), Some(UiLanguage::ZhCn));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn i18n_embedded_json_tables_are_valid_symmetric_and_collision_free() {
        let zh_sources = raw_locale_module_sources(UiLanguage::ZhCn);
        let en_sources = raw_locale_module_sources(UiLanguage::EnUs);
        assert_eq!(zh_sources.len(), LOCALE_MODULES.len());
        assert_eq!(en_sources.len(), LOCALE_MODULES.len());

        let mut seen_global_keys = BTreeSet::new();
        for (&(zh_mod, zh_raw), &(en_mod, en_raw)) in zh_sources.iter().zip(en_sources.iter()) {
            assert_eq!(zh_mod, en_mod, "Module order mismatch");
            let zh_map: BTreeMap<String, String> = serde_json::from_str(zh_raw)
                .unwrap_or_else(|e| panic!("Invalid zh_cn/{zh_mod}.json: {e}"));
            let en_map: BTreeMap<String, String> = serde_json::from_str(en_raw)
                .unwrap_or_else(|e| panic!("Invalid en_us/{en_mod}.json: {e}"));

            let zh_keys: BTreeSet<&String> = zh_map.keys().collect();
            let en_keys: BTreeSet<&String> = en_map.keys().collect();
            let only_zh: Vec<_> = zh_keys.difference(&en_keys).collect();
            let only_en: Vec<_> = en_keys.difference(&zh_keys).collect();
            assert!(
                only_zh.is_empty() && only_en.is_empty(),
                "Key mismatch in module '{zh_mod}.json': only_in_zh={only_zh:?}, only_in_en={only_en:?}"
            );

            for (k, zh_val) in &zh_map {
                assert!(
                    seen_global_keys.insert(k.clone()),
                    "Duplicate key '{k}' across modules (found again in '{zh_mod}.json')"
                );
                let en_val = &en_map[k];
                assert!(
                    !zh_val.trim().is_empty(),
                    "Empty zh_cn translation for key '{k}' in '{zh_mod}.json'"
                );
                assert!(
                    !en_val.trim().is_empty(),
                    "Empty en_us translation for key '{k}' in '{zh_mod}.json'"
                );

                let zh_ph = extract_placeholders(zh_val)
                    .unwrap_or_else(|e| panic!("zh_cn/{zh_mod}.json key '{k}': {e}"));
                let en_ph = extract_placeholders(en_val)
                    .unwrap_or_else(|e| panic!("en_us/{zh_mod}.json key '{k}': {e}"));
                assert_eq!(
                    zh_ph, en_ph,
                    "Placeholder mismatch in '{zh_mod}.json' for key '{k}': zh={zh_ph:?} vs en={en_ph:?}"
                );
            }
        }
        assert!(
            seen_global_keys.len() >= 3000,
            "Unexpectedly small locale store ({} keys)",
            seen_global_keys.len()
        );
    }
}
