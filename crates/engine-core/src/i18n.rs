//! SplaX Engine L0 Core Internationalization (`i18n`) State, Persistence & Template Engine.
//!
//! Architectural boundary (L0 `engine-core`):
//! - Zero extra runtime Cargo dependencies (`serde_json` and `ron` remain `[dev-dependencies]` only).
//! - Zero compile-time embedded editor locale JSON tables (tables live in L4 `engine-editor` so
//!   shipping Players / WASM carry zero editor strings and editing JSON never rebuilds L0/L1/L2).
//! - Lock-free hot-path language lookup via a single `AtomicU8` with an `UNINITIALIZED` sentinel
//!   and CAS/serialized disk init so slow startup reads can never clobber a manual switch.
//! - Deterministic single-pass `{name}` template renderer (`{{` / `}}` literal brace escapes) and
//!   placeholder extractor shared across Studio, Harness, and CI integrity gates.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

/// Relative project preference path shared between `splax-studio` and `splax-harness`.
pub const UI_PREFERENCES_REL_PATH: &str = ".splax/ui_preferences.ron";

const LANG_UNINITIALIZED: u8 = u8::MAX;

static ACTIVE_LANG: AtomicU8 = AtomicU8::new(LANG_UNINITIALIZED);
static LANG_IO_LOCK: Mutex<()> = Mutex::new(());

/// Supported SplaX Studio & Agent Harness display languages.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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

    /// Parse flexible BCP-47 / POSIX / human language tags
    /// (e.g. `zh`, `zh_cn`, `zh-CN`, `zh-Hans-CN`, `zh_CN.UTF-8`, `en`, `en_us`, `en-GB`, `中文`).
    pub fn parse_str(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Strip POSIX encoding/modifier suffixes such as `.UTF-8` or `@euro`
        let base = trimmed
            .split(['.', '@'])
            .next()
            .unwrap_or(trimmed)
            .trim();
        let norm = base.to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "zh" | "zh_cn" | "zh_hans" | "zh_hans_cn" | "zh_sg" | "zh_hans_sg" | "cn"
            | "chinese" | "中文" | "简体中文" => Some(Self::ZhCn),
            "en" | "en_us" | "en_gb" | "en_au" | "en_ca" | "english" => Some(Self::EnUs),
            _ => None,
        }
    }
}

/// Return the currently active UI language (defaults to `UiLanguage::ZhCn`).
/// Hot-path lock-free atomic read.
#[inline]
pub fn current_language() -> UiLanguage {
    let raw = ACTIVE_LANG.load(Ordering::Acquire);
    if raw == LANG_UNINITIALIZED {
        UiLanguage::ZhCn
    } else {
        UiLanguage::from_u8(raw)
    }
}

/// Returns `true` when Simplified Chinese (`UiLanguage::ZhCn`) is currently active.
#[inline]
pub fn is_zh() -> bool {
    current_language() == UiLanguage::ZhCn
}

/// Set the active UI language in memory (effective immediately on the next rendered frame).
#[inline]
pub fn set_language(lang: UiLanguage) {
    ACTIVE_LANG.store(lang.to_u8(), Ordering::Release);
}

/// Single-pass `{name}` template renderer supporting `{{` and `}}` literal brace escapes.
///
/// Substituted values containing `{` or `}` are never re-expanded, preventing cascading
/// placeholder injection. Unresolved placeholders are preserved verbatim for immediate visibility.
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

/// Extract and validate all `{name}` placeholders from a localized template string.
///
/// Enforces:
/// - Every `{` and `}` is either escaped (`{{` / `}}`) or forms a well-formed `{name}` placeholder.
/// - Every placeholder name is non-empty ASCII `[a-z0-9_]+`.
pub fn extract_placeholders(template: &str) -> Result<BTreeSet<String>, String> {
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

/// OS-appropriate user-global preferences path (disabled on WASM, Android, and iOS):
/// - Windows: `%LOCALAPPDATA%/splax/ui_preferences.ron`
/// - macOS: `~/Library/Application Support/splax/ui_preferences.ron`
/// - Linux: `$XDG_CONFIG_HOME/splax/ui_preferences.ron` or `~/.config/splax/ui_preferences.ron`
pub fn user_preferences_path() -> Option<PathBuf> {
    #[cfg(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))]
    {
        None
    }
    #[cfg(all(
        not(target_arch = "wasm32"),
        not(target_os = "android"),
        not(target_os = "ios"),
        target_os = "windows"
    ))]
    {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(|base| PathBuf::from(base).join("splax").join("ui_preferences.ron"))
    }
    #[cfg(all(
        not(target_arch = "wasm32"),
        not(target_os = "android"),
        not(target_os = "ios"),
        target_os = "macos"
    ))]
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
        not(target_os = "android"),
        not(target_os = "ios"),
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
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
fn serialize_preferences_ron(lang: UiLanguage) -> String {
    format!(
        "// SplaX UI Preferences (auto-generated; valid values: \"zh_cn\" | \"en_us\")\n(\n    schema_version: 1,\n    language: \"{}\",\n)\n",
        lang.code()
    )
}

/// Strip `//`, `#`, and nested `/* ... */` comments outside quoted strings so single-line RON,
/// trailing comments, and commented-out `language` fields are handled accurately without `ron`.
fn strip_ron_comments(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;

    while i < bytes.len() {
        if let Some(q) = in_quote {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 1;
                let esc = input[i..].chars().next().unwrap();
                out.push(esc);
                i += esc.len_utf8();
                continue;
            }
            if bytes[i] == q {
                in_quote = None;
            }
            i += ch.len_utf8();
            continue;
        }

        if bytes[i] == b'"' || bytes[i] == b'\'' {
            in_quote = Some(bytes[i]);
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        if bytes[i] == b'#' || (i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                // Unterminated block comment: stop scanning remaining text safely
                break;
            }
            out.push(' ');
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Parse the `language` field from a `ui_preferences.ron` file.
///
/// Supported RON subset:
/// - Single-line or multi-line tuple/struct syntax, e.g. `(schema_version: 1, language: "en_us",)`
/// - Line comments (`//`, `#`) and nested block comments (`/* ... */`)
/// - Quoted (`"en_us"`, `'zh_cn'`) or bare (`en_us`) language identifiers after `:` or `=`
/// - Malformed or unrecognized values gracefully return `None` without panicking.
pub fn parse_preferences_ron(text: &str) -> Option<UiLanguage> {
    let cleaned = strip_ron_comments(text);
    let bytes = cleaned.as_bytes();
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;

    while i < bytes.len() {
        if let Some(q) = in_quote {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }

        if bytes[i] == b'"' || bytes[i] == b'\'' {
            in_quote = Some(bytes[i]);
            i += 1;
            continue;
        }

        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if &cleaned[start..i] == "language" {
                let mut k = i;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && (bytes[k] == b':' || bytes[k] == b'=') {
                    k += 1;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if k >= bytes.len() {
                        return None;
                    }
                    let raw_val = if bytes[k] == b'"' || bytes[k] == b'\'' {
                        let q = bytes[k];
                        k += 1;
                        let val_start = k;
                        while k < bytes.len() && bytes[k] != q {
                            if bytes[k] == b'\\' && k + 1 < bytes.len() {
                                k += 2;
                            } else {
                                k += 1;
                            }
                        }
                        if k >= bytes.len() || bytes[k] != q {
                            return None;
                        }
                        &cleaned[val_start..k]
                    } else {
                        let val_start = k;
                        while k < bytes.len()
                            && !bytes[k].is_ascii_whitespace()
                            && !matches!(bytes[k], b',' | b')' | b'}' | b';')
                        {
                            k += 1;
                        }
                        &cleaned[val_start..k]
                    };
                    return UiLanguage::parse_str(raw_val);
                }
            }
            continue;
        }

        i += 1;
    }

    None
}

fn read_language_file(path: &Path) -> Option<UiLanguage> {
    #[cfg(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))]
    {
        let _ = path;
        None
    }
    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    {
        let text = std::fs::read_to_string(path).ok()?;
        parse_preferences_ron(&text)
    }
}

/// Atomically persist `lang` to `path` using a unique exclusive temp file in the same directory
/// followed by `rename`. On failure, cleans up the temp file, preserves the existing destination,
/// and returns an error without performing a non-atomic truncating overwrite.
fn write_language_file(path: &Path, lang: UiLanguage) -> Result<(), String> {
    #[cfg(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))]
    {
        let _ = (path, lang);
        Ok(())
    }
    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    {
        use std::io::Write as _;
        use std::sync::atomic::AtomicU64;

        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent).map_err(|e| {
            format!("Failed creating preferences dir '{}': {e}", parent.display())
        })?;

        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("ui_preferences.ron");
        let pid = std::process::id();

        let (mut tmp_file, tmp_path) = {
            let mut created = None;
            for _ in 0..32 {
                let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let candidate = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));
                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&candidate)
                {
                    Ok(f) => {
                        created = Some((f, candidate));
                        break;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => {
                        return Err(format!(
                            "Failed creating temp preferences file '{}': {e}",
                            candidate.display()
                        ));
                    }
                }
            }
            created.ok_or_else(|| {
                format!(
                    "Failed allocating unique temp preferences file in '{}'",
                    parent.display()
                )
            })?
        };

        let payload = serialize_preferences_ron(lang);
        if let Err(e) = tmp_file
            .write_all(payload.as_bytes())
            .and_then(|_| tmp_file.sync_all())
        {
            drop(tmp_file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed writing temp preferences '{}': {e}",
                tmp_path.display()
            ));
        }
        drop(tmp_file);

        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed atomically replacing preferences '{}': {e}",
                path.display()
            ));
        }

        Ok(())
    }
}

fn resolve_language_from_env_and_disk(project_root: Option<&Path>) -> UiLanguage {
    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    if let Ok(env_lang) = std::env::var("SPLAX_LANG") {
        if let Some(parsed) = UiLanguage::parse_str(&env_lang) {
            return parsed;
        }
    }

    if let Some(user_path) = user_preferences_path() {
        if let Some(lang) = read_language_file(&user_path) {
            return lang;
        }
    }

    if let Some(root) = project_root {
        if let Some(lang) = read_language_file(&project_preferences_path(root)) {
            return lang;
        }
    }

    UiLanguage::ZhCn
}

/// Load persisted language preference once (precedence: `SPLAX_LANG` env -> user-global preferences
/// -> project preferences -> default `UiLanguage::ZhCn`) and install it via CAS so a slow startup
/// read can never overwrite a concurrent manual `set_language(...)` call.
pub fn init_language_from_disk(project_root: Option<&Path>) -> UiLanguage {
    let cur = ACTIVE_LANG.load(Ordering::Acquire);
    if cur != LANG_UNINITIALIZED {
        return UiLanguage::from_u8(cur);
    }

    let _guard = LANG_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cur = ACTIVE_LANG.load(Ordering::Acquire);
    if cur != LANG_UNINITIALIZED {
        return UiLanguage::from_u8(cur);
    }

    let resolved = resolve_language_from_env_and_disk(project_root);
    match ACTIVE_LANG.compare_exchange(
        LANG_UNINITIALIZED,
        resolved.to_u8(),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => resolved,
        Err(existing) => UiLanguage::from_u8(existing),
    }
}

/// Force-reload persisted language preference from disk/environment (defaults to `ZhCn`).
/// Call when switching active projects so project-local `.splax/ui_preferences.ron` takes effect.
pub fn reload_language_from_disk(project_root: Option<&Path>) -> UiLanguage {
    let _guard = LANG_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let resolved = resolve_language_from_env_and_disk(project_root);
    ACTIVE_LANG.store(resolved.to_u8(), Ordering::Release);
    resolved
}

/// Switch active UI language immediately and independently persist to user-global and optional
/// project preferences. Reports partial failures (e.g. user config failed while project config
/// succeeded) so callers are warned instead of silently losing precedence on next launch.
pub fn set_and_save_language(
    lang: UiLanguage,
    project_root: Option<&Path>,
) -> Result<PathBuf, String> {
    set_language(lang);
    let _guard = LANG_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let user_path = user_preferences_path();
    let proj_path = project_root.map(project_preferences_path);
    save_language_to_targets(lang, user_path.as_deref(), proj_path.as_deref())
}

fn save_language_to_targets(
    lang: UiLanguage,
    user_path: Option<&Path>,
    proj_path: Option<&Path>,
) -> Result<PathBuf, String> {
    let mut primary_saved: Option<PathBuf> = None;
    let mut errors: Vec<String> = Vec::new();

    if let Some(up) = user_path {
        match write_language_file(up, lang) {
            Ok(()) => primary_saved = Some(up.to_path_buf()),
            Err(e) => errors.push(format!("user preferences: {e}")),
        }
    }

    if let Some(pp) = proj_path {
        match write_language_file(pp, lang) {
            Ok(()) => {
                if primary_saved.is_none() {
                    primary_saved = Some(pp.to_path_buf());
                }
            }
            Err(e) => errors.push(format!("project preferences: {e}")),
        }
    }

    if !errors.is_empty() {
        return Err(errors.join("; "));
    }

    Ok(primary_saved.unwrap_or_else(|| PathBuf::from(UI_PREFERENCES_REL_PATH)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "splax_core_i18n_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        dir
    }

    #[test]
    fn default_language_is_zh_cn_and_bcp47_parsing_works() {
        assert_eq!(UiLanguage::default(), UiLanguage::ZhCn);
        assert_eq!(UiLanguage::ZhCn.code(), "zh_cn");
        assert_eq!(UiLanguage::EnUs.code(), "en_us");
        assert_eq!(UiLanguage::ZhCn.native_label(), "简体中文");
        assert_eq!(UiLanguage::EnUs.native_label(), "English");
        assert_eq!(UiLanguage::ZhCn.short_badge(), "中文");
        assert_eq!(UiLanguage::EnUs.short_badge(), "EN");

        for raw in [
            "zh",
            "zh_cn",
            "zh-CN",
            "zh-Hans-CN",
            "zh_CN.UTF-8",
            "zh_CN@variant",
            "cn",
            "中文",
            "简体中文",
        ] {
            assert_eq!(UiLanguage::parse_str(raw), Some(UiLanguage::ZhCn), "raw={raw}");
        }
        for raw in ["en", "en_us", "en-US", "en-GB", "en_US.utf8", "English"] {
            assert_eq!(UiLanguage::parse_str(raw), Some(UiLanguage::EnUs), "raw={raw}");
        }
        for raw in ["", "   ", "fr_FR", "invalid"] {
            assert_eq!(UiLanguage::parse_str(raw), None, "raw={raw}");
        }
    }

    #[test]
    fn render_template_is_single_pass_and_extract_placeholders_validates() {
        assert_eq!(
            render_template(
                "Hello {a}, {{literal}} and {b}! Missing: {c}",
                &[("a", &"{b}"), ("b", &"World")]
            ),
            "Hello {b}, {literal} and World! Missing: {c}"
        );

        let ok = extract_placeholders("数量 {count} / {{raw}} / {item_2}").expect("valid");
        let expected: BTreeSet<String> = ["count", "item_2"].into_iter().map(String::from).collect();
        assert_eq!(ok, expected);

        assert!(extract_placeholders("unclosed {foo").is_err());
        assert!(extract_placeholders("unmatched foo}").is_err());
        assert!(extract_placeholders("empty {}").is_err());
        assert!(extract_placeholders("bad {FooBar}").is_err());
        assert!(extract_placeholders("bad {a.b}").is_err());
    }

    #[test]
    fn preferences_ron_roundtrip_comments_and_partial_failure_handling() {
        // Single-line, trailing comments, CRLF, and block-commented fake field
        assert_eq!(
            parse_preferences_ron("(schema_version: 1, language: \"en_us\",) // trailing"),
            Some(UiLanguage::EnUs)
        );
        assert_eq!(
            parse_preferences_ron(
                "/* language: \"en_us\" */\r\n(\r\n  // language: \"en_us\"\r\n  schema_version: 1,\r\n  language: \"zh_cn\",\r\n)\r\n"
            ),
            Some(UiLanguage::ZhCn)
        );
        assert_eq!(
            parse_preferences_ron("/* outer /* nested language: \"en_us\" */ */ (language: en_us)"),
            Some(UiLanguage::EnUs)
        );
        // Should not match prefix-extended identifier
        assert_eq!(
            parse_preferences_ron("(fallback_language: \"en_us\")"),
            None
        );
        // Malformed / truncated / unknown value returns None without panic
        assert_eq!(parse_preferences_ron("(language: \"en_us"), None);
        assert_eq!(parse_preferences_ron("(language: \"ja_jp\")"), None);
        assert_eq!(parse_preferences_ron("/* unterminated language: \"en_us\""), None);

        // Atomic file roundtrip
        let dir = unique_temp_dir("ron");
        let file = dir.join("ui_preferences.ron");
        write_language_file(&file, UiLanguage::EnUs).expect("write en_us");
        assert_eq!(read_language_file(&file), Some(UiLanguage::EnUs));
        write_language_file(&file, UiLanguage::ZhCn).expect("write zh_cn");
        assert_eq!(read_language_file(&file), Some(UiLanguage::ZhCn));

        // Verify partial failure reports Err even if second target succeeds
        let bad_user_path = dir.join("not_a_file_dir");
        std::fs::create_dir_all(&bad_user_path).expect("create dir collision");
        let good_proj_path = dir.join("proj").join("ui_preferences.ron");
        let res = save_language_to_targets(
            UiLanguage::EnUs,
            Some(&bad_user_path),
            Some(&good_proj_path),
        );
        assert!(res.is_err(), "Partial failure must report Err");
        assert_eq!(
            read_language_file(&good_proj_path),
            Some(UiLanguage::EnUs),
            "Independent target should still have been attempted"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manual_set_language_is_not_overwritten_by_init_from_disk() {
        let _guard = LANG_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = ACTIVE_LANG.load(Ordering::Acquire);
        drop(_guard);

        let dir = unique_temp_dir("cas");
        let proj_pref = project_preferences_path(&dir);
        write_language_file(&proj_pref, UiLanguage::ZhCn).expect("write zh_cn");

        // Reset to uninitialized, then simulate user setting EnUs before init runs
        ACTIVE_LANG.store(LANG_UNINITIALIZED, Ordering::Release);
        set_language(UiLanguage::EnUs);
        assert_eq!(init_language_from_disk(Some(&dir)), UiLanguage::EnUs);
        assert_eq!(current_language(), UiLanguage::EnUs);

        ACTIVE_LANG.store(prev, Ordering::Release);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
