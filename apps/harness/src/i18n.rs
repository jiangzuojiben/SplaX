//! Lightweight i18n table loader for `splax-harness`.
//!
//! Architectural boundary (Option A — L0/L4 separation):
//! - `splax-harness` intentionally does NOT depend on `engine-editor`.
//! - It shares `UiLanguage`, atomic language state, RON persistence, and the single-pass
//!   `render_template` engine with Studio via `engine-core::i18n` (L0).
//! - At compile time it embeds ONLY `common.json` + `harness.json` from `assets/i18n/{zh_cn,en_us}/`.

#[allow(unused_imports)]
pub use engine_core::i18n::{
    UI_PREFERENCES_REL_PATH, UiLanguage, current_language, init_language_from_disk, is_zh,
    reload_language_from_disk, render_template, set_and_save_language, set_language,
    user_preferences_path,
};

use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;

const ZH_CN_HARNESS_SOURCES: &[(&str, &str)] = &[
    ("common", include_str!("../../../assets/i18n/zh_cn/common.json")),
    ("harness", include_str!("../../../assets/i18n/zh_cn/harness.json")),
];

const EN_US_HARNESS_SOURCES: &[(&str, &str)] = &[
    ("common", include_str!("../../../assets/i18n/en_us/common.json")),
    ("harness", include_str!("../../../assets/i18n/en_us/harness.json")),
];

struct HarnessLocaleStore {
    zh_cn: HashMap<String, String>,
    en_us: HashMap<String, String>,
}

impl HarnessLocaleStore {
    fn load() -> Self {
        Self {
            zh_cn: parse_sources("zh_cn", ZH_CN_HARNESS_SOURCES),
            en_us: parse_sources("en_us", EN_US_HARNESS_SOURCES),
        }
    }

    #[inline]
    fn table(&self, lang: UiLanguage) -> &HashMap<String, String> {
        match lang {
            UiLanguage::ZhCn => &self.zh_cn,
            UiLanguage::EnUs => &self.en_us,
        }
    }
}

fn parse_sources(
    lang_code: &str,
    sources: &[(&'static str, &'static str)],
) -> HashMap<String, String> {
    let mut merged = HashMap::new();
    for &(module_name, raw_json) in sources {
        let map: HashMap<String, String> = serde_json::from_str(raw_json).unwrap_or_else(|e| {
            panic!(
                "Failed parsing embedded harness i18n table assets/i18n/{lang_code}/{module_name}.json: {e}"
            )
        });
        for (k, v) in map {
            if merged.insert(k.clone(), v).is_some() {
                panic!(
                    "Duplicate harness i18n key '{k}' detected in assets/i18n/{lang_code}/{module_name}.json"
                );
            }
        }
    }
    merged
}

static HARNESS_LOCALES: OnceLock<HarnessLocaleStore> = OnceLock::new();

#[inline]
fn locales() -> &'static HarnessLocaleStore {
    HARNESS_LOCALES.get_or_init(HarnessLocaleStore::load)
}

/// Zero-allocation `O(1)` lookup of a localized static UI string by semantic key for the active
/// language. Falls back `active -> en_us -> key` without panicking.
#[inline]
pub fn t(key: &'static str) -> &'static str {
    t_lang(current_language(), key)
}

/// Zero-allocation `O(1)` lookup of a localized static UI string for an explicit `UiLanguage`.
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
#[allow(dead_code)]
#[inline]
pub fn t_dyn(key: &str) -> Option<&'static str> {
    t_dyn_lang(current_language(), key)
}

/// Dynamic-key lookup returning `Option<&'static str>` for an explicit `UiLanguage`.
#[allow(dead_code)]
#[inline]
pub fn t_dyn_lang(lang: UiLanguage, key: &str) -> Option<&'static str> {
    let store = locales();
    store
        .table(lang)
        .get(key)
        .or_else(|| store.en_us.get(key))
        .map(String::as_str)
}

/// Format a localized template string by semantic key for the active language using single-pass
/// `{name}` interpolation.
pub fn tf(key: &'static str, args: &[(&str, &dyn fmt::Display)]) -> String {
    tf_lang(current_language(), key, args)
}

/// Format a localized template string for an explicit `UiLanguage`.
pub fn tf_lang(lang: UiLanguage, key: &'static str, args: &[(&str, &dyn fmt::Display)]) -> String {
    render_template(t_lang(lang, key), args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn harness_i18n_tables_are_symmetric_and_switch_live() {
        let prev = current_language();
        let store = locales();
        let zh_keys: BTreeSet<&String> = store.zh_cn.keys().collect();
        let en_keys: BTreeSet<&String> = store.en_us.keys().collect();
        assert_eq!(zh_keys, en_keys, "Harness zh_cn and en_us key sets must match 1:1");
        assert!(
            store.zh_cn.contains_key("i18n.interface_language"),
            "common.json must be embedded"
        );

        set_language(UiLanguage::ZhCn);
        assert!(is_zh());
        assert_eq!(t("i18n.interface_language"), "界面语言 (Language):");

        set_language(UiLanguage::EnUs);
        assert!(!is_zh());
        assert_eq!(t("i18n.interface_language"), "Interface Language:");

        // Unknown keys fall back safely without panicking
        assert_eq!(t("__missing_harness_key__"), "__missing_harness_key__");
        assert_eq!(t_dyn("__missing_harness_key__"), None);

        set_language(prev);
    }
}
