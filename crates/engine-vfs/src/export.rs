//! Multi-platform game export presets (`export_presets.ron`) and deterministic glob matching.

use engine_core::platform::{PlatformKind, RenderQualityTier};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const EXPORT_PRESETS_FILENAME: &str = "export_presets.ron";
pub const EXPORT_PRESETS_SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    EXPORT_PRESETS_SCHEMA_VERSION
}
fn default_version() -> String {
    "0.1.0".to_string()
}
fn default_true() -> bool {
    true
}
fn default_min_sdk() -> u32 {
    28
}
fn default_target_sdk() -> u32 {
    35
}
fn default_min_ios() -> String {
    "15.0".to_string()
}
fn default_exclude_globs() -> Vec<String> {
    vec![
        ".splax/**".into(),
        "user/**".into(),
        "logs/**".into(),
        "dist/**".into(),
        "target/**".into(),
        "export_presets.ron".into(),
        "*.psd".into(),
        "*.blend".into(),
        "*.blend1".into(),
        "*.xcf".into(),
        "*.tmp".into(),
        "tests/**".into(),
    ]
}

/// Shipping overrides stamped into the packed `splax.project.ron` copy during `splax build`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ShippingOverrides {
    #[serde(default)]
    pub ipc_enabled: bool,
    #[serde(default)]
    pub allow_cheats: bool,
    #[serde(default)]
    pub hot_reload: bool,
    #[serde(default)]
    pub log_to_file: Option<bool>,
}

impl Default for ShippingOverrides {
    fn default() -> Self {
        Self {
            ipc_enabled: false,
            allow_cheats: false,
            hot_reload: false,
            log_to_file: None,
        }
    }
}

/// Shared export metadata across all target platforms.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CommonExportConfig {
    #[serde(default)]
    pub app_name: Option<String>,
    #[serde(default)]
    pub app_id: Option<String>,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub include_globs: Vec<String>,
    #[serde(default = "default_exclude_globs")]
    pub exclude_globs: Vec<String>,
    #[serde(default)]
    pub shipping_overrides: ShippingOverrides,
    #[serde(default = "default_true")]
    pub strip_ron_comments: bool,
}

impl Default for CommonExportConfig {
    fn default() -> Self {
        Self {
            app_name: None,
            app_id: None,
            version: default_version(),
            include_globs: Vec::new(),
            exclude_globs: default_exclude_globs(),
            shipping_overrides: ShippingOverrides::default(),
            strip_ron_comments: true,
        }
    }
}

/// Browser canvas sizing strategy for WebGPU exports.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CanvasMode {
    #[default]
    ResponsiveFill,
    FixedAspect(u32, u32),
    FixedSize(u32, u32),
}

/// Touch virtual-stick overlay mode on Web & Mobile exports.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TouchControlMode {
    #[default]
    Auto,
    Always,
    Never,
}

/// Mobile screen orientation lock.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScreenOrientation {
    #[default]
    Landscape,
    Portrait,
    Auto,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DesktopPreset {
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(default)]
    pub console_subsystem: bool,
    #[serde(default)]
    pub embed_pak_in_exe: bool,
    #[serde(default = "default_high_tier")]
    pub quality_tier: RenderQualityTier,
}

fn default_high_tier() -> RenderQualityTier {
    RenderQualityTier::High
}
fn default_medium_tier() -> RenderQualityTier {
    RenderQualityTier::Medium
}
fn default_mobile_tier() -> RenderQualityTier {
    RenderQualityTier::Mobile
}

impl Default for DesktopPreset {
    fn default() -> Self {
        Self {
            icon: None,
            console_subsystem: false,
            embed_pak_in_exe: false,
            quality_tier: RenderQualityTier::High,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WebPreset {
    #[serde(default)]
    pub canvas_mode: CanvasMode,
    #[serde(default)]
    pub touch_controls: TouchControlMode,
    #[serde(default = "default_true")]
    pub precompress_gzip: bool,
    #[serde(default)]
    pub include_luau_sidecar: Option<bool>,
    #[serde(default = "default_medium_tier")]
    pub quality_tier: RenderQualityTier,
    #[serde(default = "default_canvas_bg")]
    pub background_hex: String,
}

fn default_canvas_bg() -> String {
    "#0d1117".to_string()
}

impl Default for WebPreset {
    fn default() -> Self {
        Self {
            canvas_mode: CanvasMode::ResponsiveFill,
            touch_controls: TouchControlMode::Auto,
            precompress_gzip: true,
            include_luau_sidecar: Some(true),
            quality_tier: RenderQualityTier::Medium,
            background_hex: default_canvas_bg(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MobilePreset {
    #[serde(default = "default_min_sdk")]
    pub min_sdk: u32,
    #[serde(default = "default_target_sdk")]
    pub target_sdk: u32,
    #[serde(default = "default_min_ios")]
    pub min_ios: String,
    #[serde(default)]
    pub orientation: ScreenOrientation,
    #[serde(default = "default_mobile_tier")]
    pub quality_tier: RenderQualityTier,
}

impl Default for MobilePreset {
    fn default() -> Self {
        Self {
            min_sdk: default_min_sdk(),
            target_sdk: default_target_sdk(),
            min_ios: default_min_ios(),
            orientation: ScreenOrientation::Landscape,
            quality_tier: RenderQualityTier::Mobile,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum ExportPreset {
    Desktop(DesktopPreset),
    Web(WebPreset),
    Mobile(MobilePreset),
}

/// Canonical project-level multi-platform export presets (`export_presets.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExportPresetsFile {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub common: CommonExportConfig,
    #[serde(default)]
    pub presets: BTreeMap<String, ExportPreset>,
}

impl Default for ExportPresetsFile {
    fn default() -> Self {
        let mut presets = BTreeMap::new();
        presets.insert("windows".into(), ExportPreset::Desktop(DesktopPreset::default()));
        presets.insert("linux".into(), ExportPreset::Desktop(DesktopPreset::default()));
        presets.insert("macos".into(), ExportPreset::Desktop(DesktopPreset::default()));
        presets.insert("web".into(), ExportPreset::Web(WebPreset::default()));
        presets.insert("android".into(), ExportPreset::Mobile(MobilePreset::default()));
        presets.insert("ios".into(), ExportPreset::Mobile(MobilePreset::default()));
        Self {
            schema_version: EXPORT_PRESETS_SCHEMA_VERSION,
            common: CommonExportConfig::default(),
            presets,
        }
    }
}

impl ExportPresetsFile {
    pub fn load_or_default(project_dir: &Path) -> Result<Self, String> {
        let path = project_dir.join(EXPORT_PRESETS_FILENAME);
        if !path.is_file() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        ron::from_str(&text)
            .map_err(|e| format!("Invalid RON in '{}': {e}", path.display()))
    }

    pub fn save_ron(&self, path: &Path) -> Result<(), String> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(6)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        let text = ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| format!("Failed to serialize {EXPORT_PRESETS_FILENAME}: {e}"))?;
        std::fs::write(path, text)
            .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
    }

    pub fn preset_for(&self, target: PlatformKind, preset_override: Option<&str>) -> ExportPreset {
        let key = preset_override.unwrap_or(target.as_str());
        if let Some(p) = self.presets.get(key) {
            return p.clone();
        }
        match target {
            PlatformKind::Windows | PlatformKind::Linux | PlatformKind::MacOs => {
                ExportPreset::Desktop(DesktopPreset::default())
            }
            PlatformKind::Web => ExportPreset::Web(WebPreset::default()),
            PlatformKind::Android | PlatformKind::Ios => {
                ExportPreset::Mobile(MobilePreset::default())
            }
        }
    }

    pub fn resolved_app_name(&self, fallback_project_name: &str) -> String {
        self.common
            .app_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_project_name)
            .to_string()
    }

    pub fn resolved_app_id(&self, fallback_project_name: &str) -> String {
        if let Some(id) = self
            .common
            .app_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return id.to_string();
        }
        let slug: String = fallback_project_name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let slug = if slug.is_empty() {
            "game".to_string()
        } else {
            slug
        };
        format!("com.splax.{slug}")
    }
}

/// Zero-dependency deterministic glob matcher supporting `**`, `*`, and `?` over `/` paths.
/// Patterns without `/` (e.g. `*.psd`, `export_presets.ron`) match both root paths and basenames,
/// matching `.gitignore` conventions.
pub fn glob_matches(pattern: &str, path: &str) -> bool {
    let pat = pattern.trim().replace('\\', "/");
    let txt = path.trim().replace('\\', "/");
    let p_bytes: Vec<char> = pat.chars().collect();
    let t_bytes: Vec<char> = txt.chars().collect();
    if glob_match_rec(&p_bytes, &t_bytes) {
        return true;
    }
    if !pat.contains('/') {
        if let Some(base) = txt.rsplit('/').next() {
            let b_bytes: Vec<char> = base.chars().collect();
            return glob_match_rec(&p_bytes, &b_bytes);
        }
    }
    false
}

fn glob_match_rec(p: &[char], t: &[char]) -> bool {
    if p.is_empty() {
        return t.is_empty();
    }
    // Handle `**` (matches zero or more characters including `/`)
    if p.len() >= 2 && p[0] == '*' && p[1] == '*' {
        let mut next_p = &p[2..];
        if next_p.first() == Some(&'/') {
            // `**/` can match empty prefix OR any directory depth
            if glob_match_rec(&next_p[1..], t) {
                return true;
            }
            next_p = &p[2..];
        }
        if glob_match_rec(next_p, t) {
            return true;
        }
        if !t.is_empty() {
            return glob_match_rec(p, &t[1..]);
        }
        return false;
    }
    match p[0] {
        '*' => {
            if glob_match_rec(&p[1..], t) {
                return true;
            }
            if !t.is_empty() && t[0] != '/' {
                return glob_match_rec(p, &t[1..]);
            }
            false
        }
        '?' => !t.is_empty() && t[0] != '/' && glob_match_rec(&p[1..], &t[1..]),
        c => !t.is_empty() && c.eq_ignore_ascii_case(&t[0]) && glob_match_rec(&p[1..], &t[1..]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matches_wildcards_double_star_question_and_windows_separators() {
        // `*` matches within one path segment and basename-only patterns match nested files
        assert!(glob_matches("*.psd", "hero.psd"));
        assert!(glob_matches("*.psd", "art/chars/hero.psd"));
        assert!(glob_matches("scenes/*.ron", "scenes/main.ron"));
        assert!(!glob_matches("scenes/*.ron", "scenes/sub/main.ron"));

        // `**` crosses arbitrary directory depths (including zero dirs for `**/`)
        assert!(glob_matches("tests/**", "tests/unit.rs"));
        assert!(glob_matches("tests/**", "tests/deep/nested/case.txt"));
        assert!(!glob_matches("tests/**", "src/tests/unit.rs"));
        assert!(glob_matches("**/*.ron", "main.ron"));
        assert!(glob_matches("**/*.ron", "scenes/levels/lab.ron"));

        // `?` matches exactly one non-slash character
        assert!(glob_matches("slot?.json", "slot1.json"));
        assert!(!glob_matches("slot?.json", "slot10.json"));
        assert!(!glob_matches("slot?.json", "slot/.json"));

        // Windows backslash normalization in both pattern and path + case insensitivity
        assert!(glob_matches("art\\**\\*.PSD", "art\\textures\\hero.psd"));
        assert!(glob_matches("tests\\**", "tests/e2e/run.txt"));
        assert!(glob_matches("*.psd", "art\\raw\\Prop.PSD"));
    }

    #[test]
    fn export_presets_file_ron_and_json_roundtrip_and_resolution() {
        let mut presets = ExportPresetsFile::default();
        assert_eq!(presets.schema_version, EXPORT_PRESETS_SCHEMA_VERSION);
        for key in ["windows", "linux", "macos", "web", "android", "ios"] {
            assert!(
                presets.presets.contains_key(key),
                "default presets missing '{key}'"
            );
        }

        presets.common.app_name = Some("Infra Lab".into());
        presets.common.app_id = Some("com.splax.infralab".into());
        presets.common.version = "2.1.0".into();
        presets.common.include_globs = vec!["scenes/**".into(), "scripts/**".into()];
        presets.common.shipping_overrides = ShippingOverrides {
            ipc_enabled: false,
            allow_cheats: false,
            hot_reload: false,
            log_to_file: Some(false),
        };
        presets.presets.insert(
            "web".into(),
            ExportPreset::Web(WebPreset {
                canvas_mode: CanvasMode::FixedAspect(16, 9),
                touch_controls: TouchControlMode::Always,
                precompress_gzip: true,
                include_luau_sidecar: Some(true),
                quality_tier: RenderQualityTier::Medium,
                background_hex: "#101820".into(),
            }),
        );
        presets.presets.insert(
            "android".into(),
            ExportPreset::Mobile(MobilePreset {
                min_sdk: 29,
                target_sdk: 35,
                min_ios: "16.0".into(),
                orientation: ScreenOrientation::Portrait,
                quality_tier: RenderQualityTier::Mobile,
            }),
        );

        assert_eq!(presets.resolved_app_name("Fallback"), "Infra Lab");
        assert_eq!(presets.resolved_app_id("Fallback"), "com.splax.infralab");
        assert!(matches!(
            presets.preset_for(PlatformKind::Web, None),
            ExportPreset::Web(WebPreset {
                canvas_mode: CanvasMode::FixedAspect(16, 9),
                ..
            })
        ));

        // JSON roundtrip
        let json_txt = serde_json::to_string_pretty(&presets).unwrap();
        let from_json: ExportPresetsFile = serde_json::from_str(&json_txt).unwrap();
        assert_eq!(from_json, presets);

        // RON roundtrip
        let ron_txt = ron::ser::to_string_pretty(&presets, Default::default()).unwrap();
        let from_ron: ExportPresetsFile = ron::from_str(&ron_txt).unwrap();
        assert_eq!(from_ron, presets);
    }
}
