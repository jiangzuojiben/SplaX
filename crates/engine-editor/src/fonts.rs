//! Studio `egui` unified default font installer (`Smiley Sans` / 得意黑, SIL OFL-1.1).
//!
//! Policy (2A):
//! - `FontFamily::Proportional`: `smiley_sans` primary (full CJK + Latin), preserving egui Emoji fallbacks.
//! - `FontFamily::Monospace`: keeps `Hack` primary for aligned console/code/numeric telemetry,
//!   inserts `smiley_sans` immediately after `Hack` for CJK log fallback, and preserves Emoji fallbacks.

use std::sync::Arc;

pub const SMILEY_SANS_KEY: &str = "smiley_sans";
pub const SYSTEM_CJK_FALLBACK_KEY: &str = "system_cjk_fallback";

/// Locate a crisp OS CJK fallback font (Microsoft YaHei / SimHei on Windows, PingFang on macOS,
/// Noto Sans CJK on Linux) so even rare Hanzi outside Smiley Sans's subset never render as boxes.
#[cfg(not(target_arch = "wasm32"))]
fn load_system_cjk_fallback_bytes() -> Option<Vec<u8>> {
    #[cfg(target_os = "windows")]
    let candidates: &[&str] = &[
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\Deng.ttf",
    ];
    #[cfg(target_os = "macos")]
    let candidates: &[&str] = &[
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ];
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let candidates: &[&str] = &[
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ];

    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            if !bytes.is_empty() {
                return Some(bytes);
            }
        }
    }
    None
}

/// Build `egui::FontDefinitions` with Smiley Sans installed as the unified default font
/// plus an optional OS CJK fallback inserted immediately after Smiley Sans.
pub fn build_default_font_definitions() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    let bytes = engine_ui::default_font_bytes();
    if bytes.is_empty() {
        return fonts;
    }

    fonts.font_data.insert(
        SMILEY_SANS_KEY.to_owned(),
        Arc::new(egui::FontData::from_static(bytes)),
    );

    // Proportional: Smiley Sans first, followed by optional OS CJK fallback, then egui built-ins & Emoji
    let prop = fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default();
    prop.insert(0, SMILEY_SANS_KEY.to_owned());

    // Monospace: preserve Hack at index 0 for column alignment, insert Smiley Sans right after for CJK
    let mono = fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default();
    let insert_idx = if mono.is_empty() { 0 } else { 1 };
    mono.insert(insert_idx, SMILEY_SANS_KEY.to_owned());

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(fallback_bytes) = load_system_cjk_fallback_bytes() {
        fonts.font_data.insert(
            SYSTEM_CJK_FALLBACK_KEY.to_owned(),
            Arc::new(egui::FontData::from_owned(fallback_bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(1, SYSTEM_CJK_FALLBACK_KEY.to_owned());
        let mono_after = fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default();
        let fallback_mono_idx = (insert_idx + 1).min(mono_after.len());
        mono_after.insert(fallback_mono_idx, SYSTEM_CJK_FALLBACK_KEY.to_owned());
    }

    fonts
}

/// Install Smiley Sans as the unified default font on the given Studio `egui::Context`.
pub fn install_default_fonts(ctx: &egui::Context) {
    ctx.set_fonts(build_default_font_definitions());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_font_definitions_install_smiley_sans_and_preserve_monospace_and_emoji() {
        let defs = build_default_font_definitions();
        assert!(defs.font_data.contains_key(SMILEY_SANS_KEY));

        let prop = defs.families.get(&egui::FontFamily::Proportional).unwrap();
        assert_eq!(prop.first().map(String::as_str), Some(SMILEY_SANS_KEY));
        assert!(
            prop.iter().any(|f| f.to_ascii_lowercase().contains("emoji")),
            "Proportional fallback chain must preserve egui emoji fonts: {prop:?}"
        );

        let mono = defs.families.get(&egui::FontFamily::Monospace).unwrap();
        assert_eq!(mono.first().map(String::as_str), Some("Hack"));
        assert_eq!(mono.get(1).map(String::as_str), Some(SMILEY_SANS_KEY));
        assert!(
            mono.iter().any(|f| f.to_ascii_lowercase().contains("emoji")),
            "Monospace fallback chain must preserve egui emoji fonts: {mono:?}"
        );
    }
}
