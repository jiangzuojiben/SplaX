//! Studio `egui` unified default font installer (`Smiley Sans` / 得意黑, SIL OFL-1.1).
//!
//! Policy (2A):
//! - `FontFamily::Proportional`: `smiley_sans` primary (full CJK + Latin), preserving egui Emoji fallbacks.
//! - `FontFamily::Monospace`: keeps `Hack` primary for aligned console/code/numeric telemetry,
//!   inserts `smiley_sans` immediately after `Hack` for CJK log fallback, and preserves Emoji fallbacks.

use std::sync::Arc;

pub const SMILEY_SANS_KEY: &str = "smiley_sans";

/// Build `egui::FontDefinitions` with Smiley Sans installed as the unified default font.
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

    // Proportional: Smiley Sans first, followed by egui built-ins & Emoji fallbacks
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, SMILEY_SANS_KEY.to_owned());

    // Monospace: preserve Hack at index 0 for column alignment, insert Smiley Sans right after for CJK
    let mono = fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default();
    let insert_idx = if mono.is_empty() { 0 } else { 1 };
    mono.insert(insert_idx, SMILEY_SANS_KEY.to_owned());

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
