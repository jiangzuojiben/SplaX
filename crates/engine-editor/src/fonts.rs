//! Studio `egui` unified default font installer (`Smiley Sans` / 得意黑, SIL OFL-1.1)
//! with cross-platform OS CJK fallback probing.
//!
//! Policy (2A):
//! - `FontFamily::Proportional`: `[smiley_sans?, system_cjk_fallback?, Ubuntu-Light, ...Emoji]`
//! - `FontFamily::Monospace`: keeps `Hack` at index 0 for aligned console/code/numeric telemetry,
//!   followed by `[smiley_sans?, system_cjk_fallback?, ...Emoji]`.
//! - System CJK probing is compiled out on WebAssembly, Android, and iOS; on desktop it reads
//!   via a single bounded file handle (`<= 48 MiB`) and validates CJK glyph coverage (`'中'`, `'文'`)
//!   with matching `FontData.index` before inserting into `egui::FontDefinitions`.

use std::sync::Arc;

pub const SMILEY_SANS_KEY: &str = "smiley_sans";
pub const SYSTEM_CJK_FALLBACK_KEY: &str = "system_cjk_fallback";

/// Upper bound for reading a single OS CJK font file to guard against OOM on anomalous files.
#[cfg(all(
    not(target_arch = "wasm32"),
    not(target_os = "android"),
    not(target_os = "ios")
))]
const MAX_SYSTEM_CJK_FONT_BYTES: u64 = 48 * 1024 * 1024;

/// Maximum face indices probed within a `.ttc` font collection when selecting a valid CJK face.
const MAX_TTC_FACE_PROBE: u32 = 4;

struct ValidatedFontFace {
    bytes: Vec<u8>,
    face_index: u32,
}

/// Probe up to `MAX_TTC_FACE_PROBE` faces in `bytes` and return the first `face_index` that parses
/// cleanly and contains representative CJK glyphs (`'中'`, `'文'`).
fn select_valid_cjk_face_index(bytes: &[u8]) -> Option<u32> {
    (0..MAX_TTC_FACE_PROBE).find(|&idx| engine_ui::is_valid_cjk_font_bytes(bytes, idx))
}

/// Read a candidate font file using a single file handle capped at `MAX_SYSTEM_CJK_FONT_BYTES + 1`
/// bytes (no metadata-vs-read TOCTOU race and bounded memory usage).
#[cfg(all(
    not(target_arch = "wasm32"),
    not(target_os = "android"),
    not(target_os = "ios")
))]
fn read_bounded_font_file(path: &std::path::Path) -> Option<Vec<u8>> {
    use std::io::Read as _;

    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    let limit = MAX_SYSTEM_CJK_FONT_BYTES + 1;
    file.take(limit).read_to_end(&mut bytes).ok()?;
    if bytes.is_empty() || (bytes.len() as u64) > MAX_SYSTEM_CJK_FONT_BYTES {
        return None;
    }
    Some(bytes)
}

#[cfg(all(
    not(target_arch = "wasm32"),
    not(target_os = "android"),
    not(target_os = "ios")
))]
fn system_cjk_candidate_paths() -> Vec<std::path::PathBuf> {
    #[cfg(target_os = "windows")]
    {
        let root = std::env::var_os("WINDIR")
            .or_else(|| std::env::var_os("SystemRoot"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        let fonts_dir = root.join("Fonts");
        ["msyh.ttc", "msyh.ttf", "simhei.ttf", "Deng.ttf"]
            .into_iter()
            .map(|name| fonts_dir.join(name))
            .collect()
    }
    #[cfg(target_os = "macos")]
    {
        [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
        ]
        .into_iter()
        .map(std::path::PathBuf::from)
        .collect()
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/google-noto-sans-cjk-fonts/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
        .into_iter()
        .map(std::path::PathBuf::from)
        .collect()
    }
}

/// Locate and validate a crisp OS CJK fallback font on desktop platforms so rare Hanzi outside
/// Smiley Sans's subset never render as tofu boxes.
#[cfg(all(
    not(target_arch = "wasm32"),
    not(target_os = "android"),
    not(target_os = "ios")
))]
fn load_system_cjk_fallback() -> Option<ValidatedFontFace> {
    for path in system_cjk_candidate_paths() {
        let Some(bytes) = read_bounded_font_file(&path) else {
            continue;
        };
        if let Some(face_index) = select_valid_cjk_face_index(&bytes) {
            return Some(ValidatedFontFace { bytes, face_index });
        }
    }
    None
}

#[cfg(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))]
fn load_system_cjk_fallback() -> Option<ValidatedFontFace> {
    None
}

#[cfg(test)]
fn select_fallback_from_candidates(candidates: &[&[u8]]) -> Option<ValidatedFontFace> {
    for &raw in candidates {
        if let Some(face_index) = select_valid_cjk_face_index(raw) {
            return Some(ValidatedFontFace {
                bytes: raw.to_vec(),
                face_index,
            });
        }
    }
    None
}

fn build_font_definitions_from_parts(
    smiley_bytes: &'static [u8],
    fallback: Option<ValidatedFontFace>,
) -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    let has_smiley = !smiley_bytes.is_empty();

    let mut prop_next = 0usize;
    let mono_len_before = fonts
        .families
        .get(&egui::FontFamily::Monospace)
        .map_or(0, Vec::len);
    // Preserve `Hack` at index 0 in Monospace when present.
    let mut mono_next = if mono_len_before == 0 { 0 } else { 1 };

    if has_smiley {
        fonts.font_data.insert(
            SMILEY_SANS_KEY.to_owned(),
            Arc::new(egui::FontData::from_static(smiley_bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(prop_next, SMILEY_SANS_KEY.to_owned());
        prop_next += 1;

        let mono = fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default();
        let idx = mono_next.min(mono.len());
        mono.insert(idx, SMILEY_SANS_KEY.to_owned());
        mono_next = idx + 1;
    }

    if let Some(face) = fallback {
        let mut font_data = egui::FontData::from_owned(face.bytes);
        font_data.index = face.face_index;
        fonts
            .font_data
            .insert(SYSTEM_CJK_FALLBACK_KEY.to_owned(), Arc::new(font_data));

        let prop = fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default();
        let pidx = prop_next.min(prop.len());
        prop.insert(pidx, SYSTEM_CJK_FALLBACK_KEY.to_owned());

        let mono = fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default();
        let midx = mono_next.min(mono.len());
        mono.insert(midx, SYSTEM_CJK_FALLBACK_KEY.to_owned());
    }

    fonts
}

/// Build `egui::FontDefinitions` with Smiley Sans installed as the unified default font
/// plus a validated cross-platform OS CJK fallback inserted immediately after Smiley Sans.
pub fn build_default_font_definitions() -> egui::FontDefinitions {
    build_font_definitions_from_parts(engine_ui::default_font_bytes(), load_system_cjk_fallback())
}

/// Install Smiley Sans and OS CJK fallback fonts on the given Studio `egui::Context`.
pub fn install_default_fonts(ctx: &egui::Context) {
    ctx.set_fonts(build_default_font_definitions());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_preserved_default_chains(defs: &egui::FontDefinitions) {
        let prop = defs.families.get(&egui::FontFamily::Proportional).unwrap();
        assert!(
            prop.iter().any(|f| f == "Ubuntu-Light"),
            "Proportional fallback chain must preserve Ubuntu-Light: {prop:?}"
        );
        assert!(
            prop.iter().any(|f| f.to_ascii_lowercase().contains("emoji")),
            "Proportional fallback chain must preserve egui emoji fonts: {prop:?}"
        );

        let mono = defs.families.get(&egui::FontFamily::Monospace).unwrap();
        assert_eq!(mono.first().map(String::as_str), Some("Hack"));
        assert!(
            mono.iter().any(|f| f.to_ascii_lowercase().contains("emoji")),
            "Monospace fallback chain must preserve egui emoji fonts: {mono:?}"
        );
    }

    #[test]
    fn studio_font_definitions_install_smiley_sans_and_preserve_monospace_and_emoji() {
        let defs = build_default_font_definitions();
        assert!(defs.font_data.contains_key(SMILEY_SANS_KEY));
        assert_preserved_default_chains(&defs);

        let prop = defs.families.get(&egui::FontFamily::Proportional).unwrap();
        assert_eq!(prop.first().map(String::as_str), Some(SMILEY_SANS_KEY));

        let mono = defs.families.get(&egui::FontFamily::Monospace).unwrap();
        assert_eq!(mono.first().map(String::as_str), Some("Hack"));
        assert_eq!(mono.get(1).map(String::as_str), Some(SMILEY_SANS_KEY));

        if let Some(cjk_data) = defs.font_data.get(SYSTEM_CJK_FALLBACK_KEY) {
            assert_eq!(prop.get(1).map(String::as_str), Some(SYSTEM_CJK_FALLBACK_KEY));
            assert_eq!(mono.get(2).map(String::as_str), Some(SYSTEM_CJK_FALLBACK_KEY));
            assert!(engine_ui::is_valid_cjk_font_bytes(
                cjk_data.font.as_ref(),
                cjk_data.index
            ));
        }
    }

    #[test]
    fn cjk_font_fallback_handles_missing_and_malformed_candidates() {
        let valid_cjk = engine_ui::default_font_bytes();
        assert!(!valid_cjk.is_empty());
        let corrupt: &[u8] = b"CORRUPT_FONT_HEADER_0000000000000000";
        let truncated: &[u8] = &valid_cjk[..32.min(valid_cjk.len())];

        // 1. Normal: Smiley + valid system CJK fallback
        let defs_normal = build_font_definitions_from_parts(
            valid_cjk,
            select_fallback_from_candidates(&[valid_cjk]),
        );
        assert_preserved_default_chains(&defs_normal);
        let prop = &defs_normal.families[&egui::FontFamily::Proportional];
        let mono = &defs_normal.families[&egui::FontFamily::Monospace];
        assert_eq!(prop[0], SMILEY_SANS_KEY);
        assert_eq!(prop[1], SYSTEM_CJK_FALLBACK_KEY);
        assert_eq!(mono[0], "Hack");
        assert_eq!(mono[1], SMILEY_SANS_KEY);
        assert_eq!(mono[2], SYSTEM_CJK_FALLBACK_KEY);

        // 2. First candidate corrupt, second valid -> falls through cleanly to second
        let defs_second = build_font_definitions_from_parts(
            valid_cjk,
            select_fallback_from_candidates(&[corrupt, truncated, valid_cjk]),
        );
        assert!(defs_second.font_data.contains_key(SYSTEM_CJK_FALLBACK_KEY));
        assert_eq!(
            defs_second.families[&egui::FontFamily::Proportional][1],
            SYSTEM_CJK_FALLBACK_KEY
        );

        // 3. No embedded Smiley Sans -> system CJK fallback still installs at Proportional[0] / Monospace[1]
        let defs_no_smiley = build_font_definitions_from_parts(
            &[],
            select_fallback_from_candidates(&[valid_cjk]),
        );
        assert!(!defs_no_smiley.font_data.contains_key(SMILEY_SANS_KEY));
        assert!(defs_no_smiley.font_data.contains_key(SYSTEM_CJK_FALLBACK_KEY));
        assert_preserved_default_chains(&defs_no_smiley);
        assert_eq!(
            defs_no_smiley.families[&egui::FontFamily::Proportional][0],
            SYSTEM_CJK_FALLBACK_KEY
        );
        assert_eq!(
            defs_no_smiley.families[&egui::FontFamily::Monospace][1],
            SYSTEM_CJK_FALLBACK_KEY
        );

        // 4. No system font candidates -> Smiley Sans + default chains preserved
        let defs_no_sys =
            build_font_definitions_from_parts(valid_cjk, select_fallback_from_candidates(&[]));
        assert!(defs_no_sys.font_data.contains_key(SMILEY_SANS_KEY));
        assert!(!defs_no_sys.font_data.contains_key(SYSTEM_CJK_FALLBACK_KEY));
        assert_preserved_default_chains(&defs_no_sys);

        // 5. All candidates corrupt -> zero panic, no invalid font injected
        let defs_all_bad = build_font_definitions_from_parts(
            valid_cjk,
            select_fallback_from_candidates(&[&[], corrupt, truncated]),
        );
        assert!(!defs_all_bad.font_data.contains_key(SYSTEM_CJK_FALLBACK_KEY));
        assert_preserved_default_chains(&defs_all_bad);
    }
}
