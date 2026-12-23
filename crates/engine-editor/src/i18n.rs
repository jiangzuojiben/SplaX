//! SplaX Studio UI Internationalization (`i18n`) table loader, zero-alloc lookup API,
//! domain label translators, Settings language picker widgets, and AST integrity gate.
//!
//! Architectural boundary (Option A — L0/L4 separation):
//! - L0 (`engine_core::i18n`) owns `UiLanguage`, lock-free atomic state, RON persistence,
//!   and the single-pass `render_template` / `extract_placeholders` engine with zero JSON deps.
//! - L4 (`engine_editor::i18n`) embeds the 5 modular JSON tables under `assets/i18n/{zh_cn,en_us}/`
//!   at compile time into a `OnceLock<LocaleStore>` (`HashMap` for `O(1)` zero-allocation lookups),
//!   keeping shipping Players and WASM binaries free of editor strings.

pub use engine_core::i18n::{
    UI_PREFERENCES_REL_PATH, UiLanguage, current_language, extract_placeholders,
    init_language_from_disk, is_zh, project_preferences_path, reload_language_from_disk,
    render_template, set_and_save_language, set_language, user_preferences_path,
};

use engine_command::command::CameraPreset;
use engine_core::camera::ProjectionMode;
use engine_core::platform::RenderQualityTier;
use engine_core::render_settings::{
    FootprintShape, LitEdgeMode, MaterialDitherRule, NormalMapSpace, SemanticMotionKind,
    VolumeStylizeMode,
};
use engine_render_config::render_settings::{
    BloomFftSize, BloomSpace, ChromaticAberrationMode, CustomLutDomain, DebugQuadPreset, DebugView,
    DebugViewCategory, DitherMode, DofMode, DofStage, EdgeSupersampleMode, ExposureMode, GiTier,
    GlyphCharsetMode, GlyphColorMode, PainterlyMedium, PainterlyReliefLightMode, ShadowFilterMode,
    SortMode, StylizationPipelineMode, TonemapperKind, UpscalerMode,
    WorkingColorSpace,
};
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::OnceLock;

/// Ordered list of modular locale JSON files shipped under `assets/i18n/<lang>/<module>.json`.
pub const LOCALE_MODULES: &[&str] = &["common", "studio", "panels", "inspector", "harness"];

const ZH_CN_MODULE_SOURCES: &[(&str, &str)] = &[
    ("common", include_str!("../../../assets/i18n/zh_cn/common.json")),
    ("studio", include_str!("../../../assets/i18n/zh_cn/studio.json")),
    ("panels", include_str!("../../../assets/i18n/zh_cn/panels.json")),
    (
        "inspector",
        include_str!("../../../assets/i18n/zh_cn/inspector.json"),
    ),
    (
        "harness",
        include_str!("../../../assets/i18n/zh_cn/harness.json"),
    ),
];

const EN_US_MODULE_SOURCES: &[(&str, &str)] = &[
    ("common", include_str!("../../../assets/i18n/en_us/common.json")),
    ("studio", include_str!("../../../assets/i18n/en_us/studio.json")),
    ("panels", include_str!("../../../assets/i18n/en_us/panels.json")),
    (
        "inspector",
        include_str!("../../../assets/i18n/en_us/inspector.json"),
    ),
    (
        "harness",
        include_str!("../../../assets/i18n/en_us/harness.json"),
    ),
];

/// Return raw compile-time embedded `(module_name, json_str)` slices for a language.
pub fn raw_locale_module_sources(lang: UiLanguage) -> &'static [(&'static str, &'static str)] {
    match lang {
        UiLanguage::ZhCn => ZH_CN_MODULE_SOURCES,
        UiLanguage::EnUs => EN_US_MODULE_SOURCES,
    }
}

struct LocaleStore {
    zh_cn: HashMap<String, String>,
    en_us: HashMap<String, String>,
}

impl LocaleStore {
    fn load() -> Self {
        Self {
            zh_cn: parse_module_sources("zh_cn", ZH_CN_MODULE_SOURCES),
            en_us: parse_module_sources("en_us", EN_US_MODULE_SOURCES),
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

fn parse_module_sources(
    lang_code: &str,
    sources: &[(&'static str, &'static str)],
) -> HashMap<String, String> {
    let mut merged = HashMap::new();
    for &(module_name, raw_json) in sources {
        let map: HashMap<String, String> = serde_json::from_str(raw_json).unwrap_or_else(|e| {
            panic!(
                "Failed parsing embedded i18n table assets/i18n/{lang_code}/{module_name}.json: {e}"
            )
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

/// Zero-allocation `O(1)` lookup of a localized static UI string by semantic key for the active
/// language. Falls back `active -> en_us -> key` without panicking.
///
/// Always annotate call sites with a non-empty inline English wording comment, e.g.:
/// `t("i18n.interface_language") /* Interface Language: */`.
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

/// Format a localized template string by semantic key for the active language using single-pass
/// `{name}` interpolation (`{{` / `}}` literal brace escapes).
pub fn tf(key: &'static str, args: &[(&str, &dyn fmt::Display)]) -> String {
    tf_lang(current_language(), key, args)
}

/// Format a localized template string for an explicit `UiLanguage`.
pub fn tf_lang(lang: UiLanguage, key: &'static str, args: &[(&str, &dyn fmt::Display)]) -> String {
    render_template(t_lang(lang, key), args)
}

// ═══════════════════════════════════════════════════════════════════════════
// Reusable Language Picker Widgets
// ═══════════════════════════════════════════════════════════════════════════

/// Render a full Settings-style language selector row (`简体中文 (默认)` | `English`).
/// Immediately switches active language and persists to disk when clicked.
pub fn draw_language_selector_row(
    ui: &mut egui::Ui,
    project_root: Option<&Path>,
) -> Option<UiLanguage> {
    let cur = current_language();
    let mut changed = None;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(t("i18n.interface_language") /* Interface Language: */).strong(),
        );
        for lang in UiLanguage::ALL {
            let label = match lang {
                UiLanguage::ZhCn => "简体中文 (默认)",
                UiLanguage::EnUs => "English",
            };
            if ui.selectable_label(cur == lang, label).clicked() && cur != lang {
                if let Err(err) = set_and_save_language(lang, project_root) {
                    log::warn!("Failed persisting UI language preference: {err}");
                }
                changed = Some(lang);
            }
        }
    });
    changed
}

/// Render menu radio items for `Edit → 语言 / Language` submenu.
pub fn draw_language_menu_items(
    ui: &mut egui::Ui,
    project_root: Option<&Path>,
) -> Option<UiLanguage> {
    let cur = current_language();
    let mut changed = None;
    for lang in UiLanguage::ALL {
        let label = match lang {
            UiLanguage::ZhCn => "简体中文 (默认)",
            UiLanguage::EnUs => "English",
        };
        if ui.selectable_label(cur == lang, label).clicked() {
            if cur != lang {
                if let Err(err) = set_and_save_language(lang, project_root) {
                    log::warn!("Failed persisting UI language preference: {err}");
                }
                changed = Some(lang);
            }
            ui.close_menu();
        }
    }
    changed
}

/// Render a compact 1-click language badge (`中文` / `EN`) for the status bar or quick settings.
pub fn draw_compact_language_toggle(
    ui: &mut egui::Ui,
    project_root: Option<&Path>,
) -> Option<UiLanguage> {
    let cur = current_language();
    let next = match cur {
        UiLanguage::ZhCn => UiLanguage::EnUs,
        UiLanguage::EnUs => UiLanguage::ZhCn,
    };
    let tooltip = t("i18n.current_language_english_click_switch") /* Current language: English (click to switch to 简体中文) */;
    if ui
        .small_button(cur.short_badge())
        .on_hover_text(tooltip)
        .clicked()
    {
        if let Err(err) = set_and_save_language(next, project_root) {
            log::warn!("Failed persisting UI language preference: {err}");
        }
        return Some(next);
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// Localized Display Labels for Core & Render-Config Enums
// ═══════════════════════════════════════════════════════════════════════════

pub fn render_quality_tier_label(tier: RenderQualityTier) -> &'static str {
    match tier {
        RenderQualityTier::High => t("enum.render_quality_tier.desktop_high") /* Desktop (High) */,
        RenderQualityTier::Medium => {
            t("enum.render_quality_tier.webgpu_medium") /* WebGPU (Medium) */
        }
        RenderQualityTier::Mobile => t("enum.render_quality_tier.mobile") /* Mobile */,
    }
}

pub fn projection_mode_label(mode: ProjectionMode) -> &'static str {
    match mode {
        ProjectionMode::Perspective => t("enum.projection_mode.perspective") /* Perspective */,
        ProjectionMode::Orthographic => t("enum.projection_mode.orthographic") /* Orthographic */,
    }
}

pub fn camera_preset_label(preset: CameraPreset) -> &'static str {
    match preset {
        CameraPreset::Isometric => t("enum.camera_preset.isometric") /* Isometric */,
        CameraPreset::Perspective => t("enum.camera_preset.perspective") /* Perspective */,
        CameraPreset::Front => t("enum.camera_preset.front") /* Front */,
        CameraPreset::Top => t("enum.camera_preset.top") /* Top */,
        CameraPreset::Side => t("enum.camera_preset.side") /* Side */,
    }
}

pub fn pipeline_mode_label(mode: StylizationPipelineMode) -> &'static str {
    match mode {
        StylizationPipelineMode::None => {
            t("enum.pipeline_mode.none_raw_hdr_pbr") /* None (Raw HDR PBR) */
        }
        StylizationPipelineMode::StylizedHdrToPixel => {
            t("enum.pipeline_mode.pixel_art_hdr_pixel") /* Pixel Art (HDR -> Pixel) */
        }
        StylizationPipelineMode::PainterlyImpasto => {
            t("enum.pipeline_mode.painterly_impasto_3dgs") /* Painterly Impasto (3DGS) */
        }
        StylizationPipelineMode::GlyphAscii => {
            t("enum.pipeline_mode.glyph_ascii_3dgs") /* Glyph / ASCII (3DGS) */
        }
    }
}

pub fn painterly_medium_label(m: PainterlyMedium) -> &'static str {
    match m {
        PainterlyMedium::Oil => {
            t("enum.painterly_medium.oil_painting_sculpted") /* Oil Painting (Sculpted) */
        }
        PainterlyMedium::Impasto => {
            t("enum.painterly_medium.thick_impasto_heavy_body") /* Thick Impasto (Heavy-Body) */
        }
        PainterlyMedium::Watercolor => {
            t("enum.painterly_medium.watercolor_cold_press_wash") /* Watercolor (Cold-Press Wash) */
        }
        PainterlyMedium::AnimeCel => {
            t("enum.painterly_medium.anime_cel_hand_painted") /* Anime Cel (Hand-Painted) */
        }
    }
}

pub fn painterly_relief_light_label(m: PainterlyReliefLightMode) -> &'static str {
    match m {
        PainterlyReliefLightMode::SceneSun => {
            t("enum.painterly_relief_light.scene_sun_direction") /* Scene Sun Direction */
        }
        PainterlyReliefLightMode::Point2D => {
            t("enum.painterly_relief_light.movable_2d_point_light") /* Movable 2D Point Light */
        }
    }
}

pub fn glyph_charset_label(m: GlyphCharsetMode) -> &'static str {
    match m {
        GlyphCharsetMode::AsciiDensity => {
            t("enum.glyph_charset.ascii_density") /* ASCII Density (. : - = + * # % @) */
        }
        GlyphCharsetMode::BlockShade => {
            t("enum.glyph_charset.block_stipple_shade") /* Block / Stipple Shade */
        }
        GlyphCharsetMode::BotanicalGlyph => {
            t("enum.glyph_charset.botanical_organic_glyphs") /* Botanical / Organic Glyphs */
        }
        GlyphCharsetMode::CustomAtlas => {
            t("enum.glyph_charset.custom_dynamictexture_atlas") /* Custom DynamicTexture Atlas */
        }
    }
}

pub fn glyph_color_label(m: GlyphColorMode) -> &'static str {
    match m {
        GlyphColorMode::QuantizedSplatColor => {
            t("enum.glyph_color.quantized_3dgs_scene_color") /* Quantized 3DGS Scene Color */
        }
        GlyphColorMode::MonochromeTinted => {
            t("enum.glyph_color.monochrome_tinted") /* Monochrome Tinted */
        }
        GlyphColorMode::TerminalDuotone => {
            t("enum.glyph_color.terminal_duotone") /* Terminal Duotone */
        }
    }
}

pub fn footprint_shape_label(fp: FootprintShape) -> &'static str {
    match fp {
        FootprintShape::SoftGaussian => t("enum.footprint_shape.soft_gaussian") /* Soft Gaussian */,
        FootprintShape::HardDisc => t("enum.footprint_shape.hard_disc") /* Hard Disc */,
        FootprintShape::Square => t("enum.footprint_shape.square_brick") /* Square Brick */,
        FootprintShape::Diamond => t("enum.footprint_shape.diamond") /* Diamond */,
        FootprintShape::Chip => t("enum.footprint_shape.chipped_stone") /* Chipped Stone */,
        FootprintShape::Cross => t("enum.footprint_shape.cross") /* Cross */,
        FootprintShape::Star => t("enum.footprint_shape.star") /* Star */,
        FootprintShape::Wedge => t("enum.footprint_shape.wedge") /* Wedge */,
    }
}

pub fn dither_mode_label(m: DitherMode) -> &'static str {
    match m {
        DitherMode::None => t("enum.dither_mode.none") /* None */,
        DitherMode::Bayer4x4 => t("enum.dither_mode.bayer_4x4") /* Bayer 4x4 */,
        DitherMode::Bayer8x8 => t("enum.dither_mode.bayer_8x8") /* Bayer 8x8 */,
        DitherMode::Checker => t("enum.dither_mode.checkerboard") /* Checkerboard */,
        DitherMode::Diagonal => t("enum.dither_mode.diagonal_hatch") /* Diagonal Hatch */,
        DitherMode::BlueNoise => t("enum.dither_mode.blue_noise_64x64") /* Blue Noise 64x64 */,
    }
}

pub fn material_dither_rule_label(m: MaterialDitherRule) -> &'static str {
    match m {
        MaterialDitherRule::SceneDefault => {
            t("enum.material_dither_rule.scene_default") /* Scene Default */
        }
        MaterialDitherRule::None => {
            t("enum.material_dither_rule.no_dither_hard_bands") /* No Dither (Hard Bands) */
        }
        MaterialDitherRule::Bayer2x2 => "Bayer 2×2",
        MaterialDitherRule::Bayer4x4 => "Bayer 4×4",
        MaterialDitherRule::BlueNoise => {
            t("enum.material_dither_rule.blue_noise") /* Blue Noise */
        }
    }
}

pub fn lit_edge_mode_label(m: LitEdgeMode) -> &'static str {
    match m {
        LitEdgeMode::Off => t("enum.lit_edge_mode.standard_ink_outline") /* Standard Ink Outline */,
        LitEdgeMode::LitSideWarm => {
            t("enum.lit_edge_mode.lit_side_warm_edge") /* Lit-Side Warm Edge */
        }
        LitEdgeMode::AllWarm => t("enum.lit_edge_mode.all_edges_warm") /* All Edges Warm */,
    }
}

pub fn edge_supersample_label(m: EdgeSupersampleMode) -> &'static str {
    match m {
        EdgeSupersampleMode::Off => t("enum.edge_supersample.off") /* Off */,
        EdgeSupersampleMode::Auto => {
            t("enum.edge_supersample.auto_pixel_vote_1x_coverage") /* Auto (Pixel=Vote, 1x=Coverage) */
        }
        EdgeSupersampleMode::EdgeVote2x2 => {
            t("enum.edge_supersample.n_2x2_majority_vote") /* 2x2 Majority Vote */
        }
        EdgeSupersampleMode::EdgeCoverage2x2 => {
            t("enum.edge_supersample.n_2x2_smooth_coverage") /* 2x2 Smooth Coverage */
        }
    }
}

pub fn sort_mode_label(m: SortMode) -> &'static str {
    match m {
        SortMode::GpuRadix => t("enum.sort_mode.gpu_radix") /* GPU Radix */,
        SortMode::CpuCounting => t("enum.sort_mode.cpu_counting") /* CPU Counting */,
    }
}

pub fn gi_tier_label(tier: GiTier) -> &'static str {
    match tier {
        GiTier::SkyShOnly => t("enum.gi_tier.tier_1_sky_sh_ibl") /* Tier 1: Sky SH + IBL */,
        GiTier::SurfelVct => {
            t("enum.gi_tier.tier_1_near_ssilvb_world_rc") /* Tier 1: Near SSILVB + World RC (No SSR) */
        }
        GiTier::WorldRcVctSsr => {
            t("enum.gi_tier.tier_2_ssilvb_world_rc_ssr") /* Tier 2: SSILVB + World RC + SSR */
        }
    }
}

pub fn shadow_filter_label(m: ShadowFilterMode) -> &'static str {
    match m {
        ShadowFilterMode::CrispPixelSnapped => {
            t("enum.shadow_filter.crisp_pixel_snapped") /* Crisp Pixel-Snapped */
        }
        ShadowFilterMode::BayerDithered => {
            t("enum.shadow_filter.bayer_4x4_dithered") /* Bayer 4x4 Dithered */
        }
        ShadowFilterMode::SmoothPcf => t("enum.shadow_filter.soft_rt_smooth") /* Soft RT (Smooth) */,
        ShadowFilterMode::Pcss => t("enum.shadow_filter.soft_rt_pcss") /* Soft RT (PCSS) */,
    }
}

pub fn working_space_label(s: WorkingColorSpace) -> &'static str {
    match s {
        WorkingColorSpace::LinearSrgb => {
            t("enum.working_space.linear_srgb_rec_709") /* Linear sRGB (Rec.709) */
        }
        WorkingColorSpace::AcesCg => "ACEScg (AP1)",
    }
}

pub fn tonemapper_label(tm: TonemapperKind) -> &'static str {
    match tm {
        TonemapperKind::AcesFilmic => {
            t("enum.tonemapper.aces_filmic_ue_5_9") /* ACES Filmic (UE 5.9) */
        }
        TonemapperKind::AgX => "AgX",
        TonemapperKind::PbrNeutral => t("enum.tonemapper.pbr_neutral") /* PBR Neutral */,
        TonemapperKind::None => t("enum.tonemapper.none_linear_clamp") /* None (Linear Clamp) */,
    }
}

pub fn custom_lut_domain_label(d: CustomLutDomain) -> &'static str {
    match d {
        CustomLutDomain::SrgbDisplay => {
            t("enum.custom_lut_domain.display_srgb_post_tonemap") /* Display sRGB (Post-Tonemap) */
        }
        CustomLutDomain::LinearWorking => {
            t("enum.custom_lut_domain.linear_working_pre_tonemap") /* Linear Working (Pre-Tonemap) */
        }
    }
}

pub fn exposure_mode_label(m: ExposureMode) -> &'static str {
    match m {
        ExposureMode::Manual => t("enum.exposure_mode.manual_ev100") /* Manual (EV100) */,
        ExposureMode::AutoHistogram => {
            t("enum.exposure_mode.auto_histogram_64_bin") /* Auto Histogram (64-bin) */
        }
    }
}

pub fn bloom_fft_size_label(s: BloomFftSize) -> &'static str {
    match s {
        BloomFftSize::Low256 => t("enum.bloom_fft_size.n_256_256_fast") /* 256×256 (Fast) */,
        BloomFftSize::Medium512 => {
            t("enum.bloom_fft_size.n_512_512_balanced") /* 512×512 (Balanced) */
        }
        BloomFftSize::High1024 => t("enum.bloom_fft_size.n_1024_1024_ultra") /* 1024×1024 (Ultra) */,
    }
}

pub fn bloom_space_label(s: BloomSpace) -> &'static str {
    match s {
        BloomSpace::PixelGrid => t("enum.bloom_space.pixel_grid") /* Pixel Grid */,
        BloomSpace::FullRes => t("enum.bloom_space.smooth_full_res") /* Smooth Full-Res */,
    }
}

pub fn ca_mode_label(m: ChromaticAberrationMode) -> &'static str {
    match m {
        ChromaticAberrationMode::Radial => {
            t("enum.ca_mode.radial_lens_dispersion") /* Radial Lens Dispersion */
        }
        ChromaticAberrationMode::DirectionalScanline => {
            t("enum.ca_mode.directional_scanline_streaks") /* Directional Scanline Streaks */
        }
    }
}

pub fn upscaler_mode_label(m: UpscalerMode) -> &'static str {
    match m {
        UpscalerMode::Off => t("enum.upscaler_mode.off_native") /* Off (Native) */,
        UpscalerMode::Taa => t("enum.upscaler_mode.taa_temporal_aa") /* TAA (Temporal AA) */,
        UpscalerMode::Fsr1Spatial => {
            t("enum.upscaler_mode.fsr_1_0_spatial") /* FSR 1.0 (Spatial) */
        }
        UpscalerMode::Fsr2Temporal => {
            t("enum.upscaler_mode.fsr_2_temporal_upscale") /* FSR 2 (Temporal Upscale) */
        }
    }
}

pub fn dof_mode_label(m: DofMode) -> &'static str {
    match m {
        DofMode::Off => t("enum.dof_mode.off") /* Off */,
        DofMode::PhysicalLens => {
            t("enum.dof_mode.physical_lens_telephoto") /* Physical Lens (Telephoto) */
        }
        DofMode::TiltShift => t("enum.dof_mode.tilt_shift_miniature") /* Tilt-Shift (Miniature) */,
    }
}

pub fn dof_stage_label(s: DofStage) -> &'static str {
    match s {
        DofStage::PreStylizeHdr => {
            t("enum.dof_stage.pre_stylize_hdr_optical") /* Pre-Stylize HDR (Optical) */
        }
        DofStage::PostStylizeVirtual => {
            t("enum.dof_stage.post_stylize_virtual") /* Post-Stylize Virtual */
        }
    }
}

pub fn alpha_mode_label(m: engine_splat::AlphaMode) -> &'static str {
    match m {
        engine_splat::AlphaMode::Auto => {
            t("inspector.pixel_material.alpha_mode_auto") /* Auto (Translucent) */
        }
        engine_splat::AlphaMode::Opaque => {
            t("inspector.pixel_material.alpha_mode_opaque") /* Opaque */
        }
        engine_splat::AlphaMode::Mask => {
            t("inspector.pixel_material.alpha_mode_mask") /* Alpha Mask */
        }
        engine_splat::AlphaMode::BayerDither => {
            t("inspector.pixel_material.alpha_mode_bayer_dither") /* Bayer 4x4 Alpha Dither */
        }
        engine_splat::AlphaMode::Translucent => {
            t("inspector.pixel_material.alpha_mode_translucent") /* Translucent Blend */
        }
    }
}

pub fn vol_stylize_label(m: VolumeStylizeMode) -> &'static str {
    match m {
        VolumeStylizeMode::SceneDefault => t("enum.vol_stylize.scene_default") /* Scene Default */,
        VolumeStylizeMode::Pixelized => {
            t("enum.vol_stylize.pixelized_palette_dither") /* Pixelized (Palette + Dither) */
        }
    }
}

pub fn normal_map_space_label(s: NormalMapSpace) -> &'static str {
    match s {
        NormalMapSpace::ObjectSpace => t("enum.normal_map_space.object_space") /* Object Space */,
        NormalMapSpace::TangentSpace => {
            t("enum.normal_map_space.tangent_space") /* Tangent Space */
        }
    }
}

pub fn semantic_motion_kind_label(k: SemanticMotionKind) -> &'static str {
    match k {
        SemanticMotionKind::Static => t("enum.semantic_motion_kind.static") /* Static */,
        SemanticMotionKind::CurlCanopy => {
            t("enum.semantic_motion_kind.curl_canopy") /* Curl Canopy */
        }
        SemanticMotionKind::GustWave => t("enum.semantic_motion_kind.gust_wave") /* Gust Wave */,
        SemanticMotionKind::Pendulum => t("enum.semantic_motion_kind.pendulum") /* Pendulum */,
        SemanticMotionKind::RadialBreath => {
            t("enum.semantic_motion_kind.radial_breath") /* Radial Breath */
        }
        SemanticMotionKind::HoverBob => t("enum.semantic_motion_kind.hover_bob") /* Hover Bob */,
        SemanticMotionKind::AxisRotate => {
            t("enum.semantic_motion_kind.axis_rotate") /* Axis Rotate */
        }
        SemanticMotionKind::ClothFlutter => {
            t("enum.semantic_motion_kind.cloth_flutter") /* Cloth Flutter */
        }
    }
}

pub fn bloom_kernel_preset_label(uri: &str, fallback_en: &'static str) -> &'static str {
    match uri {
        "res://assets/bloom_kernels/optical_airy.exr" => {
            t("enum.bloom_kernel.optical_airy_default") /* Optical Airy (Default) */
        }
        "res://assets/bloom_kernels/starburst_6blade.exr" => {
            t("enum.bloom_kernel.n_6_blade_starburst") /* 6-Blade Starburst */
        }
        "res://assets/bloom_kernels/starburst_8blade.exr" => {
            t("enum.bloom_kernel.n_8_blade_starburst") /* 8-Blade Starburst */
        }
        "res://assets/bloom_kernels/anamorphic_streak.exr" => {
            t("enum.bloom_kernel.anamorphic_streak") /* Anamorphic Streak */
        }
        "res://assets/bloom_kernels/film_halation.exr" => {
            t("enum.bloom_kernel.n_35mm_film_halation") /* 35mm Film Halation */
        }
        _ => fallback_en,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Localized Labels for All 47 Debug Views, 6 Categories & Quad Presets
// ═══════════════════════════════════════════════════════════════════════════

pub fn debug_view_category_label(cat: DebugViewCategory) -> &'static str {
    match cat {
        DebugViewCategory::Composite => {
            t("debug_view.cat.composite_postfx") /* Composite & PostFX */
        }
        DebugViewCategory::DirectLighting => {
            t("debug_view.cat.direct_lighting") /* Direct Lighting */
        }
        DebugViewCategory::IndirectGi => {
            t("debug_view.cat.indirect_lighting_gi") /* Indirect Lighting & GI */
        }
        DebugViewCategory::Lookdev => t("debug_view.cat.lighting_lookdev") /* Lighting Lookdev */,
        DebugViewCategory::GBufferMaterial => {
            t("debug_view.cat.g_buffer_material") /* G-Buffer & Material */
        }
        DebugViewCategory::DiagnosticsAndVolume => {
            t("debug_view.cat.exposure_sim_volume") /* Exposure, Sim & Volume */
        }
    }
}

pub fn debug_view_label(dv: DebugView) -> &'static str {
    match dv {
        DebugView::Final => t("debug_view.full.final_pixel_art") /* Final Pixel Art */,
        DebugView::RawSplats => t("debug_view.full.raw_splats_no_post") /* Raw Splats (No Post) */,
        DebugView::PreTonemapHdr => t("debug_view.full.pre_tonemap_hdr") /* Pre-Tonemap HDR */,
        DebugView::Bloom => t("debug_view.full.bloom_contribution") /* Bloom Contribution */,
        DebugView::DirectLighting => {
            t("debug_view.full.direct_lighting_total") /* Direct Lighting (Total) */
        }
        DebugView::DirectDiffuse => t("debug_view.full.direct_diffuse") /* Direct Diffuse */,
        DebugView::DirectSpecular => t("debug_view.full.direct_specular") /* Direct Specular */,
        DebugView::Shadows => t("debug_view.full.shadow_visibility") /* Shadow Visibility */,
        DebugView::ShadowCascades => {
            t("debug_view.full.csm_shadow_cascades") /* CSM Shadow Cascades */
        }
        DebugView::ShadowAdaptiveSpp => "Shadow Adaptive SPP Heatmap",
        DebugView::LightComplexity => {
            t("debug_view.full.light_complexity_froxel") /* Light Complexity (Froxel) */
        }
        DebugView::IndirectLighting => {
            t("debug_view.full.indirect_lighting_total") /* Indirect Lighting (Total) */
        }
        DebugView::IndirectGi => {
            t("debug_view.full.indirect_diffuse_gi") /* Indirect Diffuse (GI) */
        }
        DebugView::Reflections => {
            t("debug_view.full.indirect_specular_reflections") /* Indirect Specular (Reflections) */
        }
        DebugView::SkyIbl => t("debug_view.full.sky_ibl_only") /* Sky IBL Only */,
        DebugView::SurfelVct => t("debug_view.full.near_gi_ssilvb") /* Near GI (SSILVB) */,
        DebugView::WorldRc => {
            t("debug_view.full.world_3d_rc_radiance_cascades") /* World 3D RC (Radiance Cascades) */
        }
        DebugView::GiSkyTransmittance => "GI Sky Transmittance",
        DebugView::GiProbeConfidence => "GI Probe Confidence & Sky Fallback",
        DebugView::GiVariance => "GI Temporal Luminance Variance",
        DebugView::GiBvhExhaustion => "GI BVH Traversal Exhaustion",
        DebugView::GiBounceCacheMiss => "GI Multi-Bounce Cache Miss",
        DebugView::GiSurfacePatchId => "GI Surface Cache Patch ID",
        DebugView::Ssr => t("debug_view.full.hi_z_ssr_only") /* Hi-Z SSR Only */,
        DebugView::Ao => t("debug_view.full.hybrid_ao_voxel_gtao") /* Hybrid AO (Voxel + GTAO) */,
        DebugView::BentNormals => t("debug_view.full.bent_normals") /* Bent Normals */,
        DebugView::Clay => t("debug_view.full.clay_lighting_no_albedo") /* Clay Lighting (No Albedo) */,
        DebugView::LightingOnly => {
            t("debug_view.full.lighting_only_pure_irradiance") /* Lighting Only (Pure Irradiance) */
        }
        DebugView::DetailLighting => {
            t("debug_view.full.detail_lighting_0_18_grey") /* Detail Lighting (0.18 Grey) */
        }
        DebugView::BaseColor => t("debug_view.full.base_color_albedo") /* Base Color (Albedo) */,
        DebugView::Normals => t("debug_view.full.surface_normals") /* Surface Normals */,
        DebugView::Roughness => t("debug_view.full.roughness") /* Roughness */,
        DebugView::Metallic => t("debug_view.full.metallic") /* Metallic */,
        DebugView::MaterialAo => t("debug_view.full.material_ao") /* Material AO */,
        DebugView::Emissive => t("debug_view.full.emissive") /* Emissive */,
        DebugView::ShadingModel => t("debug_view.full.shading_model_id") /* Shading Model ID */,
        DebugView::PbrValidator => {
            t("debug_view.full.pbr_albedo_validator") /* PBR Albedo Validator */
        }
        DebugView::Depth => t("debug_view.full.linear_depth") /* Linear Depth */,
        DebugView::KindId => t("debug_view.full.entity_kind_id") /* Entity / Kind ID */,
        DebugView::FalseColorExposure => {
            t("debug_view.full.false_color_exposure_ev") /* False Color Exposure (EV) */
        }
        DebugView::NanInfDetector => t("debug_view.full.nan_inf_detector") /* NaN / Inf Detector */,
        DebugView::MpmVelocity => {
            t("debug_view.full.mpm_velocity_heatmap") /* MPM Velocity Heatmap */
        }
        DebugView::MpmStress => {
            t("debug_view.full.mpm_stress_j_heatmap") /* MPM Stress / J Heatmap */
        }
        DebugView::VolumeSegments => {
            t("debug_view.full.volume_segments_smolder") /* Volume Segments (Smolder) */
        }
        DebugView::VolumeShadows => {
            t("debug_view.full.volumetric_shadows_4_moment") /* Volumetric Shadows (4-Moment) */
        }
        DebugView::VolumeAdaptiveGroups => {
            t("debug_view.full.volume_adaptive_groups") /* Volume Adaptive Groups */
        }
        DebugView::VolumeDensity => {
            t("debug_view.full.volume_integrated_density") /* Volume Integrated Density */
        }
        DebugView::VolSplatTransmittance => {
            t("debug_view.full.volumetric_gaussian_transmittance") /* Volumetric Gaussian Transmittance */
        }
        DebugView::VolSplatOverdraw => {
            t("debug_view.full.volumetric_gaussian_overdraw") /* Volumetric Gaussian Overdraw */
        }
        DebugView::WaterDepth => {
            t("debug_view.full.water_optical_depth_shoreline") /* Water Optical Depth & Shoreline */
        }
        DebugView::WaterNormals => {
            t("debug_view.full.water_wave_normals_fft_ripples") /* Water Wave Normals (FFT + Ripples) */
        }
        DebugView::WaterRefraction => {
            t("debug_view.full.water_refraction_caustics") /* Water Refraction & Caustics */
        }
        DebugView::WaterReflection => {
            t("debug_view.full.water_reflections_ssr_surfel_sky") /* Water Reflections (SSR + Surfel + Sky) */
        }
        DebugView::ChemistryField => {
            t("debug_view.full.chemistry_field") /* Chemistry Field (Elemental Reactions) */
        }
        DebugView::LodLevel => "LOD Level & Density Heatmap",
        DebugView::HlodClusters => "HLOD Clusters & Proxies",
    }
}

pub fn debug_view_short_label(dv: DebugView) -> &'static str {
    match dv {
        DebugView::Final => t("debug_view.short.final") /* Final */,
        DebugView::RawSplats => t("debug_view.short.raw") /* Raw */,
        DebugView::PreTonemapHdr => t("debug_view.short.pre_tm_hdr") /* Pre-TM HDR */,
        DebugView::Bloom => t("debug_view.short.bloom") /* Bloom */,
        DebugView::DirectLighting => t("debug_view.short.direct") /* Direct */,
        DebugView::DirectDiffuse => t("debug_view.short.direct_diff") /* Direct Diff */,
        DebugView::DirectSpecular => t("debug_view.short.direct_spec") /* Direct Spec */,
        DebugView::Shadows => t("debug_view.short.shadows") /* Shadows */,
        DebugView::ShadowCascades => t("debug_view.short.csm_cascades") /* CSM Cascades */,
        DebugView::ShadowAdaptiveSpp => "Shadow SPP",
        DebugView::LightComplexity => t("debug_view.short.light_cplx") /* Light Cplx */,
        DebugView::IndirectLighting => t("debug_view.short.indirect") /* Indirect */,
        DebugView::IndirectGi => t("debug_view.short.indirect_gi") /* Indirect GI */,
        DebugView::Reflections => t("debug_view.short.reflections") /* Reflections */,
        DebugView::SkyIbl => t("debug_view.short.sky_ibl") /* Sky IBL */,
        DebugView::SurfelVct => t("debug_view.short.near_gi_ssil") /* Near GI (SSIL) */,
        DebugView::WorldRc => t("debug_view.short.world_3d_rc") /* World 3D RC */,
        DebugView::GiSkyTransmittance => "GI Sky Trans",
        DebugView::GiProbeConfidence => "GI Conf",
        DebugView::GiVariance => "GI Variance",
        DebugView::GiBvhExhaustion => "GI BVH Exh",
        DebugView::GiBounceCacheMiss => "GI Bounce Miss",
        DebugView::GiSurfacePatchId => "GI Patch ID",
        DebugView::Ssr => "SSR",
        DebugView::Ao => t("debug_view.short.hybrid_ao") /* Hybrid AO */,
        DebugView::BentNormals => t("debug_view.short.bent_norm") /* Bent Norm */,
        DebugView::Clay => t("debug_view.short.clay") /* Clay */,
        DebugView::LightingOnly => t("debug_view.short.lighting_only") /* Lighting Only */,
        DebugView::DetailLighting => t("debug_view.short.detail_light") /* Detail Light */,
        DebugView::BaseColor => t("debug_view.short.base_color") /* Base Color */,
        DebugView::Normals => t("debug_view.short.normals") /* Normals */,
        DebugView::Roughness => t("debug_view.short.roughness") /* Roughness */,
        DebugView::Metallic => t("debug_view.short.metallic") /* Metallic */,
        DebugView::MaterialAo => t("debug_view.short.mat_ao") /* Mat AO */,
        DebugView::Emissive => t("debug_view.short.emissive") /* Emissive */,
        DebugView::ShadingModel => t("debug_view.short.shading_id") /* Shading ID */,
        DebugView::PbrValidator => t("debug_view.short.pbr_valid") /* PBR Valid */,
        DebugView::Depth => t("debug_view.short.depth") /* Depth */,
        DebugView::KindId => t("debug_view.short.kind_id") /* Kind ID */,
        DebugView::FalseColorExposure => t("debug_view.short.ev_heatmap") /* EV Heatmap */,
        DebugView::NanInfDetector => "NaN / Inf",
        DebugView::MpmVelocity => t("debug_view.short.mpm_vel") /* MPM Vel */,
        DebugView::MpmStress => t("debug_view.short.mpm_stress") /* MPM Stress */,
        DebugView::VolumeSegments => t("debug_view.short.vol_seg") /* Vol Seg */,
        DebugView::VolumeShadows => t("debug_view.short.vol_shadow") /* Vol Shadow */,
        DebugView::VolumeAdaptiveGroups => t("debug_view.short.vol_groups") /* Vol Groups */,
        DebugView::VolumeDensity => t("debug_view.short.vol_density") /* Vol Density */,
        DebugView::VolSplatTransmittance => t("debug_view.short.vol_trans") /* Vol Trans */,
        DebugView::VolSplatOverdraw => t("debug_view.short.vol_overdraw") /* Vol Overdraw */,
        DebugView::WaterDepth => t("debug_view.short.water_depth") /* Water Depth */,
        DebugView::WaterNormals => t("debug_view.short.water_norm") /* Water Norm */,
        DebugView::WaterRefraction => t("debug_view.short.water_refr") /* Water Refr */,
        DebugView::WaterReflection => t("debug_view.short.water_refl") /* Water Refl */,
        DebugView::ChemistryField => t("debug_view.short.chemistry_field") /* Chemistry */,
        DebugView::LodLevel => "LOD Level",
        DebugView::HlodClusters => "HLOD Cells",
    }
}

pub fn debug_quad_preset_label(preset: DebugQuadPreset) -> &'static str {
    match preset {
        DebugQuadPreset::Lighting => {
            t("debug_view.quad.lighting_final_direct_indirect_hybrid") /* Lighting (Final | Direct | Indirect | Hybrid AO) */
        }
        DebugQuadPreset::Material => {
            t("debug_view.quad.material_basecolor_normals_roughness_metalli") /* Material (BaseColor | Normals | Roughness | Metallic) */
        }
        DebugQuadPreset::GiBreakdown => {
            t("debug_view.quad.gi_breakdown_final_shadows_indirect") /* GI Breakdown (Final | Shadows | Indirect GI | Reflections) */
        }
    }
}

pub fn debug_quad_quadrant_labels(preset: DebugQuadPreset) -> [&'static str; 4] {
    match preset {
        DebugQuadPreset::Lighting => [
            t("debug_view.quad.final") /* Final */,
            t("debug_view.quad.direct_lighting") /* Direct Lighting */,
            t("debug_view.quad.indirect_lighting") /* Indirect Lighting */,
            t("debug_view.quad.hybrid_ao") /* Hybrid AO */,
        ],
        DebugQuadPreset::Material => [
            t("debug_view.quad.base_color") /* Base Color */,
            t("debug_view.quad.surface_normals") /* Surface Normals */,
            t("debug_view.quad.roughness") /* Roughness */,
            t("debug_view.quad.metallic") /* Metallic */,
        ],
        DebugQuadPreset::GiBreakdown => [
            t("debug_view.quad.final") /* Final */,
            t("debug_view.quad.shadow_visibility") /* Shadow Visibility */,
            t("debug_view.quad.indirect_gi") /* Indirect GI */,
            t("debug_view.quad.reflections") /* Reflections */,
        ],
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Localized Display Titles for All 64 Registered ECS Components + Transform
// (with explicit display-only aliases for Inspector widget IDs; serialization IDs untouched)
// ═══════════════════════════════════════════════════════════════════════════

pub fn component_display_title(type_id: &str, fallback_en: &'static str) -> &'static str {
    match type_id {
        "transform" => t("component.transform") /* Transform */,
        // Core L1 (19)
        "splat_asset" | "splat_asset_ref" => t("component.splat_asset") /* Splat Asset Ref */,
        "lod_group" => t("component.lod_group") /* LOD Group */,
        "hlod_member" => t("component.hlod_member") /* HLOD Member */,
        "csg_group" => t("component.csg_group") /* CSG Sculpt Group */,
        "particle_volume" => t("component.particle_volume") /* Particle Volume */,
        "cloth" | "cloth_sheet" => t("component.cloth") /* Cloth Sheet */,
        "anim" | "procedural_anim" => t("component.anim") /* Procedural Anim */,
        "mpm_body" => t("component.mpm_body") /* MPM Physics Body */,
        "force_field" => t("component.force_field") /* Force Field */,
        "directional_light" => t("component.directional_light") /* Directional Light */,
        "point_light" => t("component.point_light") /* Point Light */,
        "spot_light" => t("component.spot_light") /* Spot Light */,
        "rect_light" => t("component.rect_light") /* Area Light (LTC) */,
        "sky_light" => t("component.sky_light") /* Sky Light (L2 SH + IBL) */,
        "camera" => t("component.camera") /* Camera */,
        "script" => t("component.script") /* Luau Script */,
        "custom_data" => t("component.custom_data") /* Custom Data */,
        "prefab_ref" => t("component.prefab_ref") /* Prefab Ref */,
        "collider_layer" => t("component.collider_layer") /* Collider Layer */,
        // SplatPlugin (14)
        "sdf" | "procedural_sdf" => t("component.sdf") /* Procedural SDF */,
        "material" | "pixel_material" => t("component.material") /* PBR / Pixel Material */,
        "material_palette" => {
            t("component.material_palette") /* Material Palette (Per-Splat Slots) */
        }
        "custom_normal_map" => t("component.custom_normal_map") /* Custom Normal Map */,
        "semantic_motion" => t("component.semantic_motion") /* Semantic Motion (GPU) */,
        "splat_paint_layer" => t("component.splat_paint_layer") /* Splat Paint Layer */,
        "sprite_extrude" => t("component.sprite_extrude") /* 2D Sprite Extrude */,
        "vegetation" => t("component.vegetation") /* Procedural Vegetation */,
        "geo_form" => t("component.geo_form") /* Geological Form */,
        "arch_build" => t("component.arch_build") /* Modular Architecture */,
        "cable_cloth" => t("component.cable_cloth") /* Cable & Cloth (XPBD) */,
        "video_source" => t("component.video_source") /* Video Source */,
        "custom_render_pass" => t("component.custom_render_pass") /* Custom Render Pass */,
        "dynamic_splat" => t("component.dynamic_splat") /* Dynamic Splat Pool */,
        // CurvePlugin (3)
        "spline" => t("component.spline") /* Spline (Parametric 3D) */,
        "spline_follower" => t("component.spline_follower") /* Spline Follower (Rail) */,
        "spline_sweep" => t("component.spline_sweep") /* Spline Sweep (Direct Surfel) */,
        // VfxPlugin (3)
        "vfx_emitter" => t("component.vfx_emitter") /* VFX Emitter (Recipe) */,
        "ribbon_trail" => t("component.ribbon_trail") /* Ribbon Trail (Slash/Glow) */,
        "surface_material" => t("component.surface_material") /* Surface Material (Contact) */,
        // CinematicsPlugin (3)
        "virtual_camera" => t("component.virtual_camera") /* Virtual Camera (Cinemachine) */,
        "camera_brain" => t("component.camera_brain") /* Camera Brain */,
        "sequencer" => t("component.sequencer") /* Level Sequencer */,
        // GasPlugin (1)
        "ability_system" => t("component.ability_system") /* Ability System (GAS) */,
        // AnimPlugin (3)
        "skeleton" => t("component.skeleton") /* Skeleton */,
        "anim_player" => t("component.anim_player") /* Anim Player */,
        "bone_socket" => t("component.bone_socket") /* Bone Socket */,
        // TerrainPlugin & WaterPlugin (3)
        "terrain" => t("component.terrain") /* Terrain */,
        "water_body" => t("component.water_body") /* Water Body (Splat / FFT / MPM Waterfall) */,
        "buoyancy" => t("component.buoyancy") /* Archimedes Buoyancy */,
        // Pcg / Chemistry / Wind / Destruct (6)
        "pcg_world" => t("component.pcg_world") /* PCG World */,
        "environment_field" => t("component.environment_field") /* Environment Field */,
        "wind_field" => t("component.wind_field") /* Unified 3D Wind Field */,
        "wind_motor" => t("component.wind_motor") /* Wind Motor */,
        "wind_responder" => t("component.wind_responder") /* Wind Responder (Foliage) */,
        "destructible_voxel" => t("component.destructible_voxel") /* Destructible Voxel */,
        // GameplayPlugin (4)
        "character_controller" => {
            t("component.character_controller") /* Character Controller (KCC) */
        }
        "trigger_volume" => t("component.trigger_volume") /* Trigger Volume (Luau Sensor) */,
        "nav_grid" => t("component.nav_grid") /* NavGrid (2.5D Layered) */,
        "nav_agent" => t("component.nav_agent") /* NavAgent (AI Pathing + RVO) */,
        // AudioPlugin (4)
        "audio_listener" => t("component.audio_listener") /* Audio Listener (3D) */,
        "audio_source" => t("component.audio_source") /* Audio Source (Godot / Wwise) */,
        "audio_room" => t("component.audio_room") /* Audio Room & Portal */,
        "audio_bank" => t("component.audio_bank") /* Audio Bank & Mixer Layout */,
        // Volume / UI / Input (3)
        "volume" => t("component.volume") /* Smolder Volume */,
        "ui_canvas" => t("component.ui_canvas") /* UI Canvas */,
        "player_input" => t("component.player_input") /* Player Input (Enhanced) */,
        _ => fallback_en,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proc_macro2::{Delimiter, LineColumn, TokenStream, TokenTree};
    use serde::de::{self, Deserializer, MapAccess, Visitor};
    use std::collections::{BTreeMap, BTreeSet};
    use syn::spanned::Spanned as _;
    use syn::visit::{self, Visit};

    /// Reject duplicate keys within a single JSON object (standard `BTreeMap`/`HashMap` serde
    /// silently overwrites duplicates).
    fn parse_json_object_no_duplicates(raw: &str) -> Result<BTreeMap<String, String>, String> {
        struct UniqueMapVisitor;

        impl<'de> Visitor<'de> for UniqueMapVisitor {
            type Value = BTreeMap<String, String>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a flat JSON object mapping string keys to string values with unique keys")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut map = BTreeMap::new();
                while let Some((k, v)) = access.next_entry::<String, String>()? {
                    if map.insert(k.clone(), v).is_some() {
                        return Err(de::Error::custom(format!("duplicate JSON key '{k}'")));
                    }
                }
                Ok(map)
            }
        }

        let mut de = serde_json::Deserializer::from_str(raw);
        let map = de
            .deserialize_map(UniqueMapVisitor)
            .map_err(|e| e.to_string())?;
        de.end().map_err(|e| e.to_string())?;
        Ok(map)
    }

    fn is_valid_semantic_key(key: &str) -> bool {
        let mut segments = key.split('.');
        let mut count = 0usize;
        for seg in segments.by_ref() {
            if seg.is_empty()
                || !seg
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            {
                return false;
            }
            count += 1;
        }
        count >= 2
    }

    fn contains_whole_token(haystack: &str, needle: &str) -> bool {
        let bytes = haystack.as_bytes();
        let nlen = needle.len();
        if nlen == 0 || nlen > bytes.len() {
            return false;
        }
        let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
        let mut pos = 0usize;
        while let Some(rel) = haystack[pos..].find(needle) {
            let start = pos + rel;
            let end = start + nlen;
            let left_ok = start == 0 || !is_word(bytes[start - 1]);
            let right_ok = end == bytes.len() || !is_word(bytes[end]);
            if left_ok && right_ok {
                return true;
            }
            pos = start + 1;
        }
        false
    }

    fn check_blacklist(key: &str, value: &str) -> Option<&'static str> {
        const FORBIDDEN_SEGMENTS: &[&str] = &["element_debug", "physics_panel"];
        const FORBIDDEN_TOKENS: &[&str] = &[
            "engine-element",
            "engine-physics",
            "element_debug",
            "physics_panel",
        ];
        for seg in key.split('.') {
            if let Some(&bad) = FORBIDDEN_SEGMENTS.iter().find(|&&s| s == seg) {
                return Some(bad);
            }
        }
        for &tok in FORBIDDEN_TOKENS {
            if contains_whole_token(key, tok) || contains_whole_token(value, tok) {
                return Some(tok);
            }
        }
        None
    }

    fn workspace_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    fn collect_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.path());
        for entry in entries {
            let p = entry.path();
            if p.is_dir() {
                collect_rs_files(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(p);
            }
        }
    }

    struct SourceLineIndex {
        line_starts: Vec<usize>,
    }

    impl SourceLineIndex {
        fn new(src: &str) -> Self {
            let mut line_starts = vec![0usize];
            for (idx, b) in src.bytes().enumerate() {
                if b == b'\n' {
                    line_starts.push(idx + 1);
                }
            }
            Self { line_starts }
        }

        /// Convert a 1-based line, 0-based Unicode char column (`proc_macro2::LineColumn`) into a
        /// safe UTF-8 byte offset within `src`.
        fn byte_offset(&self, src: &str, lc: LineColumn) -> Option<usize> {
            let line_idx = lc.line.checked_sub(1)?;
            let line_start = *self.line_starts.get(line_idx)?;
            let line_end = self
                .line_starts
                .get(line_idx + 1)
                .copied()
                .unwrap_or(src.len());
            let slice = &src[line_start..line_end];
            if lc.column == 0 {
                return Some(line_start);
            }
            let mut count = 0usize;
            for (rel_byte, _) in slice.char_indices() {
                if count == lc.column {
                    return Some(line_start + rel_byte);
                }
                count += 1;
            }
            if count == lc.column {
                Some(line_end)
            } else {
                None
            }
        }
    }

    /// Check that a non-empty `/* English wording */` block comment immediately follows horizontal
    /// whitespace after `end_offset` in `src`.
    fn has_non_empty_block_comment_after(src: &str, end_offset: usize) -> bool {
        let Some(tail) = src.get(end_offset..) else {
            return false;
        };
        let bytes = tail.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i + 1 >= bytes.len() || bytes[i] != b'/' || bytes[i + 1] != b'*' {
            return false;
        }
        let body_start = i + 2;
        i = body_start;
        let mut depth = 1usize;
        while i + 1 < bytes.len() && depth > 0 {
            if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                depth += 1;
                i += 2;
            } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                depth -= 1;
                if depth == 0 {
                    let body = &tail[body_start..i];
                    return !body.trim().is_empty();
                }
                i += 2;
            } else {
                i += 1;
            }
        }
        false
    }

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum TriBool {
        True,
        False,
        Unknown,
    }

    /// Evaluate a `#[cfg(...)]` predicate under `test = false` (production builds) using 3-valued
    /// Kleene logic so `#[cfg(test)]` and `#[cfg(all(test, ...))]` return `False` (test-only, skip),
    /// while `#[cfg(not(test))]` and `#[cfg(any(test, target_os = "windows"))]` return `True`/`Unknown`
    /// (reachable in production, MUST be scanned!).
    fn eval_cfg_without_test(meta: &syn::Meta) -> TriBool {
        match meta {
            syn::Meta::Path(p) => {
                if p.is_ident("test") {
                    TriBool::False
                } else {
                    TriBool::Unknown
                }
            }
            syn::Meta::NameValue(_) => TriBool::Unknown,
            syn::Meta::List(list) => {
                let parser = syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated;
                let Ok(nested) = list.parse_args_with(parser) else {
                    return TriBool::Unknown;
                };
                if list.path.is_ident("not") {
                    match nested.first().map(eval_cfg_without_test).unwrap_or(TriBool::Unknown) {
                        TriBool::True => TriBool::False,
                        TriBool::False => TriBool::True,
                        TriBool::Unknown => TriBool::Unknown,
                    }
                } else if list.path.is_ident("all") {
                    let mut all_true = true;
                    for item in &nested {
                        match eval_cfg_without_test(item) {
                            TriBool::False => return TriBool::False,
                            TriBool::Unknown => all_true = false,
                            TriBool::True => {}
                        }
                    }
                    if all_true { TriBool::True } else { TriBool::Unknown }
                } else if list.path.is_ident("any") {
                    let mut any_unknown = false;
                    for item in &nested {
                        match eval_cfg_without_test(item) {
                            TriBool::True => return TriBool::True,
                            TriBool::Unknown => any_unknown = true,
                            TriBool::False => {}
                        }
                    }
                    if any_unknown { TriBool::Unknown } else { TriBool::False }
                } else {
                    TriBool::Unknown
                }
            }
        }
    }

    fn has_cfg_test_attr(attrs: &[syn::Attribute]) -> bool {
        attrs.iter().any(|attr| {
            if !attr.path().is_ident("cfg") {
                return false;
            }
            match &attr.meta {
                syn::Meta::List(list) => list
                    .parse_args::<syn::Meta>()
                    .map(|inner| eval_cfg_without_test(&inner) == TriBool::False)
                    .unwrap_or(false),
                _ => false,
            }
        })
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum I18nCallKind {
        T,
        Tf,
        TLang,
        TfLang,
        Legacy(&'static str),
    }

    fn classify_i18n_path(path: &syn::Path) -> Option<I18nCallKind> {
        let segs: Vec<String> = path
            .segments
            .iter()
            .map(|s| s.ident.to_string())
            .collect();
        let last = segs.last()?.as_str();
        let allowed_prefix = segs.len() == 1
            || (segs.len() >= 2 && segs[segs.len() - 2] == "i18n");
        if !allowed_prefix {
            return None;
        }
        match last {
            "t" => Some(I18nCallKind::T),
            "tf" => Some(I18nCallKind::Tf),
            "t_lang" => Some(I18nCallKind::TLang),
            "tf_lang" => Some(I18nCallKind::TfLang),
            "tr" => Some(I18nCallKind::Legacy("tr")),
            "tr_owned" => Some(I18nCallKind::Legacy("tr_owned")),
            "tr_lang" => Some(I18nCallKind::Legacy("tr_lang")),
            _ => None,
        }
    }

    fn extract_str_lit(expr: &syn::Expr) -> Option<String> {
        match expr {
            syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            }) => Some(s.value()),
            syn::Expr::Group(g) => extract_str_lit(&g.expr),
            syn::Expr::Paren(p) => extract_str_lit(&p.expr),
            _ => None,
        }
    }

    /// Extract argument names from `&[("arg", &val), ...]` (or `[("arg", &val), ...]`), returning
    /// `Err` on malformed slice expressions or duplicate argument names.
    fn extract_tf_arg_names(expr: &syn::Expr) -> Result<BTreeSet<String>, String> {
        let inner = match expr {
            syn::Expr::Reference(r) => &*r.expr,
            syn::Expr::Group(g) => &*g.expr,
            syn::Expr::Paren(p) => &*p.expr,
            other => other,
        };
        let syn::Expr::Array(arr) = inner else {
            return Err("tf() args must be an inline array/slice literal &[(\"name\", &val), ...]".to_string());
        };
        let mut names = BTreeSet::new();
        for elem in &arr.elems {
            let syn::Expr::Tuple(tup) = elem else {
                return Err("tf() arg entry must be a 2-tuple (\"name\", &val)".to_string());
            };
            if tup.elems.len() != 2 {
                return Err("tf() arg tuple must have exactly 2 elements".to_string());
            }
            let Some(name) = extract_str_lit(&tup.elems[0]) else {
                return Err("tf() arg name must be a string literal".to_string());
            };
            if !names.insert(name.clone()) {
                return Err(format!("duplicate tf() argument name '{name}'"));
            }
        }
        Ok(names)
    }

    struct ScanTables {
        zh_all: BTreeMap<String, String>,
        en_all: BTreeMap<String, String>,
        key_module: BTreeMap<String, String>,
    }

    #[derive(Default)]
    struct ScanReport {
        used_keys: BTreeSet<String>,
        legacy_calls: Vec<String>,
        missing_keys: Vec<String>,
        bad_calls: Vec<String>,
        bad_tf_args: Vec<String>,
        missing_comments: Vec<String>,
        harness_scope_violations: Vec<String>,
    }

    struct AstI18nScanner<'a> {
        rel_path: &'a str,
        is_harness_file: bool,
        is_i18n_def_file: bool,
        src: &'a str,
        lines: SourceLineIndex,
        tables: &'a ScanTables,
        report: &'a mut ScanReport,
    }

    impl<'a> AstI18nScanner<'a> {
        fn check_use_tree(&mut self, tree: &syn::UseTree, in_i18n_path: bool) {
            match tree {
                syn::UseTree::Path(p) => {
                    let next = in_i18n_path || p.ident == "i18n";
                    self.check_use_tree(&p.tree, next);
                }
                syn::UseTree::Group(g) => {
                    for item in &g.items {
                        self.check_use_tree(item, in_i18n_path);
                    }
                }
                syn::UseTree::Rename(r) => {
                    let orig = r.ident.to_string();
                    if in_i18n_path
                        && matches!(
                            orig.as_str(),
                            "t" | "tf" | "t_lang" | "tf_lang" | "tr" | "tr_owned" | "tr_lang"
                        )
                    {
                        let line = r.span().start().line;
                        self.report.bad_calls.push(format!(
                            "{}:{line} forbidden alias import `{} as {}` breaks static i18n verification",
                            self.rel_path, orig, r.rename
                        ));
                    }
                }
                _ => {}
            }
        }

        fn validate_call(&mut self, call: &syn::ExprCall, kind: I18nCallKind) {
            let line = call.span().start().line;
            if let I18nCallKind::Legacy(name) = kind {
                self.report.legacy_calls.push(format!(
                    "{}:{line} legacy `{name}(...)` call is forbidden",
                    self.rel_path
                ));
                return;
            }

            let key_arg_idx = match kind {
                I18nCallKind::TLang | I18nCallKind::TfLang => 1,
                _ => 0,
            };
            let Some(key_expr) = call.args.iter().nth(key_arg_idx) else {
                self.report.bad_calls.push(format!(
                    "{}:{line} i18n call missing key argument",
                    self.rel_path
                ));
                return;
            };
            let Some(key) = extract_str_lit(key_expr) else {
                self.report.bad_calls.push(format!(
                    "{}:{line} static i18n call requires a string literal key (use `t_dyn` for dynamic keys)",
                    self.rel_path
                ));
                return;
            };

            self.report.used_keys.insert(key.clone());

            if !self.tables.zh_all.contains_key(&key) || !self.tables.en_all.contains_key(&key) {
                self.report
                    .missing_keys
                    .push(format!("{}:{line} missing key `{key}`", self.rel_path));
            } else {
                if self.is_harness_file {
                    if let Some(mod_name) = self.tables.key_module.get(&key) {
                        if mod_name != "common" && mod_name != "harness" {
                            self.report.harness_scope_violations.push(format!(
                                "{}:{line} harness file may only reference `common`/`harness` keys, got `{key}` (in `{mod_name}.json`)",
                                self.rel_path
                            ));
                        }
                    }
                }

                let expected_ph =
                    extract_placeholders(&self.tables.en_all[&key]).unwrap_or_default();
                match kind {
                    I18nCallKind::T | I18nCallKind::TLang => {
                        if !expected_ph.is_empty() {
                            self.report.bad_tf_args.push(format!(
                                "{}:{line} `t(\"{key}\")` called on template requiring placeholders {expected_ph:?} (use `tf`)",
                                self.rel_path
                            ));
                        }
                    }
                    I18nCallKind::Tf | I18nCallKind::TfLang => {
                        let args_idx = key_arg_idx + 1;
                        match call.args.iter().nth(args_idx) {
                            Some(slice_expr) => match extract_tf_arg_names(slice_expr) {
                                Ok(passed_ph) => {
                                    if passed_ph != expected_ph {
                                        self.report.bad_tf_args.push(format!(
                                            "{}:{line} tf(`{key}`) args {passed_ph:?} != template {expected_ph:?}",
                                            self.rel_path
                                        ));
                                    }
                                }
                                Err(err) => {
                                    self.report.bad_tf_args.push(format!(
                                        "{}:{line} tf(`{key}`): {err}",
                                        self.rel_path
                                    ));
                                }
                            },
                            None => {
                                self.report.bad_tf_args.push(format!(
                                    "{}:{line} tf(`{key}`) missing args slice",
                                    self.rel_path
                                ));
                            }
                        }
                    }
                    I18nCallKind::Legacy(_) => unreachable!(),
                }
            }

            let end_lc = call.span().end();
            let comment_ok = self
                .lines
                .byte_offset(self.src, end_lc)
                .is_some_and(|off| has_non_empty_block_comment_after(self.src, off));
            if !comment_ok {
                self.report.missing_comments.push(format!(
                    "{}:{line} i18n call for `{key}` missing non-empty `/* English wording */` comment",
                    self.rel_path
                ));
            }
        }

        fn scan_macro_tokens(&mut self, ts: TokenStream) {
            let tokens: Vec<TokenTree> = ts.into_iter().collect();
            let mut i = 0usize;
            while i < tokens.len() {
                if let TokenTree::Ident(ref id) = tokens[i] {
                    let name = id.to_string();
                    let preceded_by_dot = i > 0
                        && matches!(&tokens[i - 1], TokenTree::Punct(p) if p.as_char() == '.');
                    if !preceded_by_dot && i + 1 < tokens.len() {
                        if let TokenTree::Group(ref g) = tokens[i + 1] {
                            if g.delimiter() == Delimiter::Parenthesis {
                                if matches!(name.as_str(), "tr" | "tr_owned" | "tr_lang") {
                                    let line = id.span().start().line;
                                    self.report.legacy_calls.push(format!(
                                        "{}:{line} legacy `{name}(...)` inside macro invocation",
                                        self.rel_path
                                    ));
                                } else if matches!(name.as_str(), "t" | "tf" | "t_lang" | "tf_lang")
                                {
                                    let call_tokens: TokenStream =
                                        [tokens[i].clone(), tokens[i + 1].clone()]
                                            .into_iter()
                                            .collect();
                                    if let Ok(call_expr) = syn::parse2::<syn::ExprCall>(call_tokens)
                                    {
                                        if let syn::Expr::Path(ep) = &*call_expr.func {
                                            if let Some(kind) = classify_i18n_path(&ep.path) {
                                                self.validate_call(&call_expr, kind);
                                                self.visit_expr_call(&call_expr);
                                                i += 2;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let TokenTree::Group(ref g) = tokens[i] {
                    self.scan_macro_tokens(g.stream());
                }
                i += 1;
            }
        }
    }

    impl<'ast> Visit<'ast> for AstI18nScanner<'_> {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            let attrs = match item {
                syn::Item::Const(x) => &x.attrs,
                syn::Item::Enum(x) => &x.attrs,
                syn::Item::ExternCrate(x) => &x.attrs,
                syn::Item::Fn(x) => &x.attrs,
                syn::Item::ForeignMod(x) => &x.attrs,
                syn::Item::Impl(x) => &x.attrs,
                syn::Item::Macro(x) => &x.attrs,
                syn::Item::Mod(x) => &x.attrs,
                syn::Item::Static(x) => &x.attrs,
                syn::Item::Struct(x) => &x.attrs,
                syn::Item::Trait(x) => &x.attrs,
                syn::Item::TraitAlias(x) => &x.attrs,
                syn::Item::Type(x) => &x.attrs,
                syn::Item::Union(x) => &x.attrs,
                syn::Item::Use(x) => &x.attrs,
                _ => &[][..],
            };
            if has_cfg_test_attr(attrs) {
                return;
            }
            if let syn::Item::Fn(ref f) = *item {
                if self.is_i18n_def_file
                    && matches!(
                        f.sig.ident.to_string().as_str(),
                        "t" | "t_lang" | "tf" | "tf_lang"
                    )
                {
                    return;
                }
            }
            if let syn::Item::Use(u) = item {
                self.check_use_tree(&u.tree, false);
            }
            if let syn::Item::Macro(m) = item {
                self.scan_macro_tokens(m.mac.tokens.clone());
            }
            visit::visit_item(self, item);
        }

        fn visit_impl_item(&mut self, item: &'ast syn::ImplItem) {
            let attrs = match item {
                syn::ImplItem::Const(x) => &x.attrs,
                syn::ImplItem::Fn(x) => &x.attrs,
                syn::ImplItem::Type(x) => &x.attrs,
                syn::ImplItem::Macro(x) => &x.attrs,
                _ => &[][..],
            };
            if has_cfg_test_attr(attrs) {
                return;
            }
            if let syn::ImplItem::Macro(m) = item {
                self.scan_macro_tokens(m.mac.tokens.clone());
            }
            visit::visit_impl_item(self, item);
        }

        fn visit_stmt(&mut self, stmt: &'ast syn::Stmt) {
            match stmt {
                syn::Stmt::Local(l) if has_cfg_test_attr(&l.attrs) => return,
                syn::Stmt::Expr(e, _) => {
                    let skip = match e {
                        syn::Expr::Block(b) => has_cfg_test_attr(&b.attrs),
                        syn::Expr::Call(c) => has_cfg_test_attr(&c.attrs),
                        syn::Expr::Macro(m) => has_cfg_test_attr(&m.attrs),
                        _ => false,
                    };
                    if skip {
                        return;
                    }
                }
                syn::Stmt::Macro(m) => {
                    if has_cfg_test_attr(&m.attrs) {
                        return;
                    }
                    self.scan_macro_tokens(m.mac.tokens.clone());
                }
                _ => {}
            }
            visit::visit_stmt(self, stmt);
        }

        fn visit_expr_macro(&mut self, mac: &'ast syn::ExprMacro) {
            if has_cfg_test_attr(&mac.attrs) {
                return;
            }
            self.scan_macro_tokens(mac.mac.tokens.clone());
            visit::visit_expr_macro(self, mac);
        }

        fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
            if has_cfg_test_attr(&call.attrs) {
                return;
            }
            if let syn::Expr::Path(ep) = &*call.func {
                if let Some(kind) = classify_i18n_path(&ep.path) {
                    self.validate_call(call, kind);
                }
            }
            // Always recurse into arguments so nested calls like `tf("a", &[("x", &t("b"))])` are checked
            visit::visit_expr_call(self, call);
        }
    }

    fn scan_rust_source(
        rel_path: &str,
        is_harness_file: bool,
        src: &str,
        tables: &ScanTables,
        report: &mut ScanReport,
    ) {
        let parsed = syn::parse_file(src)
            .unwrap_or_else(|e| panic!("syn::parse_file failed for {rel_path}: {e}"));
        let normalized_rel = rel_path.replace('\\', "/");
        let mut visitor = AstI18nScanner {
            rel_path,
            is_harness_file,
            is_i18n_def_file: normalized_rel == "crates/engine-editor/src/i18n.rs"
                || normalized_rel == "apps/harness/src/i18n.rs",
            src,
            lines: SourceLineIndex::new(src),
            tables,
            report,
        };
        visitor.visit_file(&parsed);
    }

    fn load_embedded_scan_tables() -> ScanTables {
        let mut zh_all = BTreeMap::new();
        let mut en_all = BTreeMap::new();
        let mut key_module = BTreeMap::new();
        for &(module, raw) in raw_locale_module_sources(UiLanguage::ZhCn) {
            let map = parse_json_object_no_duplicates(raw)
                .unwrap_or_else(|e| panic!("zh_cn/{module}.json: {e}"));
            for (k, v) in map {
                key_module.insert(k.clone(), module.to_string());
                zh_all.insert(k, v);
            }
        }
        for &(module, raw) in raw_locale_module_sources(UiLanguage::EnUs) {
            let map = parse_json_object_no_duplicates(raw)
                .unwrap_or_else(|e| panic!("en_us/{module}.json: {e}"));
            for (k, v) in map {
                en_all.insert(k, v);
            }
        }
        ScanTables {
            zh_all,
            en_all,
            key_module,
        }
    }

    #[test]
    fn editor_i18n_defaults_to_zh_and_switches_live_across_core_tables() {
        let prev = current_language();

        // Verify all 56 DebugViews (iterated via DebugView::ALL — discriminant 26 is reserved)
        set_language(UiLanguage::ZhCn);
        assert!(is_zh());
        assert_eq!(DebugView::ALL.len(), 56);
        for dv in DebugView::ALL {
            assert!(
                !debug_view_label(dv).is_empty() && !debug_view_short_label(dv).is_empty(),
                "Empty zh_cn debug view label for {dv:?}"
            );
        }
        assert_eq!(
            debug_view_label(DebugView::ChemistryField),
            "化学场诊断（元素反应场）"
        );
        assert_eq!(debug_view_short_label(DebugView::ChemistryField), "化学场");
        assert_eq!(
            pipeline_mode_label(StylizationPipelineMode::PainterlyImpasto),
            "绘画笔触（3DGS 原生）"
        );
        assert_eq!(
            render_quality_tier_label(RenderQualityTier::High),
            "桌面端 (高画质)"
        );

        // Verify EVERY real registered ECS component (64) + transform + 5 Inspector display aliases
        // using an unmistakable missing sentinel so silent fallback to raw English ID is impossible.
        const SENTINEL: &str = "__MISSING_COMPONENT_TRANSLATION__";
        let registry = engine_scene::plugins::standard_component_registry();
        assert_eq!(
            registry.len(),
            66,
            "Expected 66 registered ECS components (19 core + 47 plugin)"
        );
        let extra_ids = [
            "transform",
            "splat_asset_ref",
            "procedural_sdf",
            "pixel_material",
            "cloth_sheet",
            "procedural_anim",
        ];

        for lang in UiLanguage::ALL {
            set_language(lang);
            for comp in registry.iter() {
                let id = comp.meta().type_id;
                let title = component_display_title(id, SENTINEL);
                assert_ne!(
                    title, SENTINEL,
                    "Registered ECS component '{id}' missing localized title in {lang:?}"
                );
                assert!(!title.trim().is_empty());
            }
            for alias in extra_ids {
                let title = component_display_title(alias, SENTINEL);
                assert_ne!(
                    title, SENTINEL,
                    "Inspector component/alias '{alias}' missing localized title in {lang:?}"
                );
                assert!(!title.trim().is_empty());
            }
        }

        // Verify live switching to EnUs
        set_language(UiLanguage::EnUs);
        assert!(!is_zh());
        assert_eq!(
            debug_view_label(DebugView::ChemistryField),
            "Chemistry Field (Elemental Reactions)"
        );
        assert_eq!(debug_view_short_label(DebugView::ChemistryField), "Chemistry");
        assert_eq!(
            component_display_title("directional_light", SENTINEL),
            "Directional Light"
        );
        assert_eq!(component_display_title("transform", SENTINEL), "Transform");
        assert_eq!(
            component_display_title("splat_asset_ref", SENTINEL),
            "Splat Asset Ref"
        );

        // Unknown keys fall back safely without panic
        assert_eq!(t("__nonexistent_key__"), "__nonexistent_key__");
        assert_eq!(t_dyn("__nonexistent_key__"), None);

        set_language(prev);
    }

    #[test]
    fn i18n_embedded_json_tables_are_valid_symmetric_and_collision_free() {
        let root = workspace_root();
        let zh_sources = raw_locale_module_sources(UiLanguage::ZhCn);
        let en_sources = raw_locale_module_sources(UiLanguage::EnUs);
        assert_eq!(zh_sources.len(), LOCALE_MODULES.len());
        assert_eq!(en_sources.len(), LOCALE_MODULES.len());

        let mut seen_global_keys = BTreeSet::new();

        for (&(zh_mod, zh_raw), &(en_mod, en_raw)) in zh_sources.iter().zip(en_sources.iter()) {
            assert_eq!(zh_mod, en_mod, "Module order mismatch");

            for (lang_code, embedded_raw) in [("zh_cn", zh_raw), ("en_us", en_raw)] {
                let disk_path = root
                    .join("assets")
                    .join("i18n")
                    .join(lang_code)
                    .join(format!("{zh_mod}.json"));
                let disk_bytes = std::fs::read(&disk_path)
                    .unwrap_or_else(|e| panic!("Missing {}: {e}", disk_path.display()));
                assert!(
                    !disk_bytes.starts_with(&[0xEF, 0xBB, 0xBF]),
                    "UTF-8 BOM forbidden in {}",
                    disk_path.display()
                );
                assert!(
                    !disk_bytes.contains(&b'\r'),
                    "CRLF line endings forbidden in {} (configure LF)",
                    disk_path.display()
                );
                assert_eq!(
                    disk_bytes.as_slice(),
                    embedded_raw.as_bytes(),
                    "Disk {lang_code}/{zh_mod}.json bytes out of sync with include_str!"
                );

                let parsed = parse_json_object_no_duplicates(embedded_raw)
                    .unwrap_or_else(|e| panic!("Invalid {lang_code}/{zh_mod}.json: {e}"));
                let canonical = format!(
                    "{}\n",
                    serde_json::to_string_pretty(&parsed).expect("serialize canonical json")
                );
                assert_eq!(
                    embedded_raw, canonical,
                    "{lang_code}/{zh_mod}.json is not canonically formatted (sorted keys, 2-space indent, clean UTF-8 without \\u0026 escapes, single trailing LF)"
                );
            }

            let zh_map = parse_json_object_no_duplicates(zh_raw).unwrap();
            let en_map = parse_json_object_no_duplicates(en_raw).unwrap();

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
                    is_valid_semantic_key(k),
                    "Key '{k}' in '{zh_mod}.json' violates snake_case dot-separated naming convention"
                );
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

                if let Some(bad) = check_blacklist(k, zh_val).or_else(|| check_blacklist(k, en_val))
                {
                    panic!(
                        "Forbidden decoupled legacy token '{bad}' detected in '{zh_mod}.json' key '{k}'"
                    );
                }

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

        // Verify blacklist matcher does NOT falsely reject valid engine crates like `engine-physics-mpm`
        assert!(check_blacklist("common.mpm", "Powered by engine-physics-mpm").is_none());
        assert!(check_blacklist("element_debug.title", "Title").is_some());
        assert!(check_blacklist("panels.physics_panel.title", "Title").is_some());
        assert!(check_blacklist("panels.note", "Requires engine-physics crate").is_some());

        assert!(
            !seen_global_keys.is_empty(),
            "Embedded locale store must not be empty"
        );
    }

    #[test]
    fn i18n_locale_table_integrity_gate() {
        let root = workspace_root();
        let tables = load_embedded_scan_tables();

        let scan_roots = [
            (root.join("crates").join("engine-editor").join("src"), false),
            (root.join("apps").join("studio").join("src"), false),
            (root.join("apps").join("harness").join("src"), true),
        ];
        let mut rs_files = Vec::new();
        for (dir, is_harness) in &scan_roots {
            let mut found = Vec::new();
            collect_rs_files(dir, &mut found);
            for f in found {
                rs_files.push((f, *is_harness));
            }
        }
        assert!(
            rs_files.len() >= 40,
            "Expected >= 40 UI .rs files, found {}",
            rs_files.len()
        );

        let mut report = ScanReport::default();
        for (file_path, is_harness) in &rs_files {
            let src = std::fs::read_to_string(file_path)
                .unwrap_or_else(|e| panic!("Failed reading {}: {e}", file_path.display()));
            let rel = file_path
                .strip_prefix(&root)
                .unwrap_or(file_path)
                .display()
                .to_string();
            scan_rust_source(&rel, *is_harness, &src, &tables, &mut report);
        }

        let orphan_keys: Vec<_> = tables
            .zh_all
            .keys()
            .filter(|k| !report.used_keys.contains(k.as_str()))
            .cloned()
            .collect();

        assert!(
            report.legacy_calls.is_empty(),
            "Found forbidden legacy inline i18n calls ({}):\n{}",
            report.legacy_calls.len(),
            report.legacy_calls.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            report.missing_keys.is_empty(),
            "Found unresolved i18n keys ({}):\n{}",
            report.missing_keys.len(),
            report.missing_keys.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            report.bad_calls.is_empty(),
            "Found invalid i18n call forms ({}):\n{}",
            report.bad_calls.len(),
            report.bad_calls.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            report.bad_tf_args.is_empty(),
            "Found tf()/t() placeholder mismatches ({}):\n{}",
            report.bad_tf_args.len(),
            report.bad_tf_args.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            report.missing_comments.is_empty(),
            "Found i18n calls without mandatory non-empty `/* English wording */` comment ({}):\n{}",
            report.missing_comments.len(),
            report.missing_comments.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            report.harness_scope_violations.is_empty(),
            "Found harness cross-module i18n violations ({}):\n{}",
            report.harness_scope_violations.len(),
            report
                .harness_scope_violations
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert!(
            orphan_keys.is_empty(),
            "Found orphan keys in assets/i18n/ not referenced in non-test UI source ({}):\n{}",
            orphan_keys.len(),
            orphan_keys.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );

        // Enforce L0/L4 i18n embedding isolation across EVERY workspace member discovered from
        // `cargo metadata` (including `crates/`, `apps/`, `tools/xtask`, and any future member dirs):
        // ONLY `crates/engine-editor/src/i18n.rs` and `apps/harness/src/i18n.rs` may embed
        // `assets/i18n/` tables via include_str!/include_bytes!.
        let meta_out = std::process::Command::new("cargo")
            .args([
                "metadata",
                "--locked",
                "--no-deps",
                "--format-version",
                "1",
                "--offline",
            ])
            .current_dir(&root)
            .output()
            .expect("cargo metadata must succeed for i18n isolation check");
        assert!(
            meta_out.status.success(),
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&meta_out.stderr)
        );
        let meta: serde_json::Value =
            serde_json::from_slice(&meta_out.stdout).expect("parse cargo metadata JSON");
        let packages = meta["packages"].as_array().expect("packages array");
        assert!(
            packages.len() >= 41,
            "expected >= 41 workspace members in cargo metadata, got {}",
            packages.len()
        );
        let mut all_workspace_rs = Vec::new();
        for pkg in packages {
            if let Some(manifest) = pkg["manifest_path"].as_str() {
                if let Some(pkg_dir) = std::path::Path::new(manifest).parent() {
                    collect_rs_files(pkg_dir, &mut all_workspace_rs);
                }
            }
        }
        all_workspace_rs.sort();
        all_workspace_rs.dedup();
        assert!(
            all_workspace_rs
                .iter()
                .any(|p| p.to_string_lossy().replace('\\', "/").contains("tools/xtask/")),
            "i18n isolation scan must cover tools/xtask and all workspace member directories"
        );
        for rs_path in all_workspace_rs {
            let rel = rs_path
                .strip_prefix(&root)
                .unwrap_or(&rs_path)
                .to_string_lossy()
                .replace('\\', "/");
            if rel == "crates/engine-editor/src/i18n.rs" || rel == "apps/harness/src/i18n.rs" {
                continue;
            }
            let src = std::fs::read_to_string(&rs_path).unwrap_or_default();
            assert!(
                !(src.contains("assets/i18n/")
                    && (src.contains("include_str!") || src.contains("include_bytes!"))),
                "Non-L4 or unauthorized file '{rel}' must NOT embed assets/i18n/ JSON tables"
            );
        }
    }

    #[test]
    fn i18n_integrity_scanner_catches_ast_and_edge_cases() {
        let mut zh_all = BTreeMap::new();
        let mut en_all = BTreeMap::new();
        let mut key_module = BTreeMap::new();

        for (k, m, zh, en) in [
            ("common.ok", "common", "确定", "OK"),
            ("common.fmt", "common", "项目: {name}", "Item: {name}"),
            ("studio.title", "studio", "工作室", "Studio"),
        ] {
            zh_all.insert(k.to_string(), zh.to_string());
            en_all.insert(k.to_string(), en.to_string());
            key_module.insert(k.to_string(), m.to_string());
        }
        let tables = ScanTables {
            zh_all,
            en_all,
            key_module,
        };

        // 1. Mid-file #[cfg(test)] followed by production code + UTF-8 Chinese + raw string + nested tf(t)
        let valid_tricky = r###"
            #[cfg(test)]
            mod mid_tests {
                fn ignored() {
                    let _ = tr("中文", "English");
                    let _ = t("missing.in.test");
                }
            }

            #[cfg(all(test, target_os = "windows"))]
            fn ignored_all_test() {
                let _ = t("missing.in.all.test");
            }

            fn prod_after_mid_test() {
                let _raw = r#"t("fake.key") tr("x", "y") #[cfg(test)]"#;
                let _zh_prefix = "中文前缀测试"; let _a = t("common.ok") /* OK */;
                let _b = tf("common.fmt", &[/* ("fake", &1) */ ("name", &t("common.ok") /* OK */)]) /* Item: {name} */;
            }
        "###;
        let mut rep_ok = ScanReport::default();
        scan_rust_source("crates/engine-editor/src/sample.rs", false, valid_tricky, &tables, &mut rep_ok);
        assert!(rep_ok.legacy_calls.is_empty(), "{:?}", rep_ok.legacy_calls);
        assert!(rep_ok.missing_keys.is_empty(), "{:?}", rep_ok.missing_keys);
        assert!(rep_ok.bad_calls.is_empty(), "{:?}", rep_ok.bad_calls);
        assert!(rep_ok.bad_tf_args.is_empty(), "{:?}", rep_ok.bad_tf_args);
        assert!(rep_ok.missing_comments.is_empty(), "{:?}", rep_ok.missing_comments);
        assert!(rep_ok.used_keys.contains("common.ok"));
        assert!(rep_ok.used_keys.contains("common.fmt"));

        // M13: #[cfg(not(test))] and #[cfg(any(test, target_os = "windows"))] ARE reachable in production and MUST be scanned!
        let cfg_prod_reachable = r#"
            #[cfg(not(test))]
            fn prod_only_not_test() {
                let _ = t("missing.in.not_test") /* Missing */;
            }
            #[cfg(any(test, target_os = "windows"))]
            fn prod_any_windows_or_test() {
                let _ = t("missing.in.any_test_win") /* Missing */;
            }
        "#;
        let mut rep_cfg = ScanReport::default();
        scan_rust_source("crates/engine-editor/src/cfg_sample.rs", false, cfg_prod_reachable, &tables, &mut rep_cfg);
        assert!(
            rep_cfg.missing_keys.iter().any(|s| s.contains("missing.in.not_test")),
            "M13: #[cfg(not(test))] must NOT be skipped as test code: {:?}",
            rep_cfg.missing_keys
        );
        assert!(
            rep_cfg.missing_keys.iter().any(|s| s.contains("missing.in.any_test_win")),
            "M13: #[cfg(any(test, target_os = \"windows\"))] must NOT be skipped as test code: {:?}",
            rep_cfg.missing_keys
        );

        // 2. Catch violations: macro legacy call, empty comment, duplicate tf args, t() on template,
        //    alias import, dynamic key passed to t(), and harness referencing studio.json
        let bad_cases = r###"
            use crate::i18n::{t as sneaky_t};

            fn bad_fn(dyn_key: &str) {
                let _m = format!("{}", tr("旧", "Legacy"));
                let _empty_cmt = t("common.ok") /**/;
                let _ws_cmt = t("common.ok") /*   */;
                let _dup_args = tf("common.fmt", &[("name", &"a"), ("name", &"b")]) /* Item: {name} */;
                let _t_on_tpl = t("common.fmt") /* Item: {name} */;
                let _dyn_bad = t(dyn_key) /* Dynamic */;
                let _cross_mod = t("studio.title") /* Studio */;
            }
        "###;
        let mut rep_bad = ScanReport::default();
        scan_rust_source("apps/harness/src/bad.rs", true, bad_cases, &tables, &mut rep_bad);
        assert_eq!(rep_bad.legacy_calls.len(), 1, "legacy macro call: {:?}", rep_bad.legacy_calls);
        assert_eq!(rep_bad.missing_comments.len(), 2, "empty/ws comments: {:?}", rep_bad.missing_comments);
        assert_eq!(rep_bad.bad_tf_args.len(), 2, "dup args + t on template: {:?}", rep_bad.bad_tf_args);
        assert_eq!(rep_bad.bad_calls.len(), 2, "alias import + non-literal key: {:?}", rep_bad.bad_calls);
        assert_eq!(
            rep_bad.harness_scope_violations.len(),
            1,
            "harness studio.json violation: {:?}",
            rep_bad.harness_scope_violations
        );
    }
}
