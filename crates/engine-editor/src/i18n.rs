//! SplaX Studio UI Internationalization (`i18n`) helpers, shared domain label translators,
//! and reusable Settings language picker widgets.
//!
//! Powered by `engine_core::i18n` (default: Simplified Chinese `UiLanguage::ZhCn`,
//! live-switchable at runtime to `UiLanguage::EnUs` and persisted across Studio & Harness).

pub use engine_core::i18n::{
    LOCALE_MODULES, UI_PREFERENCES_REL_PATH, UiLanguage, current_language, init_language_from_disk,
    is_zh, raw_locale_module_sources, reload_language_from_disk, set_and_save_language,
    set_language, t, t_dyn, t_dyn_lang, t_lang, tf, tf_lang, user_preferences_path,
};

use engine_command::command::CameraPreset;
use engine_core::camera::ProjectionMode;
use engine_core::platform::RenderQualityTier;
use engine_render_config::render_settings::{
    BloomFftSize, BloomSpace, ChromaticAberrationMode, CustomLutDomain, DebugQuadPreset, DebugView,
    DebugViewCategory, DitherMode, DofMode, DofStage, EdgeSupersampleMode, ExposureMode,
    FootprintShape, GiTier, GlyphCharsetMode, GlyphColorMode, LitEdgeMode, MaterialDitherRule,
    NormalMapSpace, PainterlyMedium, PainterlyReliefLightMode, SemanticMotionKind,
    ShadowFilterMode, SortMode, StylizationPipelineMode, TonemapperKind, UpscalerMode,
    VolSplatBlendMode, VolumeStylizeMode, WorkingColorSpace,
};
use std::path::Path;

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
            egui::RichText::new(t("i18n.interface_language") /* Interface Language: */)
                .strong(),
        );
        for lang in UiLanguage::ALL {
            let label = match lang {
                UiLanguage::ZhCn => "简体中文 (默认)",
                UiLanguage::EnUs => "English",
            };
            if ui.selectable_label(cur == lang, label).clicked() && cur != lang {
                let _ = set_and_save_language(lang, project_root);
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
                let _ = set_and_save_language(lang, project_root);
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
        let _ = set_and_save_language(next, project_root);
        return Some(next);
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// Localized Display Labels for `engine-core` Rendering & Platform Enums
// ═══════════════════════════════════════════════════════════════════════════

pub fn render_quality_tier_label(tier: RenderQualityTier) -> &'static str {
    match tier {
        RenderQualityTier::High => t("enum.render_quality_tier.desktop_high") /* Desktop (High) */,
        RenderQualityTier::Medium => t("enum.render_quality_tier.webgpu_medium") /* WebGPU (Medium) */,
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
        StylizationPipelineMode::None => t("enum.pipeline_mode.none_raw_hdr_pbr") /* None (Raw HDR PBR) */,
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
        PainterlyMedium::Oil => t("enum.painterly_medium.oil_painting_sculpted") /* Oil Painting (Sculpted) */,
        PainterlyMedium::Impasto => t("enum.painterly_medium.thick_impasto_heavy_body") /* Thick Impasto (Heavy-Body) */,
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
        PainterlyReliefLightMode::SceneSun => t("enum.painterly_relief_light.scene_sun_direction") /* Scene Sun Direction */,
        PainterlyReliefLightMode::Point2D => t("enum.painterly_relief_light.movable_2d_point_light") /* Movable 2D Point Light */,
    }
}

pub fn glyph_charset_label(m: GlyphCharsetMode) -> &'static str {
    match m {
        GlyphCharsetMode::AsciiDensity => t("enum.glyph_charset.ascii_density") /* ASCII Density (. : - = + * # % @) */,
        GlyphCharsetMode::BlockShade => t("enum.glyph_charset.block_stipple_shade") /* Block / Stipple Shade */,
        GlyphCharsetMode::BotanicalGlyph => t("enum.glyph_charset.botanical_organic_glyphs") /* Botanical / Organic Glyphs */,
        GlyphCharsetMode::CustomAtlas => t("enum.glyph_charset.custom_dynamictexture_atlas") /* Custom DynamicTexture Atlas */,
    }
}

pub fn glyph_color_label(m: GlyphColorMode) -> &'static str {
    match m {
        GlyphColorMode::QuantizedSplatColor => t("enum.glyph_color.quantized_3dgs_scene_color") /* Quantized 3DGS Scene Color */,
        GlyphColorMode::MonochromeTinted => t("enum.glyph_color.monochrome_tinted") /* Monochrome Tinted */,
        GlyphColorMode::TerminalDuotone => t("enum.glyph_color.terminal_duotone") /* Terminal Duotone */,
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
        MaterialDitherRule::SceneDefault => t("enum.material_dither_rule.scene_default") /* Scene Default */,
        MaterialDitherRule::None => t("enum.material_dither_rule.no_dither_hard_bands") /* No Dither (Hard Bands) */,
        MaterialDitherRule::Bayer2x2 => "Bayer 2×2",
        MaterialDitherRule::Bayer4x4 => "Bayer 4×4",
        MaterialDitherRule::BlueNoise => t("enum.material_dither_rule.blue_noise") /* Blue Noise */,
    }
}

pub fn lit_edge_mode_label(m: LitEdgeMode) -> &'static str {
    match m {
        LitEdgeMode::Off => t("enum.lit_edge_mode.standard_ink_outline") /* Standard Ink Outline */,
        LitEdgeMode::LitSideWarm => t("enum.lit_edge_mode.lit_side_warm_edge") /* Lit-Side Warm Edge */,
        LitEdgeMode::AllWarm => t("enum.lit_edge_mode.all_edges_warm") /* All Edges Warm */,
    }
}

pub fn edge_supersample_label(m: EdgeSupersampleMode) -> &'static str {
    match m {
        EdgeSupersampleMode::Off => t("enum.edge_supersample.off") /* Off */,
        EdgeSupersampleMode::Auto => t("enum.edge_supersample.auto_pixel_vote_1x_coverage") /* Auto (Pixel=Vote, 1x=Coverage) */,
        EdgeSupersampleMode::EdgeVote2x2 => t("enum.edge_supersample.n_2x2_majority_vote") /* 2x2 Majority Vote */,
        EdgeSupersampleMode::EdgeCoverage2x2 => t("enum.edge_supersample.n_2x2_smooth_coverage") /* 2x2 Smooth Coverage */,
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
        GiTier::SurfelVct => t("enum.gi_tier.tier_2_anisotropic_surfel_clipmap") /* Tier 2: Anisotropic Surfel Clipmap VCT */,
        GiTier::WorldRcVctSsr => t("enum.gi_tier.tier_3_world_3d_rc") /* Tier 3: World 3D RC + VCT + SSR */,
    }
}

pub fn shadow_filter_label(m: ShadowFilterMode) -> &'static str {
    match m {
        ShadowFilterMode::CrispPixelSnapped => t("enum.shadow_filter.crisp_pixel_snapped") /* Crisp Pixel-Snapped */,
        ShadowFilterMode::BayerDithered => t("enum.shadow_filter.bayer_4x4_dithered") /* Bayer 4x4 Dithered */,
        ShadowFilterMode::SmoothPcf => t("enum.shadow_filter.soft_rt_smooth") /* Soft RT (Smooth) */,
        ShadowFilterMode::Pcss => t("enum.shadow_filter.soft_rt_pcss") /* Soft RT (PCSS) */,
    }
}

pub fn working_space_label(s: WorkingColorSpace) -> &'static str {
    match s {
        WorkingColorSpace::LinearSrgb => t("enum.working_space.linear_srgb_rec_709") /* Linear sRGB (Rec.709) */,
        WorkingColorSpace::AcesCg => "ACEScg (AP1)",
    }
}

pub fn tonemapper_label(tm: TonemapperKind) -> &'static str {
    match tm {
        TonemapperKind::AcesFilmic => t("enum.tonemapper.aces_filmic_ue_5_9") /* ACES Filmic (UE 5.9) */,
        TonemapperKind::AgX => "AgX",
        TonemapperKind::PbrNeutral => t("enum.tonemapper.pbr_neutral") /* PBR Neutral */,
        TonemapperKind::None => t("enum.tonemapper.none_linear_clamp") /* None (Linear Clamp) */,
    }
}

pub fn custom_lut_domain_label(d: CustomLutDomain) -> &'static str {
    match d {
        CustomLutDomain::SrgbDisplay => t("enum.custom_lut_domain.display_srgb_post_tonemap") /* Display sRGB (Post-Tonemap) */,
        CustomLutDomain::LinearWorking => t("enum.custom_lut_domain.linear_working_pre_tonemap") /* Linear Working (Pre-Tonemap) */,
    }
}

pub fn exposure_mode_label(m: ExposureMode) -> &'static str {
    match m {
        ExposureMode::Manual => t("enum.exposure_mode.manual_ev100") /* Manual (EV100) */,
        ExposureMode::AutoHistogram => t("enum.exposure_mode.auto_histogram_64_bin") /* Auto Histogram (64-bin) */,
    }
}

pub fn bloom_fft_size_label(s: BloomFftSize) -> &'static str {
    match s {
        BloomFftSize::Low256 => t("enum.bloom_fft_size.n_256_256_fast") /* 256×256 (Fast) */,
        BloomFftSize::Medium512 => t("enum.bloom_fft_size.n_512_512_balanced") /* 512×512 (Balanced) */,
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
        ChromaticAberrationMode::Radial => t("enum.ca_mode.radial_lens_dispersion") /* Radial Lens Dispersion */,
        ChromaticAberrationMode::DirectionalScanline => t("enum.ca_mode.directional_scanline_streaks") /* Directional Scanline Streaks */,
    }
}

pub fn upscaler_mode_label(m: UpscalerMode) -> &'static str {
    match m {
        UpscalerMode::Off => t("enum.upscaler_mode.off_native") /* Off (Native) */,
        UpscalerMode::Taa => t("enum.upscaler_mode.taa_temporal_aa") /* TAA (Temporal AA) */,
        UpscalerMode::Fsr1Spatial => t("enum.upscaler_mode.fsr_1_0_spatial") /* FSR 1.0 (Spatial) */,
        UpscalerMode::Fsr2Temporal => t("enum.upscaler_mode.fsr_2_temporal_upscale") /* FSR 2 (Temporal Upscale) */,
    }
}

pub fn dof_mode_label(m: DofMode) -> &'static str {
    match m {
        DofMode::Off => t("enum.dof_mode.off") /* Off */,
        DofMode::PhysicalLens => t("enum.dof_mode.physical_lens_telephoto") /* Physical Lens (Telephoto) */,
        DofMode::TiltShift => t("enum.dof_mode.tilt_shift_miniature") /* Tilt-Shift (Miniature) */,
    }
}

pub fn dof_stage_label(s: DofStage) -> &'static str {
    match s {
        DofStage::PreStylizeHdr => t("enum.dof_stage.pre_stylize_hdr_optical") /* Pre-Stylize HDR (Optical) */,
        DofStage::PostStylizeVirtual => t("enum.dof_stage.post_stylize_virtual") /* Post-Stylize Virtual */,
    }
}

pub fn vol_splat_blend_label(m: VolSplatBlendMode) -> &'static str {
    match m {
        VolSplatBlendMode::Auto => t("enum.vol_splat_blend.auto_pixel_4spp_painterly_sorted") /* Auto (Pixel=4SPP, Painterly=Sorted) */,
        VolSplatBlendMode::SortedAlpha => t("enum.vol_splat_blend.sorted_alpha_vol3dgs") /* Sorted Alpha (Vol3DGS) */,
        VolSplatBlendMode::Stochastic1Spp => t("enum.vol_splat_blend.stochastic_1_spp_retro_blue") /* Stochastic 1-SPP (Retro Blue-Noise) */,
        VolSplatBlendMode::Stochastic4Spp => t("enum.vol_splat_blend.stochastic_4_spp_2x2_zero") /* Stochastic 4-SPP (2x2 Zero-Pop) */,
    }
}

pub fn vol_stylize_label(m: VolumeStylizeMode) -> &'static str {
    match m {
        VolumeStylizeMode::SceneDefault => t("enum.vol_stylize.scene_default") /* Scene Default */,
        VolumeStylizeMode::Pixelized => t("enum.vol_stylize.pixelized_palette_dither") /* Pixelized (Palette + Dither) */,
    }
}

pub fn normal_map_space_label(s: NormalMapSpace) -> &'static str {
    match s {
        NormalMapSpace::ObjectSpace => t("enum.normal_map_space.object_space") /* Object Space */,
        NormalMapSpace::TangentSpace => t("enum.normal_map_space.tangent_space") /* Tangent Space */,
    }
}

pub fn semantic_motion_kind_label(k: SemanticMotionKind) -> &'static str {
    match k {
        SemanticMotionKind::Static => t("enum.semantic_motion_kind.static") /* Static */,
        SemanticMotionKind::CurlCanopy => t("enum.semantic_motion_kind.curl_canopy") /* Curl Canopy */,
        SemanticMotionKind::GustWave => t("enum.semantic_motion_kind.gust_wave") /* Gust Wave */,
        SemanticMotionKind::Pendulum => t("enum.semantic_motion_kind.pendulum") /* Pendulum */,
        SemanticMotionKind::RadialBreath => t("enum.semantic_motion_kind.radial_breath") /* Radial Breath */,
        SemanticMotionKind::HoverBob => t("enum.semantic_motion_kind.hover_bob") /* Hover Bob */,
        SemanticMotionKind::AxisRotate => t("enum.semantic_motion_kind.axis_rotate") /* Axis Rotate */,
        SemanticMotionKind::ClothFlutter => t("enum.semantic_motion_kind.cloth_flutter") /* Cloth Flutter */,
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
// Localized Labels for All 46 Debug Views, 6 Categories & Quad Presets
// ═══════════════════════════════════════════════════════════════════════════

pub fn debug_view_category_label(cat: DebugViewCategory) -> &'static str {
    match cat {
        DebugViewCategory::Composite => t("debug_view.cat.composite_postfx") /* Composite & PostFX */,
        DebugViewCategory::DirectLighting => t("debug_view.cat.direct_lighting") /* Direct Lighting */,
        DebugViewCategory::IndirectGi => t("debug_view.cat.indirect_lighting_gi") /* Indirect Lighting & GI */,
        DebugViewCategory::Lookdev => t("debug_view.cat.lighting_lookdev") /* Lighting Lookdev */,
        DebugViewCategory::GBufferMaterial => t("debug_view.cat.g_buffer_material") /* G-Buffer & Material */,
        DebugViewCategory::DiagnosticsAndVolume => t("debug_view.cat.exposure_sim_volume") /* Exposure, Sim & Volume */,
    }
}

pub fn debug_view_label(dv: DebugView) -> &'static str {
    match dv {
        DebugView::Final => t("debug_view.full.final_pixel_art") /* Final Pixel Art */,
        DebugView::RawSplats => t("debug_view.full.raw_splats_no_post") /* Raw Splats (No Post) */,
        DebugView::PreTonemapHdr => t("debug_view.full.pre_tonemap_hdr") /* Pre-Tonemap HDR */,
        DebugView::Bloom => t("debug_view.full.bloom_contribution") /* Bloom Contribution */,
        DebugView::DirectLighting => t("debug_view.full.direct_lighting_total") /* Direct Lighting (Total) */,
        DebugView::DirectDiffuse => t("debug_view.full.direct_diffuse") /* Direct Diffuse */,
        DebugView::DirectSpecular => t("debug_view.full.direct_specular") /* Direct Specular */,
        DebugView::Shadows => t("debug_view.full.shadow_visibility") /* Shadow Visibility */,
        DebugView::ShadowCascades => t("debug_view.full.csm_shadow_cascades") /* CSM Shadow Cascades */,
        DebugView::LightComplexity => t("debug_view.full.light_complexity_froxel") /* Light Complexity (Froxel) */,
        DebugView::IndirectLighting => t("debug_view.full.indirect_lighting_total") /* Indirect Lighting (Total) */,
        DebugView::IndirectGi => t("debug_view.full.indirect_diffuse_gi") /* Indirect Diffuse (GI) */,
        DebugView::Reflections => t("debug_view.full.indirect_specular_reflections") /* Indirect Specular (Reflections) */,
        DebugView::SkyIbl => t("debug_view.full.sky_ibl_only") /* Sky IBL Only */,
        DebugView::SurfelVct => t("debug_view.full.surfel_vct_bounce") /* Surfel VCT Bounce */,
        DebugView::WorldRc => t("debug_view.full.world_3d_rc_radiance_cascades") /* World 3D RC (Radiance Cascades) */,
        DebugView::Ssr => t("debug_view.full.hi_z_ssr_only") /* Hi-Z SSR Only */,
        DebugView::Ao => t("debug_view.full.hybrid_ao_voxel_gtao") /* Hybrid AO (Voxel + GTAO) */,
        DebugView::BentNormals => t("debug_view.full.bent_normals") /* Bent Normals */,
        DebugView::Clay => t("debug_view.full.clay_lighting_no_albedo") /* Clay Lighting (No Albedo) */,
        DebugView::LightingOnly => t("debug_view.full.lighting_only_pure_irradiance") /* Lighting Only (Pure Irradiance) */,
        DebugView::DetailLighting => t("debug_view.full.detail_lighting_0_18_grey") /* Detail Lighting (0.18 Grey) */,
        DebugView::BaseColor => t("debug_view.full.base_color_albedo") /* Base Color (Albedo) */,
        DebugView::Normals => t("debug_view.full.surface_normals") /* Surface Normals */,
        DebugView::Roughness => t("debug_view.full.roughness") /* Roughness */,
        DebugView::Metallic => t("debug_view.full.metallic") /* Metallic */,
        DebugView::MaterialAo => t("debug_view.full.material_ao") /* Material AO */,
        DebugView::Emissive => t("debug_view.full.emissive") /* Emissive */,
        DebugView::ShadingModel => t("debug_view.full.shading_model_id") /* Shading Model ID */,
        DebugView::PbrValidator => t("debug_view.full.pbr_albedo_validator") /* PBR Albedo Validator */,
        DebugView::Depth => t("debug_view.full.linear_depth") /* Linear Depth */,
        DebugView::KindId => t("debug_view.full.entity_kind_id") /* Entity / Kind ID */,
        DebugView::FalseColorExposure => t("debug_view.full.false_color_exposure_ev") /* False Color Exposure (EV) */,
        DebugView::NanInfDetector => t("debug_view.full.nan_inf_detector") /* NaN / Inf Detector */,
        DebugView::MpmVelocity => t("debug_view.full.mpm_velocity_heatmap") /* MPM Velocity Heatmap */,
        DebugView::MpmStress => t("debug_view.full.mpm_stress_j_heatmap") /* MPM Stress / J Heatmap */,
        DebugView::VolumeSegments => t("debug_view.full.volume_segments_smolder") /* Volume Segments (Smolder) */,
        DebugView::VolumeShadows => t("debug_view.full.volumetric_shadows_4_moment") /* Volumetric Shadows (4-Moment) */,
        DebugView::VolumeAdaptiveGroups => t("debug_view.full.volume_adaptive_groups") /* Volume Adaptive Groups */,
        DebugView::VolumeDensity => t("debug_view.full.volume_integrated_density") /* Volume Integrated Density */,
        DebugView::VolSplatTransmittance => t("debug_view.full.volumetric_gaussian_transmittance") /* Volumetric Gaussian Transmittance */,
        DebugView::VolSplatOverdraw => t("debug_view.full.volumetric_gaussian_overdraw") /* Volumetric Gaussian Overdraw */,
        DebugView::WaterDepth => t("debug_view.full.water_optical_depth_shoreline") /* Water Optical Depth & Shoreline */,
        DebugView::WaterNormals => t("debug_view.full.water_wave_normals_fft_ripples") /* Water Wave Normals (FFT + Ripples) */,
        DebugView::WaterRefraction => t("debug_view.full.water_refraction_caustics") /* Water Refraction & Caustics */,
        DebugView::WaterReflection => t("debug_view.full.water_reflections_ssr_surfel_sky") /* Water Reflections (SSR + Surfel + Sky) */,
        DebugView::ChemistryField => t("debug_view.full.chemistry_field_heatmap") /* Chemistry Field Heatmap (8-Ch) */,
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
        DebugView::LightComplexity => t("debug_view.short.light_cplx") /* Light Cplx */,
        DebugView::IndirectLighting => t("debug_view.short.indirect") /* Indirect */,
        DebugView::IndirectGi => t("debug_view.short.indirect_gi") /* Indirect GI */,
        DebugView::Reflections => t("debug_view.short.reflections") /* Reflections */,
        DebugView::SkyIbl => t("debug_view.short.sky_ibl") /* Sky IBL */,
        DebugView::SurfelVct => "Surfel VCT",
        DebugView::WorldRc => t("debug_view.short.world_3d_rc") /* World 3D RC */,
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
        DebugView::ChemistryField => t("debug_view.short.chem_field") /* Chem Field */,
    }
}

pub fn debug_quad_preset_label(preset: DebugQuadPreset) -> &'static str {
    match preset {
        DebugQuadPreset::Lighting => t("debug_view.quad.lighting_final_direct_indirect_hybrid") /* Lighting (Final | Direct | Indirect | Hybrid AO) */,
        DebugQuadPreset::Material => t("debug_view.quad.material_basecolor_normals_roughness_metalli") /* Material (BaseColor | Normals | Roughness | Metallic) */,
        DebugQuadPreset::GiBreakdown => t("debug_view.quad.gi_breakdown_final_shadows_indirect") /* GI Breakdown (Final | Shadows | Indirect GI | Reflections) */,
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
// Localized Display Titles for All 64 Registered ECS Components
// ═══════════════════════════════════════════════════════════════════════════

pub fn component_display_title(type_id: &str, fallback_en: &'static str) -> &'static str {
    match type_id {
        "transform" => t("component.transform") /* Transform */,
        // Core L1 (17)
        "splat_asset" => t("component.splat_asset") /* Splat Asset Ref */,
        "csg_group" => t("component.csg_group") /* CSG Sculpt Group */,
        "particle_volume" => t("component.particle_volume") /* Particle Volume */,
        "cloth" => t("component.cloth") /* Cloth Sheet */,
        "anim" => t("component.anim") /* Procedural Anim */,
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
        "sdf" => t("component.sdf") /* Procedural SDF */,
        "material" => t("component.material") /* PBR / Pixel Material */,
        "material_palette" => t("component.material_palette") /* Material Palette (Per-Splat Slots) */,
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
        "character_controller" => t("component.character_controller") /* Character Controller (KCC) */,
        "trigger_volume" => t("component.trigger_volume") /* Trigger Volume (Luau Sensor) */,
        "nav_grid" => t("component.nav_grid") /* NavGrid (2.5D Layered) */,
        "nav_agent" => t("component.nav_agent") /* NavAgent (AI Pathing + RVO) */,
        // ElementPlugin (2)
        "elemental" => t("component.elemental") /* Elemental Properties */,
        "element_brush" => t("component.element_brush") /* Elemental Brush */,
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
    use crate::actor_catalog::actor_catalog;
    use crate::layout::{EditorTab, WorkspacePreset};

    #[test]
    fn editor_i18n_defaults_to_zh_and_switches_live_across_core_tables() {
        let prev = current_language();

        set_language(UiLanguage::ZhCn);
        assert!(is_zh());
        assert_eq!(EditorTab::Viewport.title(), "视口");
        assert_eq!(EditorTab::Hierarchy.title(), "对象列表");
        assert_eq!(EditorTab::Inspector.title(), "属性");
        assert_eq!(EditorTab::GraphicsSettings.title(), "图形设置");
        assert_eq!(WorkspacePreset::DefaultUe5.label(), "UE5 默认（关卡编辑）");
        assert_eq!(component_display_title("directional_light", "DirectionalLight"), "方向光（太阳光）");
        assert_eq!(component_display_title("water_body", "WaterBody"), "Splat 原生水体");
        assert_eq!(debug_view_label(DebugView::Final), "最终渲染画面");
        assert_eq!(
            pipeline_mode_label(StylizationPipelineMode::PainterlyImpasto),
            "绘画笔触（3DGS 原生）"
        );
        assert!(
            actor_catalog()
                .iter()
                .all(|t| !t.display_label().is_empty() && !t.display_description().is_empty())
        );

        set_language(UiLanguage::EnUs);
        assert!(!is_zh());
        assert_eq!(EditorTab::Viewport.title(), "Viewport");
        assert_eq!(EditorTab::Hierarchy.title(), "Outliner");
        assert_eq!(EditorTab::Inspector.title(), "Details");
        assert_eq!(EditorTab::GraphicsSettings.title(), "Graphics Settings");
        assert_eq!(WorkspacePreset::DefaultUe5.label(), "UE5 Default (Level Edit)");
        assert_eq!(
            component_display_title("directional_light", "DirectionalLight"),
            "Directional Light"
        );
        assert_eq!(debug_view_label(DebugView::Final), "Final Pixel Art");

        // Restore previous language
        set_language(prev);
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

    fn skip_rust_string(bytes: &[u8], mut i: usize) -> usize {
        // bytes[i] == b'"'
        i += 1;
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                i = (i + 2).min(bytes.len());
            } else if bytes[i] == b'"' {
                return i + 1;
            } else {
                i += 1;
            }
        }
        i
    }

    fn try_skip_raw_string(bytes: &[u8], i: usize) -> Option<usize> {
        // Starts at b'r' (not preceded by ident char, unless b'b' for br#"..."#)
        let mut j = i + 1;
        let mut hashes = 0usize;
        while j < bytes.len() && bytes[j] == b'#' {
            hashes += 1;
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b'"' {
            return None;
        }
        j += 1;
        while j < bytes.len() {
            if bytes[j] == b'"' {
                let mut k = j + 1;
                let mut matched = 0;
                while matched < hashes && k < bytes.len() && bytes[k] == b'#' {
                    matched += 1;
                    k += 1;
                }
                if matched == hashes {
                    return Some(k);
                }
            }
            j += 1;
        }
        Some(bytes.len())
    }

    fn skip_block_comment(bytes: &[u8], mut i: usize) -> usize {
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
        i
    }

    fn try_skip_char_literal(text: &str, i: usize) -> Option<usize> {
        let bytes = text.as_bytes();
        if bytes[i] != b'\'' || i + 1 >= bytes.len() {
            return None;
        }
        if bytes[i + 1] == b'\\' {
            // Escaped char like '\'', '\\', '\n', '\x7f', '\u{...}'
            let mut j = i + 2;
            while j < bytes.len() && j <= i + 12 {
                if bytes[j] == b'\'' {
                    return Some(j + 1);
                }
                j += 1;
            }
            return None;
        }
        // Single UTF-8 char followed by '\''
        let rest = &text[i + 1..];
        let mut chars = rest.chars();
        let ch = chars.next()?;
        if ch == '\'' || ch == '\n' || ch == '\r' {
            return None;
        }
        let next_idx = i + 1 + ch.len_utf8();
        if next_idx < bytes.len() && bytes[next_idx] == b'\'' {
            return Some(next_idx + 1);
        }
        None
    }

    fn extract_template_placeholders(tpl: &str) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        let bytes = tpl.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    i += 2;
                    continue;
                }
                if let Some(rel) = tpl[i + 1..].find('}') {
                    out.insert(tpl[i + 1..i + 1 + rel].to_string());
                    i = i + 1 + rel + 1;
                    continue;
                }
            } else if bytes[i] == b'}' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                i += 2;
                continue;
            }
            i += 1;
        }
        out
    }

    fn parse_call_args(text: &str, open_paren: usize) -> Option<(usize, Vec<String>)> {
        let bytes = text.as_bytes();
        let mut i = open_paren + 1;
        let mut depth = 1usize;
        let mut args = Vec::new();
        let mut arg_start = i;
        while i < bytes.len() && depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                i = skip_block_comment(bytes, i);
                continue;
            }
            if bytes[i] == b'"' {
                i = skip_rust_string(bytes, i);
                continue;
            }
            if bytes[i] == b'r' {
                let prev_ok = i == 0
                    || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
                    || (bytes[i - 1] == b'b'
                        && (i < 2 || !(bytes[i - 2].is_ascii_alphanumeric() || bytes[i - 2] == b'_')));
                if prev_ok {
                    if let Some(end) = try_skip_raw_string(bytes, i) {
                        i = end;
                        continue;
                    }
                }
            }
            if let Some(end) = try_skip_char_literal(text, i) {
                i = end;
                continue;
            }
            match bytes[i] {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        let piece = text[arg_start..i].trim();
                        if !piece.is_empty() {
                            args.push(piece.to_string());
                        }
                        return Some((i + 1, args));
                    }
                }
                b',' if depth == 1 => {
                    args.push(text[arg_start..i].trim().to_string());
                    arg_start = i + 1;
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    fn parse_tf_arg_names(slice_expr: &str) -> std::collections::BTreeSet<String> {
        let mut names = std::collections::BTreeSet::new();
        // Match tuple keys `("arg_name", ...)` at the top level of `&[ ... ]`
        let Some(open_br) = slice_expr.find('[') else {
            return names;
        };
        let Some(close_br) = slice_expr.rfind(']') else {
            return names;
        };
        let inner = &slice_expr[open_br + 1..close_br];
        let bytes = inner.as_bytes();
        let mut i = 0;
        let mut depth = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                i = skip_rust_string(bytes, i);
                continue;
            }
            if bytes[i] == b'(' {
                if depth == 0 {
                    // Look for leading string literal `"name"`
                    let mut j = i + 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'"' {
                        let end = skip_rust_string(bytes, j);
                        let key_name = &inner[j + 1..end - 1];
                        names.insert(key_name.to_string());
                    }
                }
                depth += 1;
            } else if bytes[i] == b')' {
                depth = depth.saturating_sub(1);
            }
            i += 1;
        }
        names
    }

    /// Automated i18n architectural gate enforcing SplaX table-driven localization rules:
    /// 1. All 5 modular JSON tables exist under `assets/i18n/{zh_cn,en_us}/` and match embedded data.
    /// 2. Zero legacy `tr(` / `tr_owned(` / `tr_lang(` calls remain in UI crates.
    /// 3. Every `t("key")` / `tf("key", ...)` / `t_lang(..., "key")` / `tf_lang(..., "key", ...)`
    ///    resolves in BOTH `zh_cn` and `en_us`, and carries an inline `/* English wording */` comment.
    /// 4. Every `tf(...)` passes the exact `{placeholder}` set required by its JSON template.
    /// 5. Zero orphan keys exist in the 5 JSON modules (every key is referenced in UI source).
    #[test]
    fn i18n_locale_table_integrity_gate() {
        use std::collections::{BTreeMap, BTreeSet};

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let workspace_root = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");

        // 1. Load & cross-check all 5 JSON modules from both disk and embedded sources
        let mut zh_all = BTreeMap::<String, String>::new();
        let mut en_all = BTreeMap::<String, String>::new();
        for &(module, embedded_zh) in raw_locale_module_sources(UiLanguage::ZhCn) {
            let disk_path = workspace_root
                .join("assets")
                .join("i18n")
                .join("zh_cn")
                .join(format!("{module}.json"));
            let disk_zh = std::fs::read_to_string(&disk_path)
                .unwrap_or_else(|e| panic!("Missing {}: {e}", disk_path.display()));
            assert_eq!(
                disk_zh.replace("\r\n", "\n"),
                embedded_zh.replace("\r\n", "\n"),
                "Disk zh_cn/{module}.json out of sync with embedded include_str!"
            );
            let parsed: BTreeMap<String, String> = serde_json::from_str(&disk_zh).unwrap();
            for (k, v) in parsed {
                assert!(
                    zh_all.insert(k.clone(), v).is_none(),
                    "Duplicate zh_cn key '{k}' across modules"
                );
            }
        }
        for &(module, embedded_en) in raw_locale_module_sources(UiLanguage::EnUs) {
            let disk_path = workspace_root
                .join("assets")
                .join("i18n")
                .join("en_us")
                .join(format!("{module}.json"));
            let disk_en = std::fs::read_to_string(&disk_path)
                .unwrap_or_else(|e| panic!("Missing {}: {e}", disk_path.display()));
            assert_eq!(
                disk_en.replace("\r\n", "\n"),
                embedded_en.replace("\r\n", "\n"),
                "Disk en_us/{module}.json out of sync with embedded include_str!"
            );
            let parsed: BTreeMap<String, String> = serde_json::from_str(&disk_en).unwrap();
            for (k, v) in parsed {
                assert!(
                    en_all.insert(k.clone(), v).is_none(),
                    "Duplicate en_us key '{k}' across modules"
                );
            }
        }
        assert_eq!(
            zh_all.keys().collect::<BTreeSet<_>>(),
            en_all.keys().collect::<BTreeSet<_>>(),
            "zh_cn and en_us key sets must be 1:1 identical"
        );

        // 2. Scan all UI crates (`engine-editor`, `splax-studio`, `splax-harness`)
        let scan_roots = [
            workspace_root.join("crates").join("engine-editor").join("src"),
            workspace_root.join("apps").join("studio").join("src"),
            workspace_root.join("apps").join("harness").join("src"),
        ];
        let mut rs_files = Vec::new();
        for r in &scan_roots {
            collect_rs_files(r, &mut rs_files);
        }
        assert!(
            rs_files.len() >= 40,
            "Expected >= 40 UI .rs files, found {}",
            rs_files.len()
        );

        let mut used_keys = BTreeSet::<String>::new();
        let mut missing_keys = Vec::<String>::new();
        let mut missing_comments = Vec::<String>::new();
        let mut bad_tf_args = Vec::<String>::new();
        let mut legacy_calls = Vec::<String>::new();

        for file_path in &rs_files {
            let full_text = std::fs::read_to_string(file_path)
                .unwrap_or_else(|e| panic!("Failed reading {}: {e}", file_path.display()));
            // Ignore unit test modules at bottom of files
            let text = match full_text.find("#[cfg(test)]") {
                Some(pos) => &full_text[..pos],
                None => full_text.as_str(),
            };
            let rel = file_path
                .strip_prefix(workspace_root)
                .unwrap_or(file_path)
                .display()
                .to_string();
            let bytes = text.as_bytes();
            let mut i = 0usize;

            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    i = skip_block_comment(bytes, i);
                    continue;
                }
                if bytes[i] == b'"' {
                    i = skip_rust_string(bytes, i);
                    continue;
                }
                if bytes[i] == b'r' {
                    let prev_ok = i == 0
                        || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
                        || (bytes[i - 1] == b'b'
                            && (i < 2
                                || !(bytes[i - 2].is_ascii_alphanumeric() || bytes[i - 2] == b'_')));
                    if prev_ok {
                        if let Some(end) = try_skip_raw_string(bytes, i) {
                            i = end;
                            continue;
                        }
                    }
                }
                if let Some(end) = try_skip_char_literal(text, i) {
                    i = end;
                    continue;
                }
                if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    let ident = &text[start..i];
                    if matches!(
                        ident,
                        "t" | "tf" | "t_lang" | "tf_lang" | "tr" | "tr_owned" | "tr_lang"
                    ) {
                        // Exclude method calls `.ident(` and function declarations `fn ident(`
                        let mut prev = start;
                        while prev > 0 && matches!(bytes[prev - 1], b' ' | b'\t') {
                            prev -= 1;
                        }
                        if prev > 0 && bytes[prev - 1] == b'.' {
                            continue;
                        }
                        if start >= 3 && &text[start - 3..start] == "fn " {
                            continue;
                        }
                        let mut k = i;
                        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < bytes.len() && bytes[k] == b'(' {
                            let line_no = text[..start].bytes().filter(|&b| b == b'\n').count() + 1;
                            if matches!(ident, "tr" | "tr_owned" | "tr_lang") {
                                legacy_calls.push(format!("{rel}:{line_no} legacy `{ident}(...)`"));
                                continue;
                            }
                            let Some((call_end, args)) = parse_call_args(text, k) else {
                                continue;
                            };
                            let key_arg_idx = if matches!(ident, "t_lang" | "tf_lang") { 1 } else { 0 };
                            if let Some(raw_key) = args.get(key_arg_idx) {
                                if raw_key.starts_with('"') && raw_key.ends_with('"') && raw_key.len() >= 2 {
                                    let key = &raw_key[1..raw_key.len() - 1];
                                    used_keys.insert(key.to_string());
                                    if !zh_all.contains_key(key) || !en_all.contains_key(key) {
                                        missing_keys.push(format!("{rel}:{line_no} missing key `{key}`"));
                                    } else if matches!(ident, "tf" | "tf_lang") {
                                        let expected_ph = extract_template_placeholders(&en_all[key]);
                                        let args_slice_idx = key_arg_idx + 1;
                                        if let Some(slice_expr) = args.get(args_slice_idx) {
                                            let passed_ph = parse_tf_arg_names(slice_expr);
                                            if passed_ph != expected_ph {
                                                bad_tf_args.push(format!(
                                                    "{rel}:{line_no} tf(`{key}`) args {passed_ph:?} != template {expected_ph:?}"
                                                ));
                                            }
                                        }
                                    }

                                    // Verify inline `/* English wording */` comment immediately follows `)`
                                    let mut after = call_end;
                                    while after < bytes.len() && matches!(bytes[after], b' ' | b'\t') {
                                        after += 1;
                                    }
                                    if !(after + 1 < bytes.len()
                                        && bytes[after] == b'/'
                                        && bytes[after + 1] == b'*')
                                    {
                                        missing_comments.push(format!(
                                            "{rel}:{line_no} `{ident}(\"{key}\")` missing `/* English wording */` comment"
                                        ));
                                    }
                                }
                            }
                            i = call_end;
                            continue;
                        }
                    }
                    continue;
                }
                i += 1;
            }
        }

        let orphan_keys: Vec<_> = zh_all
            .keys()
            .filter(|k| !used_keys.contains(k.as_str()))
            .cloned()
            .collect();

        assert!(
            legacy_calls.is_empty(),
            "Found forbidden legacy inline i18n calls ({}):\n{}",
            legacy_calls.len(),
            legacy_calls.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            missing_keys.is_empty(),
            "Found unresolved i18n keys ({}):\n{}",
            missing_keys.len(),
            missing_keys.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            bad_tf_args.is_empty(),
            "Found tf() placeholder mismatches ({}):\n{}",
            bad_tf_args.len(),
            bad_tf_args.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            missing_comments.is_empty(),
            "Found i18n calls without mandatory `/* English wording */` comment ({}):\n{}",
            missing_comments.len(),
            missing_comments.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        assert!(
            orphan_keys.is_empty(),
            "Found orphan keys in assets/i18n/ not referenced in UI source ({}):\n{}",
            orphan_keys.len(),
            orphan_keys.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
    }
}
