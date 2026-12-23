//! UE5-style Hierarchical `View Mode` Menu, Unity/UE5 `Render Debugger` Panel & Viewport Debug Overlays.

use crate::i18n::{debug_quad_preset_label, debug_quad_quadrant_labels, debug_view_category_label, debug_view_label, debug_view_short_label, t, tf};
use crate::theme;
use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_render_config::render_settings::{
    DebugCompareMode, DebugQuadPreset, DebugView, DebugViewCategory, RenderDebugConfig,
    RenderSettings, RenderShowFlags,
};
use engine_render::graph::{BindGroupCacheStats, GraphStats, TransientPoolStats};
use std::collections::HashSet;

type CommandVec = Vec<(EngineCommand, Option<String>)>;

fn push_debug_view_cmd(commands_out: &mut CommandVec, view: DebugView) {
    commands_out.push((
        EngineCommand::SetRenderSettings {
            patch: RenderSettingsPatch {
                debug_view: Some(view),
                ..Default::default()
            },
        },
        None,
    ));
}

fn push_debug_config_cmd(commands_out: &mut CommandVec, cfg: RenderDebugConfig) {
    commands_out.push((
        EngineCommand::SetRenderSettings {
            patch: RenderSettingsPatch {
                debug_config: Some(cfg),
                ..Default::default()
            },
        },
        None,
    ));
}

fn translate_legend_label(en: &'static str) -> &'static str {
    match en {
        "0 Lights" => t("render_debug.n_0_lights") /* 0 Lights */,
        "1-2 Lights" => t("render_debug.n_1_2_lights") /* 1-2 Lights */,
        "3-5 Lights" => t("render_debug.n_3_5_lights") /* 3-5 Lights */,
        "6-10 Lights" => t("render_debug.n_6_10_lights") /* 6-10 Lights */,
        "12+ Hotspot" => t("render_debug.n_12_hotspot") /* 12+ Hotspot */,
        "Cascade 0 (Near)" => t("render_debug.cascade_0_near") /* Cascade 0 (Near) */,
        "Cascade 1 (Far)" => t("render_debug.cascade_1_far") /* Cascade 1 (Far) */,
        "Outside CSM" => t("render_debug.outside_csm") /* Outside CSM */,
        "Too Dark (<0.02)" => t("render_debug.too_dark_0_02") /* Too Dark (<0.02) */,
        "Physically Valid" => t("render_debug.physically_valid") /* Physically Valid */,
        "Too Bright (>0.90)" => t("render_debug.too_bright_0_90") /* Too Bright (>0.90) */,
        "DefaultLit" => t("render_debug.defaultlit") /* DefaultLit */,
        "Subsurface" => t("render_debug.subsurface") /* Subsurface */,
        "Foliage" => t("render_debug.foliage") /* Foliage */,
        "ClearCoat" => t("render_debug.clearcoat") /* ClearCoat */,
        "Cloth" => t("render_debug.cloth") /* Cloth */,
        "Unlit" => t("common.unlit") /* Unlit */,
        "VolMedia" => t("render_debug.volmedia") /* VolMedia */,
        "-4 EV (Shadow)" => t("render_debug.n_4_ev_shadow") /* -4 EV (Shadow) */,
        "0 EV (18% Mid)" => t("render_debug.n_0_ev_18_mid") /* 0 EV (18% Mid) */,
        "+6 EV (Clip)" => t("render_debug.n_6_ev_clip") /* +6 EV (Clip) */,
        "NaN / Inf Detected!" => t("render_debug.nan_inf_detected") /* NaN / Inf Detected! */,
        "Finite (Clean)" => t("render_debug.finite_clean") /* Finite (Clean) */,
        "Fuel (Grass)" => t("render_debug.chem_fuel") /* Fuel (Grass) */,
        "Oil Slick" => t("render_debug.chem_oil") /* Oil Slick */,
        "Water (Wet)" => t("render_debug.chem_water") /* Water (Wet) */,
        "Frost / Ice" => t("render_debug.chem_frost") /* Frost / Ice */,
        "Fire / Heat" => t("render_debug.chem_fire") /* Fire / Heat */,
        "Char / Ash" => t("render_debug.chem_char") /* Char / Ash */,
        "Electric Arc" => t("render_debug.chem_electric") /* Electric Arc */,
        "Metal Cond." => t("render_debug.chem_metal") /* Metal Cond. */,
        "LOD 0 (Full)" => t("render_debug.lod_0_full") /* LOD 0 (Full) */,
        "LOD 1 (4x)" => t("render_debug.lod_1_4x") /* LOD 1 (4x) */,
        "LOD 2 (16x)" => t("render_debug.lod_2_16x") /* LOD 2 (16x) */,
        "LOD 3+ (64x)" => t("render_debug.lod_3_64x") /* LOD 3+ (64x) */,
        "Prefix Sparse" => t("render_debug.lod_prefix_sparse") /* Prefix Sparse */,
        "Source Entity" => t("render_debug.hlod_source_entity") /* Source Entity */,
        "HLOD 0 Proxy" => t("render_debug.hlod_0_proxy") /* HLOD 0 Proxy */,
        "HLOD 1 Proxy" => t("render_debug.hlod_1_proxy") /* HLOD 1 Proxy */,
        "HLOD 2+ Proxy" => t("render_debug.hlod_2_proxy") /* HLOD 2+ Proxy */,
        "0 spp (Back-face)" => t("render_debug.shadow_spp_0") /* 0 spp (Back-face) */,
        "1 spp (Converged)" => t("render_debug.shadow_spp_1") /* 1 spp (Converged) */,
        "2 spp (Penumbra)" => t("render_debug.shadow_spp_2") /* 2 spp (Penumbra) */,
        "4 spp (Boost / Disocc)" => t("render_debug.shadow_spp_4") /* 4 spp (Boost / Disocc) */,
        "8 spp (Burst / Offline)" => t("render_debug.shadow_spp_8") /* 8 spp (Burst / Offline) */,
        "0% Sky (Occluded)" => t("render_debug.gi_sky_0") /* 0% Sky (Occluded) */,
        "50% Sky" => t("render_debug.gi_sky_50") /* 50% Sky */,
        "100% Open Sky" => t("render_debug.gi_sky_100") /* 100% Open Sky */,
        "Sky Fallback (No Probe)" => t("render_debug.gi_conf_sky") /* Sky Fallback (No Probe) */,
        "Low Confidence / Atlas" => t("render_debug.gi_conf_atlas") /* Low Confidence / Atlas */,
        "Valid Sparse Probe" => t("render_debug.gi_conf_sparse") /* Valid Sparse Probe */,
        "Converged Static Probe" => t("render_debug.gi_conf_converged") /* Converged Static Probe */,
        "Low Variance (Converged)" => t("render_debug.gi_var_low") /* Low Variance (Converged) */,
        "Moderate Variance" => t("render_debug.gi_var_mod") /* Moderate Variance */,
        "High Variance" => t("render_debug.gi_var_high") /* High Variance */,
        "Aperture / Firefly Hotspot" => t("render_debug.gi_var_hotspot") /* Aperture / Firefly Hotspot */,
        "0% Truncated" => t("render_debug.gi_bvh_0") /* 0% Truncated */,
        "25% Truncated" => t("render_debug.gi_bvh_25") /* 25% Truncated */,
        "50%+ Budget Exhausted" => t("render_debug.gi_bvh_50") /* 50%+ Budget Exhausted */,
        "0% Miss (Cache Hit)" => t("render_debug.gi_miss_0") /* 0% Miss (Cache Hit) */,
        "50% Miss" => t("render_debug.gi_miss_50") /* 50% Miss */,
        "100% Off-Screen Miss" => t("render_debug.gi_miss_100") /* 100% Off-Screen Miss */,
        "SC0 / SC1 Patch ID (Hash)" => t("render_debug.gi_patch_sc") /* SC0 / SC1 Patch ID (Hash) */,
        "World RC Far-Field Fallback" => t("render_debug.gi_patch_wrc") /* World RC Far-Field Fallback */,
        other => other,
    }
}

/// Handle UE5-inspired View Mode hotkeys (`Alt+1..6`) when no text box owns keyboard focus.
pub fn handle_view_mode_shortcuts(
    ctx: &egui::Context,
    settings: &RenderSettings,
    commands_out: &mut CommandVec,
) {
    if ctx.wants_keyboard_input() {
        return;
    }
    let picked = ctx.input(|i| {
        if !i.modifiers.alt || i.modifiers.ctrl || i.modifiers.command {
            return None;
        }
        if i.key_pressed(egui::Key::Num1) {
            Some(DebugView::Final)
        } else if i.key_pressed(egui::Key::Num2) {
            Some(DebugView::BaseColor)
        } else if i.key_pressed(egui::Key::Num3) {
            Some(DebugView::DirectLighting)
        } else if i.key_pressed(egui::Key::Num4) {
            Some(DebugView::IndirectLighting)
        } else if i.key_pressed(egui::Key::Num5) {
            Some(DebugView::LightingOnly)
        } else if i.key_pressed(egui::Key::Num6) {
            Some(DebugView::Normals)
        } else {
            None
        }
    });
    if let Some(view) = picked {
        if settings.debug_view != view {
            push_debug_view_cmd(commands_out, view);
        }
    }
}

/// UE5-style categorized `View Mode ▾` dropdown button for the Viewport Header Bar.
/// Returns `true` if the user clicked "Open Render Debugger...".
pub fn draw_viewport_view_mode_menu(
    ui: &mut egui::Ui,
    settings: &RenderSettings,
    commands_out: &mut CommandVec,
) -> bool {
    let mut open_debugger = false;
    let dv = settings.debug_view;
    let cmp = settings.debug_config.compare_mode;
    let btn_label = match cmp {
        DebugCompareMode::Single => tf("render_debug.view_dv", &[("dv", &debug_view_short_label(dv))]) /* View: {dv} ▾ */,
        DebugCompareMode::SplitScreen => tf("render_debug.split_final_dv", &[("dv", &debug_view_short_label(dv))]) /* Split: Final | {dv} ▾ */,
        DebugCompareMode::QuadOverview => {
            format!(
                "2×2: {} ▾",
                debug_quad_preset_label(settings.debug_config.quad_preset)
            )
        }
    };

    let active_non_default =
        dv != DebugView::Final || cmp != DebugCompareMode::Single || !settings.debug_config.is_default_clean();
    let text_color = if active_non_default {
        theme::ACCENT_BLUE
    } else {
        theme::TEXT_PRIMARY
    };

    ui.menu_button(egui::RichText::new(btn_label).color(text_color).size(11.5), |ui| {
        ui.set_min_width(210.0);

        // Quick Compare Mode bar at top of View Mode menu
        ui.label(
            egui::RichText::new(t("render_debug.compare_mode") /* COMPARE MODE */)
                .size(9.5)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        ui.horizontal(|ui| {
            let mut cfg = settings.debug_config.clone();
            let mut cfg_changed = false;
            if ui
                .selectable_label(
                    cfg.compare_mode == DebugCompareMode::Single,
                    t("render_debug.single") /* Single */,
                )
                .clicked()
            {
                cfg.compare_mode = DebugCompareMode::Single;
                cfg_changed = true;
            }
            if ui
                .selectable_label(
                    cfg.compare_mode == DebugCompareMode::SplitScreen,
                    t("render_debug.split_a_b") /* Split A/B */,
                )
                .on_hover_text(t("render_debug.left_final_composite_right_selected") /* Left: Final Composite | Right: Selected Debug View */)
                .clicked()
            {
                cfg.compare_mode = DebugCompareMode::SplitScreen;
                if dv == DebugView::Final {
                    push_debug_view_cmd(commands_out, DebugView::DirectLighting);
                }
                cfg_changed = true;
            }
            if ui
                .selectable_label(
                    cfg.compare_mode == DebugCompareMode::QuadOverview,
                    t("render_debug.n_2_2_quad") /* 2×2 Quad */,
                )
                .on_hover_text(t("render_debug.single_frame_4_quadrant_diagnostic") /* Single-frame 4-quadrant diagnostic overview */)
                .clicked()
            {
                cfg.compare_mode = DebugCompareMode::QuadOverview;
                cfg_changed = true;
            }
            if cfg_changed {
                push_debug_config_cmd(commands_out, cfg);
            }
        });

        if cmp == DebugCompareMode::QuadOverview {
            ui.horizontal(|ui| {
                for &preset in DebugQuadPreset::ALL {
                    if ui
                        .selectable_label(
                            settings.debug_config.quad_preset == preset,
                            debug_quad_preset_label(preset),
                        )
                        .clicked()
                    {
                        let mut cfg = settings.debug_config.clone();
                        cfg.quad_preset = preset;
                        push_debug_config_cmd(commands_out, cfg);
                        ui.close_menu();
                    }
                }
            });
        }

        ui.separator();

        // 6 Categorized Submenus (UE5 View Mode hierarchy)
        for &cat in DebugViewCategory::ALL {
            let cat_active = dv.category() == cat;
            let cat_label = debug_view_category_label(cat);
            let cat_text = if cat_active {
                egui::RichText::new(format!("• {cat_label}")).color(theme::ACCENT_BLUE)
            } else {
                egui::RichText::new(cat_label)
            };
            ui.menu_button(cat_text, |ui| {
                ui.set_min_width(210.0);
                for mode in DebugView::ALL {
                    if mode.category() != cat {
                        continue;
                    }
                    let selected = mode == dv;
                    let shortcut = match mode {
                        DebugView::Final => "Alt+1",
                        DebugView::BaseColor => "Alt+2",
                        DebugView::DirectLighting => "Alt+3",
                        DebugView::IndirectLighting => "Alt+4",
                        DebugView::LightingOnly => "Alt+5",
                        DebugView::Normals => "Alt+6",
                        _ => "",
                    };
                    let row = ui.add(
                        egui::Button::new(debug_view_label(mode))
                            .selected(selected)
                            .shortcut_text(shortcut),
                    );
                    if row.clicked() {
                        push_debug_view_cmd(commands_out, mode);
                        ui.close_menu();
                    }
                }
            });
        }

        ui.separator();
        if ui
            .button(t("render_debug.open_render_debugger") /* Open Render Debugger... */)
            .on_hover_text(t("render_debug.lighting_show_flags_material_overrides") /* Lighting Show Flags, Material Overrides, Split/Quad & EV Controls */)
            .clicked()
        {
            open_debugger = true;
            ui.close_menu();
        }
        if active_non_default
            && ui
                .button(t("render_debug.reset_to_final_lit") /* Reset to Final Lit */)
                .clicked()
        {
            push_debug_view_cmd(commands_out, DebugView::Final);
            push_debug_config_cmd(commands_out, RenderDebugConfig::default());
            ui.close_menu();
        }
    });

    open_debugger
}

/// Dockable Unity/UE5-style `Render Debugger` panel (`EditorTab::RenderDebugger`).
pub fn draw_render_debugger_panel(
    ui: &mut egui::Ui,
    settings: &RenderSettings,
    graph_stats: &GraphStats,
    pool_stats: TransientPoolStats,
    bind_cache_stats: BindGroupCacheStats,
    commands_out: &mut CommandVec,
) {
    let mut cfg = settings.debug_config.clone();
    let mut cfg_changed = false;

    // Top Summary Header
    ui.horizontal_wrapped(|ui| {
        ui.strong(t("render_debug.render_debugger") /* Render Debugger */);
        ui.separator();
        ui.label(
            egui::RichText::new(tf("render_debug.view_debug_view", &[("debug_view", &debug_view_label(settings.debug_view))]) /* View: {debug_view} */)
            .color(theme::ACCENT_BLUE)
            .size(11.5),
        );
        ui.separator();
        ui.label(
            egui::RichText::new(tf("render_debug.rg_live_passes_live_culled", &[("live_passes", &graph_stats.live_passes), ("culled_passes", &graph_stats.culled_passes)]) /* RG: {live_passes} live / {culled_passes} culled */)
            .color(theme::TEXT_SECONDARY)
            .size(11.0),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button(t("common.reset_all") /* Reset All */)
                .on_hover_text(t("render_debug.restore_final_lit_view_all") /* Restore Final Lit view, all Show Flags ON, and clear Material Overrides */)
                .clicked()
            {
                push_debug_view_cmd(commands_out, DebugView::Final);
                push_debug_config_cmd(commands_out, RenderDebugConfig::default());
            }
        });
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // 1. Compare Mode (Single / Split-Screen / 2x2 Quad Overview)
            egui::CollapsingHeader::new(t("render_debug.compare_mode_split_screen_2") /* Compare Mode (Split-Screen & 2×2 Quad) */)
                .id_salt("Compare Mode (Split-Screen & 2×2 Quad)")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for (mode, label) in [
                            (DebugCompareMode::Single, t("render_debug.single") /* Single */),
                            (
                                DebugCompareMode::SplitScreen,
                                t("render_debug.split_screen_a_b") /* Split-Screen (A/B) */,
                            ),
                            (
                                DebugCompareMode::QuadOverview,
                                t("render_debug.n_2_2_quad_overview") /* 2×2 Quad Overview */,
                            ),
                        ] {
                            if ui.selectable_label(cfg.compare_mode == mode, label).clicked() {
                                cfg.compare_mode = mode;
                                if mode == DebugCompareMode::SplitScreen
                                    && settings.debug_view == DebugView::Final
                                {
                                    push_debug_view_cmd(commands_out, DebugView::DirectLighting);
                                }
                                cfg_changed = true;
                            }
                        }
                    });
                    if cfg.compare_mode == DebugCompareMode::SplitScreen {
                        ui.horizontal(|ui| {
                            ui.label(t("render_debug.split_x") /* Split X: */);
                            cfg_changed |= ui
                                .add(egui::Slider::new(&mut cfg.split_x, 0.05..=0.95).fixed_decimals(2))
                                .changed();
                            if ui.small_button("50%").clicked() {
                                cfg.split_x = 0.5;
                                cfg_changed = true;
                            }
                        });
                    } else if cfg.compare_mode == DebugCompareMode::QuadOverview {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(t("render_debug.preset") /* Preset: */);
                            for &preset in DebugQuadPreset::ALL {
                                if ui
                                    .selectable_label(
                                        cfg.quad_preset == preset,
                                        debug_quad_preset_label(preset),
                                    )
                                    .clicked()
                                {
                                    cfg.quad_preset = preset;
                                    cfg_changed = true;
                                }
                            }
                        });
                        let labels = debug_quad_quadrant_labels(cfg.quad_preset);
                        ui.label(
                            egui::RichText::new(tf("render_debug.tl_labels_0_tr_labels", &[("labels_0", &labels[0]), ("labels_1", &labels[1]), ("labels_2", &labels[2]), ("labels_3", &labels[3])]) /* TL: {labels_0}  |  TR: {labels_1}  |  BL: {labels_2}  |  BR: {labels_3} */)
                            .size(10.5)
                            .color(theme::TEXT_SECONDARY),
                        );
                    }
                });

            ui.add_space(4.0);

            // 2. Lighting Show Flags (10 real-time GPU toggles)
            egui::CollapsingHeader::new(t("render_debug.lighting_show_flags") /* Lighting Show Flags */)
                .id_salt("Lighting Show Flags")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button(t("render_debug.all_on") /* All On */).clicked() {
                            cfg.show_flags = RenderShowFlags::default();
                            cfg_changed = true;
                        }
                        if ui
                            .small_button(t("render_debug.direct_only") /* Direct Only */)
                            .on_hover_text(t("render_debug.keep_sun_local_lights_disable") /* Keep Sun + Local Lights; disable Sky IBL, VCT, World 3D RC, SSR */)
                            .clicked()
                        {
                            cfg.show_flags = RenderShowFlags {
                                direct_sun: true,
                                local_lights: true,
                                sky_ibl: false,
                                surfel_vct: false,
                                ssr: false,
                                world_rc: false,
                                hybrid_ao: true,
                                emissive: false,
                                bloom: cfg.show_flags.bloom,
                                volumetrics: cfg.show_flags.volumetrics,
                            };
                            cfg_changed = true;
                        }
                        if ui
                            .small_button(t("render_debug.indirect_only") /* Indirect Only */)
                            .on_hover_text(t("render_debug.disable_sun_local_lights_keep") /* Disable Sun + Local Lights; keep Sky IBL, VCT, World 3D RC, SSR */)
                            .clicked()
                        {
                            cfg.show_flags = RenderShowFlags {
                                direct_sun: false,
                                local_lights: false,
                                sky_ibl: true,
                                surfel_vct: true,
                                ssr: true,
                                world_rc: true,
                                hybrid_ao: true,
                                emissive: false,
                                bloom: cfg.show_flags.bloom,
                                volumetrics: cfg.show_flags.volumetrics,
                            };
                            cfg_changed = true;
                        }
                    });
                    ui.add_space(2.0);
                    egui::Grid::new("render_debugger_show_flags_grid")
                        .num_columns(2)
                        .spacing([14.0, 4.0])
                        .show(ui, |ui| {
                            cfg_changed |= ui
                                .checkbox(
                                    &mut cfg.show_flags.direct_sun,
                                    t("render_debug.direct_sun") /* Direct Sun */,
                                )
                                .changed();
                            cfg_changed |= ui
                                .checkbox(
                                    &mut cfg.show_flags.local_lights,
                                    t("render_debug.local_lights") /* Local Lights */,
                                )
                                .changed();
                            ui.end_row();
                            cfg_changed |= ui
                                .checkbox(
                                    &mut cfg.show_flags.sky_ibl,
                                    t("render_debug.sky_ibl_sh_spec") /* Sky IBL (SH+Spec) */,
                                )
                                .changed();
                            cfg_changed |= ui
                                .checkbox(
                                    &mut cfg.show_flags.surfel_vct,
                                    t("render_debug.near_gi_ssilvb") /* Near GI (SSILVB) */,
                                )
                                .changed();
                            ui.end_row();
                            cfg_changed |= ui
                                .checkbox(
                                    &mut cfg.show_flags.world_rc,
                                    t("render_debug.world_3d_rc") /* World 3D RC */,
                                )
                                .on_hover_text(t("render_debug.toggle_world_space_3d_radiance") /* Toggle World-Space 3D Radiance Cascades (Option 2B GI); when off, skips world_rc_pass while keeping near SSILVB and Hi-Z SSR active */)
                                .changed();
                            cfg_changed |= ui
                                .checkbox(&mut cfg.show_flags.ssr, t("render_debug.hi_z_ssr") /* Hi-Z SSR */)
                                .changed();
                            ui.end_row();
                            cfg_changed |= ui
                                .checkbox(
                                    &mut cfg.show_flags.hybrid_ao,
                                    t("render_debug.hybrid_ao") /* Hybrid AO */,
                                )
                                .changed();
                            cfg_changed |= ui
                                .checkbox(&mut cfg.show_flags.emissive, t("render_debug.emissive") /* Emissive */)
                                .changed();
                            ui.end_row();
                            cfg_changed |= ui
                                .checkbox(&mut cfg.show_flags.bloom, t("render_debug.bloom") /* Bloom */)
                                .changed();
                            cfg_changed |= ui
                                .checkbox(
                                    &mut cfg.show_flags.volumetrics,
                                    t("render_debug.volumetrics") /* Volumetrics */,
                                )
                                .changed();
                            ui.end_row();
                        });
                });

            ui.add_space(4.0);

            // 3. Material Overrides & Exposure Meter
            egui::CollapsingHeader::new(t("render_debug.material_overrides_exposure") /* Material Overrides & Exposure */)
                .id_salt("Material Overrides & Exposure")
                .default_open(true)
                .show(ui, |ui| {
                    cfg_changed |= ui
                        .checkbox(
                            &mut cfg.override_neutral_albedo,
                            t("render_debug.neutral_albedo_0_18_mid") /* Neutral Albedo (0.18 Mid-Grey) */,
                        )
                        .on_hover_text(t("render_debug.overrides_all_surface_base_colors") /* Overrides all surface base colors to neutral 18% reflectance */)
                        .changed();

                    ui.horizontal(|ui| {
                        let mut ro_on = cfg.override_roughness.is_some();
                        if ui
                            .checkbox(&mut ro_on, t("render_debug.force_roughness") /* Force Roughness */)
                            .changed()
                        {
                            cfg.override_roughness = if ro_on { Some(0.5) } else { None };
                            cfg_changed = true;
                        }
                        if let Some(ref mut r) = cfg.override_roughness {
                            cfg_changed |= ui
                                .add(egui::Slider::new(r, 0.04..=1.0).fixed_decimals(2))
                                .changed();
                        }
                    });

                    ui.horizontal(|ui| {
                        let mut mo_on = cfg.override_metallic.is_some();
                        if ui
                            .checkbox(&mut mo_on, t("render_debug.force_metallic") /* Force Metallic */)
                            .changed()
                        {
                            cfg.override_metallic = if mo_on { Some(1.0) } else { None };
                            cfg_changed = true;
                        }
                        if let Some(ref mut m) = cfg.override_metallic {
                            cfg_changed |= ui
                                .add(egui::Slider::new(m, 0.0..=1.0).fixed_decimals(2))
                                .changed();
                        }
                    });

                    if settings.debug_view == DebugView::FalseColorExposure {
                        ui.horizontal(|ui| {
                            ui.label(t("render_debug.false_color_ev_bias") /* False Color EV Bias: */);
                            cfg_changed |= ui
                                .add(
                                    egui::Slider::new(&mut cfg.ev_bias, -4.0..=4.0).suffix(" EV"),
                                )
                                .changed();
                        });
                    }
                });

            ui.add_space(4.0);

            // 4. Categorized Diagnostic View Quick Selector
            egui::CollapsingHeader::new(tf("render_debug.view_modes_all_count_diagnostic", &[("all_count", &(DebugView::ALL.len()))]) /* View Modes ({all_count} Diagnostic Views) */)
                .id_salt("View Modes")
                .default_open(true)
                .show(ui, |ui| {
                    for &cat in DebugViewCategory::ALL {
                        let default_open = matches!(
                            cat,
                            DebugViewCategory::DirectLighting
                                | DebugViewCategory::IndirectGi
                                | DebugViewCategory::GBufferMaterial
                        );
                        egui::CollapsingHeader::new(debug_view_category_label(cat))
                            .id_salt(("render_debugger_cat", cat as u8))
                            .default_open(default_open)
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for mode in DebugView::ALL {
                                        if mode.category() != cat {
                                            continue;
                                        }
                                        let sel = settings.debug_view == mode;
                                        if ui
                                            .selectable_label(sel, debug_view_short_label(mode))
                                            .on_hover_text(debug_view_label(mode))
                                            .clicked()
                                        {
                                            push_debug_view_cmd(commands_out, mode);
                                        }
                                    }
                                });
                            });
                    }
                });

            // 5. RenderGraph Diagnostics (Passes, Transient Pool & BindGroup Cache)
            ui.add_space(4.0);
            egui::CollapsingHeader::new(t("render_debug.rendergraph_diagnostics") /* RenderGraph Diagnostics */)
                .id_salt("RenderGraph Diagnostics")
                .default_open(false)
                .show(ui, |ui| {
                    ui.small(tf("render_debug.passes_live_passes_live_culled", &[("live_passes", &graph_stats.live_passes), ("culled_passes", &graph_stats.culled_passes), ("total_passes", &graph_stats.total_passes)]) /* Passes: {live_passes} live / {culled_passes} culled (total {total_passes}) */);
                    ui.small(tf("render_debug.pool_pooled_textures_tex_textures", &[("pooled_textures", &pool_stats.pooled_textures), ("textures_reused_this", &pool_stats.textures_reused_this_frame), ("textures_aliased_thi", &pool_stats.textures_aliased_this_frame), ("pooled_buffers", &pool_stats.pooled_buffers)]) /* Pool: {pooled_textures} tex ({textures_reused_this} reused, {textures_aliased_thi} aliased), {pooled_buffers} buf */);
                    ui.small(tf("render_debug.bindcache_entries_entries_hits_hits", &[("entries", &bind_cache_stats.entries), ("hits", &bind_cache_stats.hits), ("misses", &bind_cache_stats.misses)]) /* BindCache: {entries} entries | {hits} hits / {misses} misses */);
                    if !graph_stats.live_pass_names.is_empty()
                        || !graph_stats.culled_pass_names.is_empty()
                    {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(tf("render_debug.live_live_passes_join", &[("live_passes", &graph_stats.live_passes), ("join", &(graph_stats.live_pass_names.join(", ")))]) /* Live ({live_passes}): {join} */)
                            .size(10.5)
                            .color(theme::TEXT_PRIMARY),
                        );
                        if !graph_stats.culled_pass_names.is_empty() {
                            let unique_culled: Vec<&str> = {
                                let mut seen = HashSet::new();
                                graph_stats
                                    .culled_pass_names
                                    .iter()
                                    .copied()
                                    .filter(|n| seen.insert(*n))
                                    .collect()
                            };
                            ui.label(
                                egui::RichText::new(tf("render_debug.auto_culled_culled_passes_join", &[("culled_passes", &graph_stats.culled_passes), ("join", &(unique_culled.join(", ")))]) /* Auto-Culled ({culled_passes}): {join} */)
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                            );
                        }
                    }
                });

            // 6. LOD & HLOD Controls
            ui.add_space(4.0);
            egui::CollapsingHeader::new("LOD & HLOD")
                .id_salt("LOD & HLOD Controls")
                .default_open(false)
                .show(ui, |ui| {
                    let mut lod = settings.lod;
                    let mut lod_changed = false;
                    ui.horizontal(|ui| {
                        lod_changed |= ui.checkbox(&mut lod.enabled, "Enable LOD").changed();
                        lod_changed |= ui
                            .checkbox(&mut lod.cluster_tree_lod, "Cluster Tree")
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        lod_changed |= ui.checkbox(&mut lod.hlod_enabled, "Enable HLOD").changed();
                        lod_changed |= ui
                            .checkbox(&mut lod.hlod_preview_in_edit, "Edit Preview")
                            .changed();
                    });
                    lod_changed |= ui
                        .add(
                            egui::Slider::new(&mut lod.lod_bias, 0.25..=4.0)
                                .text("LOD Bias")
                                .fixed_decimals(2),
                        )
                        .changed();
                    lod_changed |= ui
                        .add(
                            egui::Slider::new(&mut lod.pixel_error_threshold, 0.5..=16.0)
                                .text("Pixel Error (px)")
                                .fixed_decimals(1),
                        )
                        .changed();
                    lod_changed |= ui
                        .add(
                            egui::Slider::new(&mut lod.lod_density_mult, 0.25..=2.0)
                                .text("Density Mult")
                                .fixed_decimals(2),
                        )
                        .changed();
                    lod_changed |= ui
                        .add(
                            egui::Slider::new(&mut lod.hysteresis, 0.0..=0.45)
                                .text("Hysteresis")
                                .fixed_decimals(2),
                        )
                        .changed();
                    ui.horizontal(|ui| {
                        ui.small("Force LOD:");
                        let choices: [(Option<u8>, &str); 5] = [
                            (None, "Auto"),
                            (Some(0), "0"),
                            (Some(1), "1"),
                            (Some(2), "2"),
                            (Some(3), "3"),
                        ];
                        for (val, label) in choices {
                            if ui
                                .selectable_label(lod.forced_lod == val, label)
                                .clicked()
                                && lod.forced_lod != val
                            {
                                lod.forced_lod = val;
                                lod_changed = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(
                                settings.debug_view == DebugView::LodLevel,
                                "Inspect LOD",
                            )
                            .clicked()
                        {
                            push_debug_view_cmd(commands_out, DebugView::LodLevel);
                        }
                        if ui
                            .selectable_label(
                                settings.debug_view == DebugView::HlodClusters,
                                "Inspect HLOD",
                            )
                            .clicked()
                        {
                            push_debug_view_cmd(commands_out, DebugView::HlodClusters);
                        }
                    });
                    if lod_changed {
                        commands_out.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    lod: Some(lod),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                });
        });

    if cfg_changed {
        push_debug_config_cmd(commands_out, cfg);
    }
}

/// Interactive Viewport Debug Overlays:
/// - Draggable Split-Screen A/B vertical divider + side badges
/// - 2×2 Quad Overview quadrant corner badges
/// - Dynamic color-ramp legends (False Color EV, CSM Cascades, Light Complexity, PBR Validator, etc.)
/// - Non-default Debug Override warning pill with 1-click Reset
///
/// Returns `true` if the user interacted with / dragged an overlay control (e.g. Split divider),
/// so camera orbit/entity picking can cleanly yield focus.
pub fn draw_viewport_debug_overlays(
    ui: &mut egui::Ui,
    viewport_rect: egui::Rect,
    settings: &RenderSettings,
    commands_out: &mut CommandVec,
    open_debugger_out: &mut bool,
) -> bool {
    let mut consumed = false;
    let painter = ui.painter_at(viewport_rect);
    let cmp = settings.debug_config.compare_mode;
    let dv = settings.debug_view;

    let draw_pill = |pos: egui::Pos2, text: &str, text_col: egui::Color32| {
        let galley = painter.layout_no_wrap(
            text.to_string(),
            egui::FontId::proportional(11.0),
            text_col,
        );
        let pad = egui::vec2(6.0, 3.0);
        let rect = egui::Rect::from_min_size(pos, galley.size() + pad * 2.0);
        painter.rect_filled(rect, 3.0, egui::Color32::from_rgba_unmultiplied(14, 16, 22, 210));
        painter.rect_stroke(
            rect,
            3.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(90, 102, 128, 160)),
            egui::StrokeKind::Inside,
        );
        painter.galley(pos + pad, galley, text_col);
    };

    // 1. Split-Screen A/B interactive draggable vertical divider + labels
    if cmp == DebugCompareMode::SplitScreen && dv != DebugView::Final {
        let split_x = settings.debug_config.split_x.clamp(0.05, 0.95);
        let div_x = viewport_rect.left() + split_x * viewport_rect.width();
        let handle_rect = egui::Rect::from_min_max(
            egui::pos2(div_x - 8.0, viewport_rect.top()),
            egui::pos2(div_x + 8.0, viewport_rect.bottom()),
        );
        let id = ui.id().with("viewport_split_screen_divider");
        let resp = ui.interact(handle_rect, id, egui::Sense::drag());
        if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if resp.dragged() {
            consumed = true;
            if let Some(ptr) = ui.ctx().pointer_interact_pos() {
                let new_x = ((ptr.x - viewport_rect.left()) / viewport_rect.width().max(1.0))
                    .clamp(0.05, 0.95);
                let mut cfg = settings.debug_config.clone();
                cfg.split_x = new_x;
                push_debug_config_cmd(commands_out, cfg);
            }
        }
        // Circular grip knob at vertical center of divider
        let center = egui::pos2(div_x, viewport_rect.center().y);
        let knob_col = if resp.dragged() || resp.hovered() {
            theme::ACCENT_BLUE
        } else {
            egui::Color32::from_rgb(235, 240, 250)
        };
        painter.circle_filled(center, 11.0, egui::Color32::from_rgba_unmultiplied(16, 18, 26, 225));
        painter.circle_stroke(center, 11.0, egui::Stroke::new(1.5, knob_col));
        let arrows = painter.layout_no_wrap(
            "◀ ▶".to_string(),
            egui::FontId::proportional(9.5),
            knob_col,
        );
        painter.galley(center - arrows.size() * 0.5, arrows, knob_col);

        // Left / Right side badges
        draw_pill(
            viewport_rect.left_top() + egui::vec2(8.0, 8.0),
            t("render_debug.final_lit") /* Final Lit */,
            egui::Color32::from_rgb(235, 240, 250),
        );
        let right_label = debug_view_short_label(dv);
        let right_galley = painter.layout_no_wrap(
            right_label.to_string(),
            egui::FontId::proportional(11.0),
            theme::ACCENT_BLUE,
        );
        let rx = (viewport_rect.right() - right_galley.size().x - 20.0).max(div_x + 8.0);
        draw_pill(
            egui::pos2(rx, viewport_rect.top() + 8.0),
            right_label,
            theme::ACCENT_BLUE,
        );
    }

    // 2. 2×2 Quad Overview quadrant corner badges
    if cmp == DebugCompareMode::QuadOverview {
        let labels = debug_quad_quadrant_labels(settings.debug_config.quad_preset);
        let mid_x = viewport_rect.center().x;
        let mid_y = viewport_rect.center().y;
        let origins = [
            viewport_rect.left_top() + egui::vec2(8.0, 8.0),
            egui::pos2(mid_x + 8.0, viewport_rect.top() + 8.0),
            egui::pos2(viewport_rect.left() + 8.0, mid_y + 8.0),
            egui::pos2(mid_x + 8.0, mid_y + 8.0),
        ];
        for (i, &pos) in origins.iter().enumerate() {
            draw_pill(pos, labels[i], egui::Color32::from_rgb(235, 242, 255));
        }
    }

    // 3. Dynamic Color-Ramp Legend (bottom-left) for heatmap / validator / EV modes
    let legend = dv.legend();
    if cmp != DebugCompareMode::QuadOverview && !legend.is_empty() {
        let row_h = 15.0;
        let pad = 7.0;
        let title_h = 16.0;
        let box_w = 192.0;
        let box_h = pad * 2.0 + title_h + (legend.len() as f32) * row_h;
        let rect = egui::Rect::from_min_size(
            egui::pos2(viewport_rect.left() + 8.0, viewport_rect.bottom() - box_h - 8.0),
            egui::vec2(box_w, box_h),
        );
        if viewport_rect.contains_rect(rect) {
            painter.rect_filled(rect, 4.0, egui::Color32::from_rgba_unmultiplied(14, 16, 22, 215));
            painter.rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(80, 92, 118, 160)),
                egui::StrokeKind::Inside,
            );
            let title = painter.layout_no_wrap(
                debug_view_short_label(dv).to_string(),
                egui::FontId::proportional(11.0),
                theme::ACCENT_BLUE,
            );
            painter.galley(rect.left_top() + egui::vec2(pad, pad), title, theme::ACCENT_BLUE);

            for (idx, entry) in legend.iter().enumerate() {
                let y = rect.top() + pad + title_h + (idx as f32) * row_h;
                let swatch = egui::Rect::from_min_size(
                    egui::pos2(rect.left() + pad, y + 2.0),
                    egui::vec2(10.0, 10.0),
                );
                let col = egui::Color32::from_rgb(entry.rgb[0], entry.rgb[1], entry.rgb[2]);
                painter.rect_filled(swatch, 2.0, col);
                painter.rect_stroke(
                    swatch,
                    2.0,
                    egui::Stroke::new(0.8, egui::Color32::from_gray(200)),
                    egui::StrokeKind::Inside,
                );
                let g = painter.layout_no_wrap(
                    translate_legend_label(entry.label).to_string(),
                    egui::FontId::proportional(10.5),
                    egui::Color32::from_rgb(225, 230, 240),
                );
                painter.galley(egui::pos2(rect.left() + pad + 15.0, y), g, egui::Color32::WHITE);
            }
        }
    }

    // 4. Active Debug Overrides warning pill (bottom-right) so user never forgets disabled Show Flags
    if !settings.debug_config.is_default_clean() {
        let pill_rect = egui::Rect::from_min_size(
            egui::pos2(viewport_rect.right() - 196.0, viewport_rect.bottom() - 28.0),
            egui::vec2(188.0, 22.0),
        );
        if viewport_rect.contains_rect(pill_rect) {
            let mut child_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(pill_rect)
                    .layout(egui::Layout::right_to_left(egui::Align::Center)),
            );
            egui::Frame::NONE
                .fill(egui::Color32::from_rgba_unmultiplied(64, 42, 12, 225))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(235, 175, 58)))
                .corner_radius(3.0)
                .inner_margin(egui::Margin::symmetric(6, 2))
                .show(&mut child_ui, |ui| {
                    if ui.small_button(t("common.reset") /* Reset */).clicked() {
                        push_debug_config_cmd(commands_out, RenderDebugConfig::default());
                        consumed = true;
                    }
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(t("render_debug.debug_overrides_active") /* Debug Overrides Active */)
                                    .size(10.5)
                                    .color(egui::Color32::from_rgb(255, 212, 118)),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        *open_debugger_out = true;
                        consumed = true;
                    }
                });
        }
    }

    consumed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::{current_language, set_language, UiLanguage};

    #[test]
    fn all_debug_view_legend_labels_are_localized_in_zh_cn() {
        let prev = current_language();
        set_language(UiLanguage::ZhCn);
        let mut checked = 0usize;
        for dv in DebugView::ALL {
            for entry in dv.legend() {
                checked += 1;
                if matches!(entry.label, "-2 EV" | "+2 EV" | "+4 EV") {
                    continue;
                }
                let zh = translate_legend_label(entry.label);
                assert_ne!(
                    zh, entry.label,
                    "DebugView::{dv:?} legend label `{}` fell through untranslated in ZhCn",
                    entry.label
                );
            }
        }
        assert!(
            checked >= 25,
            "expected at least 25 legend entries across DebugView::ALL (including ChemistryField), got {checked}"
        );
        // Verify ChemistryField specifically has 8 localized legend labels.
        assert_eq!(DebugView::ChemistryField.legend().len(), 8);
        set_language(prev);
    }
}
