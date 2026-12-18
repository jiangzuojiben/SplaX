//! UE5-inspired `Env & Light` panel (`EditorTab::EnvironmentLighting`).
//!
//! Unifies scene atmosphere & light actors (`DirectionalLight` / `SkyLight` inline mixer + fallback sun),
//! shadows & hybrid AO, multi-tier Global Illumination & reflections, and volumetrics / froxel fog,
//! with strict toggle/mode conditional visibility.

use crate::i18n::{gi_tier_label, shadow_filter_label, vol_splat_blend_label, t, tf};
use crate::theme;
use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_render_config::render_settings::{GiTier, ShadowFilterMode, VolSplatBlendMode};
use engine_ecs::components::{DirectionalLightComp, EntityId, SkyLightComp, Transform};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_runtime::host::EngineHost;

type CommandVec = Vec<(EngineCommand, Option<String>)>;


#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum EnvFilterCategory {
    #[default]
    All,
    LightsAndSky,
    ShadowsAndAo,
    GiAndReflections,
    FogAndVolume,
}

impl EnvFilterCategory {
    pub const ALL: &'static [Self] = &[
        Self::All,
        Self::LightsAndSky,
        Self::ShadowsAndAo,
        Self::GiAndReflections,
        Self::FogAndVolume,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => t("common.all") /* All */,
            Self::LightsAndSky => t("env.lights_sky") /* Lights & Sky */,
            Self::ShadowsAndAo => t("env.shadows_ao") /* Shadows & AO */,
            Self::GiAndReflections => t("env.gi_refl") /* GI & Refl */,
            Self::FogAndVolume => t("env.fog_vol") /* Fog & Vol */,
        }
    }
}

#[derive(Default)]
pub struct EnvironmentPanelState {
    pub search: String,
    pub filter: EnvFilterCategory,
}

#[derive(Default)]
pub struct EnvironmentPanelOutput {
    pub select_entity: Option<EntityId>,
    pub focus_inspector: bool,
}

fn section_matches(query_lower: &str, keywords: &str) -> bool {
    query_lower.is_empty() || keywords.contains(query_lower)
}

pub fn draw_environment_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut EnvironmentPanelState,
    commands: &mut CommandVec,
) -> EnvironmentPanelOutput {
    let mut out = EnvironmentPanelOutput::default();
    let mut s = host.state.settings.clone();
    let is_playing = host.mode.is_playing();
    let has_dir_light = host
        .active_world()
        .list_entities(None)
        .iter()
        .any(|e| e.components.iter().any(|c| c == "directional_light"));

    // ── UE5-style Search Bar + Category Filter Pills ──
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .hint_text(t("env.search_environment_lights_gi_fog") /* Search environment, lights, GI, fog... */)
                .desired_width(ui.available_width() - 26.0),
        );
        if !state.search.is_empty()
            && ui
                .small_button("×")
                .on_hover_text(t("common.clear_search") /* Clear search */)
                .clicked()
        {
            state.search.clear();
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for &cat in EnvFilterCategory::ALL {
            let active = state.filter == cat;
            if ui.selectable_label(active, cat.label()).clicked() {
                state.filter = cat;
            }
        }
    });
    ui.separator();

    let query = state.search.trim().to_ascii_lowercase();
    let show_cat = |cat: EnvFilterCategory, keywords: &str| {
        (state.filter == EnvFilterCategory::All || state.filter == cat)
            && section_matches(&query, keywords)
    };
    let force_open = !query.is_empty() || state.filter != EnvFilterCategory::All;

    egui::ScrollArea::vertical()
        .id_salt("env_light_mixer_scroll")
        .show(ui, |ui| {
            // ── 1. Atmosphere & Scene Lights (Env. Light Mixer) ──
            if show_cat(
                EnvFilterCategory::LightsAndSky,
                "atmosphere scene lights sun directional sky light ibl background clear color mixer relight ambient azimuth elevation 大气 场景 光源 太阳 方向光 天空光 环境光 重打光 背景 方位角 仰角",
            ) {
                egui::CollapsingHeader::new(t("env.atmosphere_scene_lights") /* Atmosphere & Scene Lights */)
                    .id_salt("Atmosphere & Scene Lights")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        draw_scene_lights_mixer(ui, host, is_playing, commands, &mut out);

                        // Fallback Sun controls (only visible when no DirectionalLight actor exists in scene)
                        if !has_dir_light {
                            ui.add_space(4.0);
                            ui.separator();
                            ui.strong(t("env.fallback_sun_ambient") /* Fallback Sun & Ambient */);
                            if ui
                                .add(
                                    egui::Slider::new(&mut s.sun_azimuth_deg, -180.0..=180.0)
                                        .text(t("env.sun_azimuth") /* Sun Azimuth ° */),
                                )
                                .changed()
                            {
                                commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            sun_azimuth_deg: Some(s.sun_azimuth_deg),
                                            ..Default::default()
                                        },
                                    },
                                    Some("env:sun_azimuth".into()),
                                ));
                            }
                            if ui
                                .add(
                                    egui::Slider::new(&mut s.sun_elevation_deg, 1.0..=89.5)
                                        .text(t("env.sun_elevation") /* Sun Elevation ° */),
                                )
                                .changed()
                            {
                                commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            sun_elevation_deg: Some(s.sun_elevation_deg),
                                            ..Default::default()
                                        },
                                    },
                                    Some("env:sun_elevation".into()),
                                ));
                            }
                            ui.horizontal(|ui| {
                                ui.label(t("env.sun_color") /* Sun Color: */);
                                if ui.color_edit_button_rgb(&mut s.sun_color_srgb).changed() {
                                    commands.push((
                                        EngineCommand::SetRenderSettings {
                                            patch: RenderSettingsPatch {
                                                sun_color_srgb: Some(s.sun_color_srgb),
                                                ..Default::default()
                                            },
                                        },
                                        Some("env:sun_color".into()),
                                    ));
                                }
                            });
                            if ui
                                .add(
                                    egui::Slider::new(&mut s.sun_intensity, 0.0..=5.0)
                                        .text(t("env.sun_intensity") /* Sun Intensity */),
                                )
                                .changed()
                            {
                                commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            sun_intensity: Some(s.sun_intensity),
                                            ..Default::default()
                                        },
                                    },
                                    Some("env:sun_intensity".into()),
                                ));
                            }
                            if ui
                                .add(
                                    egui::Slider::new(&mut s.ambient_strength, 0.0..=1.0)
                                        .text(t("env.fallback_ambient") /* Fallback Ambient */),
                                )
                                .changed()
                            {
                                commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            ambient_strength: Some(s.ambient_strength),
                                            ..Default::default()
                                        },
                                    },
                                    Some("env:ambient_strength".into()),
                                ));
                            }
                        }

                        ui.add_space(4.0);
                        ui.separator();
                        if ui
                            .add(
                                egui::Slider::new(&mut s.relight_strength, 0.0..=1.0)
                                    .text(t("env.relight_strength") /* Relight Strength */),
                            )
                            .on_hover_text(t("env.blend_between_unlit_baked_splat") /* Blend between unlit baked splat albedo (0) and full dynamic PBR lighting (1) */)
                            .changed()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        relight_strength: Some(s.relight_strength),
                                        ..Default::default()
                                    },
                                },
                                Some("env:relight_strength".into()),
                            ));
                        }
                        ui.horizontal(|ui| {
                            ui.label(t("env.background_clear") /* Background Clear: */);
                            let mut bg_rgb = [
                                (s.background_srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (s.background_srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (s.background_srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                            ];
                            if ui.color_edit_button_srgb(&mut bg_rgb).changed() {
                                commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            background_srgb: Some([
                                                bg_rgb[0] as f32 / 255.0,
                                                bg_rgb[1] as f32 / 255.0,
                                                bg_rgb[2] as f32 / 255.0,
                                            ]),
                                            ..Default::default()
                                        },
                                    },
                                    Some("env:bg_color".into()),
                                ));
                            }
                        });
                    });
            }

            // ── 2. Shadows & Ambient Occlusion ──
            if show_cat(
                EnvFilterCategory::ShadowsAndAo,
                "shadows 3dgs shadow filter pcss pcf penumbra resolution tint bias alpha cutoff cookie gobo voxel soft shadow voxel cone ao vcao ambient occlusion 阴影 半影 偏移 法线偏移 过滤 遮罩 投影 体素锥 环境光遮蔽",
            ) {
                egui::CollapsingHeader::new(t("env.shadows_ambient_occlusion") /* Shadows & Ambient Occlusion */)
                    .id_salt("Shadows & Ambient Occlusion")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        let mut l = s.lighting.clone();
                        let mut changed = false;

                        changed |= ui
                            .checkbox(
                                &mut l.shadows_enabled,
                                t("env.n_3dgs_rt_shadows_cluster_bvh") /* 3DGS RT Shadows (Cluster-BVH) */,
                            )
                            .on_hover_text(t("env.directional_sun_shadows_use_2") /* Directional sun shadows use 2-level Cluster-BVH Ray-Gaussian tracing + spatiotemporal denoising. */)
                            .changed();
                        if l.shadows_enabled {
                            ui.indent("env_shadows_opts", |ui| {
                                egui::ComboBox::from_label(t("env.shadow_filter") /* Shadow Filter */)
                                    .selected_text(shadow_filter_label(l.shadow_filter))
                                    .show_ui(ui, |ui| {
                                        for sf in ShadowFilterMode::ALL {
                                            changed |= ui
                                                .selectable_value(
                                                    &mut l.shadow_filter,
                                                    sf,
                                                    shadow_filter_label(sf),
                                                )
                                                .changed();
                                        }
                                    });
                                if l.shadow_filter != ShadowFilterMode::CrispPixelSnapped {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut l.pcss_light_size, 0.0..=2.0)
                                                .text(t("env.rt_sun_light_size") /* RT Sun Light Size */),
                                        )
                                        .on_hover_text(t("env.directional_sun_cone_angular_softness") /* Directional sun cone angular softness for Cluster-BVH RT shadows (0.0 = deterministic hard rays, zero temporal jitter). */)
                                        .changed();
                                }
                                ui.horizontal(|ui| {
                                    ui.label(t("env.shadow_tint") /* Shadow Tint: */);
                                    changed |= ui.color_edit_button_rgb(&mut l.shadow_tint).changed();
                                });
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.shadow_alpha_cutoff, 0.05..=0.95)
                                            .text(t("env.shadow_alpha_cutoff") /* Shadow Alpha Cutoff */),
                                    )
                                    .on_hover_text(t("env.minimum_ray_gaussian_hit_alpha") /* Minimum Ray-Gaussian hit alpha required to occlude directional shadow rays. */)
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.shadow_bias, 0.0..=0.10)
                                            .text(t("env.shadow_depth_bias_t_min") /* Shadow Depth Bias (t_min) */),
                                    )
                                    .on_hover_text(if has_dir_light {
                                        t("env.minimum_ray_t_min_along") /* Minimum ray t_min along sun direction (overridden by DirectionalLightComp when non-default). */
                                    } else {
                                        t("env.minimum_ray_t_min_along_2") /* Minimum ray t_min along sun direction (scaled adaptively at grazing angles). */
                                    })
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.shadow_normal_bias, 0.0..=2.0)
                                            .text(t("env.shadow_normal_bias") /* Shadow Normal Bias */),
                                    )
                                    .on_hover_text(if has_dir_light {
                                        t("env.ray_origin_offset_along_surface") /* Ray origin offset along surface normal (overridden by DirectionalLightComp when non-default). */
                                    } else {
                                        t("env.ray_origin_offset_along_surface_2") /* Ray origin offset along surface normal (scaled adaptively at grazing angles). */
                                    })
                                    .changed();
                                ui.small(
                                    egui::RichText::new(t("env.directional_shadows_use_cluster_bvh") /* Directional shadows use Cluster-BVH RT (legacy CSM resolution/cascade/voxel fields are retained for scene compatibility only). */)
                                        .color(theme::TEXT_MUTED),
                                );
                            });
                        }

                        egui::CollapsingHeader::new(t("env.directional_light_cookie_gobo") /* Directional Light Cookie (Gobo) */)
                            .id_salt("Directional Light Cookie (Gobo)")
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(t("env.uri") /* URI: */);
                                    changed |=
                                        ui.text_edit_singleline(&mut l.dir_cookie_uri).changed();
                                });
                                if !l.dir_cookie_uri.trim().is_empty() {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut l.dir_cookie_strength, 0.0..=1.0)
                                                .text(t("env.cookie_strength") /* Cookie Strength */),
                                        )
                                        .changed();
                                    ui.horizontal(|ui| {
                                        ui.label(t("env.scale_xy") /* Scale XY: */);
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut l.dir_cookie_scale[0])
                                                    .speed(0.05)
                                                    .range(0.01..=64.0),
                                            )
                                            .changed();
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut l.dir_cookie_scale[1])
                                                    .speed(0.05)
                                                    .range(0.01..=64.0),
                                            )
                                            .changed();
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label(t("env.scroll_xy") /* Scroll XY: */);
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut l.dir_cookie_scroll[0])
                                                    .speed(0.02),
                                            )
                                            .changed();
                                        changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut l.dir_cookie_scroll[1])
                                                    .speed(0.02),
                                            )
                                            .changed();
                                    });
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut l.dir_cookie_rotation_deg,
                                                -180.0..=180.0,
                                            )
                                            .text(t("env.cookie_rot") /* Cookie Rot ° */),
                                        )
                                        .changed();
                                }
                            });

                        ui.separator();
                        ui.strong(t("env.ambient_occlusion") /* Ambient Occlusion */);
                        changed |= ui
                            .checkbox(
                                &mut l.ao_enabled,
                                t("env.voxel_cone_ao_soft_vcao") /* Voxel Cone AO (Soft VCAO) */,
                            )
                            .changed();
                        if l.ao_enabled {
                            ui.indent("env_ao_opts", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ao_radius, 0.2..=3.5)
                                            .text(t("env.ao_radius_m") /* AO Radius (m) */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ao_intensity, 0.0..=2.0)
                                            .text(t("env.ao_intensity") /* AO Intensity */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ao_min_floor, 0.1..=0.8)
                                            .text(t("env.ao_min_floor") /* AO Min Floor */),
                                    )
                                    .changed();
                            });
                        }

                        if changed {
                            s.lighting = l.clone();
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        lighting: Some(l),
                                        ..Default::default()
                                    },
                                },
                                Some("env:shadows_ao".into()),
                            ));
                        }
                    });
            }

            // ── 3. Global Illumination & Reflections ──
            if show_cat(
                EnvFilterCategory::GiAndReflections,
                "global illumination gi tier surfel vct worldrc diffuse boost bounce saturation sky ibl reflections hi-z ssr roughness 全局光照 档位 面元 体素锥 辐射级联 漫反射 弹射 饱和度 天空 反射 粗糙度",
            ) {
                egui::CollapsingHeader::new(t("env.global_illumination_reflections") /* Global Illumination & Reflections */)
                    .id_salt("Global Illumination & Reflections")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        let mut l = s.lighting.clone();
                        let mut changed = false;

                        egui::ComboBox::from_label(t("env.gi_tier") /* GI Tier */)
                            .selected_text(gi_tier_label(l.gi_tier))
                            .show_ui(ui, |ui| {
                                for gt in GiTier::ALL {
                                    changed |= ui
                                        .selectable_value(&mut l.gi_tier, gt, gi_tier_label(gt))
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut l.sky_intensity, 0.0..=2.5)
                                    .text(t("env.sky_ibl") /* Sky IBL */),
                            )
                            .changed();

                        if l.gi_tier != GiTier::SkyShOnly {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.surfel_gi_intensity, 0.0..=2.5)
                                        .text(t("env.surfel_vct_gi") /* Surfel VCT GI */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.gi_diffuse_color_boost, 0.5..=2.0)
                                        .text(t("env.gi_diffuse_boost") /* GI Diffuse Boost */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.gi_bounce_saturation, 0.0..=2.5)
                                        .text(t("env.gi_bounce_saturation") /* GI Bounce Saturation */),
                                )
                                .changed();
                        }

                        if l.gi_tier == GiTier::WorldRcVctSsr {
                            ui.separator();
                            ui.strong(t("env.reflections") /* Reflections */);
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.ssr_intensity, 0.0..=2.0)
                                        .text(t("env.hi_z_ssr") /* Hi-Z SSR */),
                                )
                                .changed();
                            if l.ssr_intensity > 1e-4 {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ssr_max_roughness, 0.05..=0.75)
                                            .text(t("env.ssr_max_roughness") /* SSR Max Roughness */),
                                    )
                                    .changed();
                            }
                        }

                        if changed {
                            s.lighting = l.clone();
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        lighting: Some(l),
                                        ..Default::default()
                                    },
                                },
                                Some("env:gi_refl".into()),
                            ));
                        }
                    });
            }

            // ── 4. Atmosphere, Fog & Volumetrics ──
            if show_cat(
                EnvFilterCategory::FogAndVolume,
                "volumetrics fog smolder froxel density scattering color height falloff anisotropy wisp noise local volumes mboit adaptive threshold volumetric gaussians track b 体积雾 雾效 散射 密度 高度 衰减 各向异性 噪声 局部体积 体积阴影 自适应 体积高斯",
            ) {
                egui::CollapsingHeader::new(t("env.volumetrics_fog_smolder") /* Volumetrics & Fog (Smolder) */)
                    .id_salt("Volumetrics & Fog (Smolder)")
                    .default_open(false)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        let mut v = s.volume.clone();
                        let mut f = s.volumetric_fog.clone();
                        let mut v_changed = false;
                        let mut f_changed = false;

                        ui.strong(t("env.global_froxel_fog_80x45x64") /* Global Froxel Fog (80x45x64) */);
                        f_changed |= ui
                            .checkbox(&mut f.enabled, t("env.enable_volumetric_fog") /* Enable Volumetric Fog */)
                            .changed();
                        if f.enabled {
                            ui.indent("env_volfog_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(t("env.scattering_color") /* Scattering Color: */);
                                    f_changed |=
                                        ui.color_edit_button_rgb(&mut f.scattering_color).changed();
                                });
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.density, 0.0..=0.25)
                                            .text(t("env.density") /* Density */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.height_falloff, 0.0..=2.0)
                                            .text(t("env.height_falloff") /* Height Falloff */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.base_height, -4.0..=8.0)
                                            .text(t("env.base_height") /* Base Height */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.anisotropy, -0.8..=0.85)
                                            .text(t("env.anisotropy_g") /* Anisotropy g */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.max_distance, 8.0..=120.0)
                                            .text(t("env.max_distance") /* Max Distance */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.start_distance, 0.0..=60.0)
                                            .text(t("env.start_distance") /* Start Distance */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.start_fade_distance, 0.0..=20.0)
                                            .text(t("env.start_fade") /* Start Fade */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.noise_strength, 0.0..=1.0)
                                            .text(t("env.n_3d_wisp_noise") /* 3D Wisp Noise */),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.ambient_intensity, 0.0..=2.0)
                                            .text(t("env.ambient_int") /* Ambient Int. */),
                                    )
                                    .changed();
                            });
                        }

                        ui.separator();
                        ui.strong(t("env.smolder_local_volumes") /* Smolder Local Volumes */);
                        v_changed |= ui
                            .checkbox(&mut v.enabled, t("env.enable_volumes") /* Enable Volumes */)
                            .changed();
                        if v.enabled {
                            ui.indent("env_volumes_opts", |ui| {
                                v_changed |= ui
                                    .checkbox(
                                        &mut v.volumetric_shadows,
                                        t("env.n_4_moment_mboit_vol_shadows") /* 4-Moment MBOIT Vol Shadows */,
                                    )
                                    .changed();
                                v_changed |= ui
                                    .checkbox(
                                        &mut v.adaptive_sampling,
                                        t("env.n_4x4_adaptive_sampling_groups") /* 4x4 Adaptive Sampling Groups */,
                                    )
                                    .changed();
                                if v.adaptive_sampling {
                                    ui.indent("env_vol_adaptive_opts", |ui| {
                                        v_changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut v.adaptive_half_threshold,
                                                    0.05..=0.95,
                                                )
                                                .text(t("env.half_rate_thresh") /* Half-Rate Thresh */),
                                            )
                                            .changed();
                                        v_changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut v.adaptive_quarter_threshold,
                                                    0.02..=0.85,
                                                )
                                                .text(t("env.quarter_rate_thresh") /* Quarter-Rate Thresh */),
                                            )
                                            .changed();
                                    });
                                }
                                v_changed |= ui
                                    .checkbox(
                                        &mut v.blue_noise_jitter,
                                        t("env.blue_noise_ray_jitter") /* Blue-Noise Ray Jitter */,
                                    )
                                    .changed();
                                v_changed |= ui
                                    .checkbox(
                                        &mut v.use_mip1,
                                        t("env.use_sparse_mip_1_half") /* Use Sparse Mip 1 (Half-Res) */,
                                    )
                                    .changed();
                                v_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut v.step_scale, 0.4..=2.5)
                                            .text(t("env.step_scale") /* Step Scale */),
                                    )
                                    .changed();
                                v_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut v.max_steps, 16..=128)
                                            .text(t("env.max_steps") /* Max Steps */),
                                    )
                                    .changed();
                                v_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut v.gi_intensity, 0.0..=3.0)
                                            .text(t("env.surfel_gi_int") /* Surfel GI Int. */),
                                    )
                                    .changed();

                                ui.separator();
                                ui.strong(t("env.native_volumetric_gaussians_track_b") /* Native Volumetric Gaussians (Track B) */);
                                egui::ComboBox::from_id_salt("env_vol_splat_blend_mode")
                                    .selected_text(vol_splat_blend_label(v.vol_splat_blend_mode))
                                    .show_ui(ui, |ui| {
                                        for bm in VolSplatBlendMode::ALL {
                                            v_changed |= ui
                                                .selectable_value(
                                                    &mut v.vol_splat_blend_mode,
                                                    bm,
                                                    vol_splat_blend_label(bm),
                                                )
                                                .changed();
                                        }
                                    });
                                v_changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut v.vol_splat_density_scale,
                                            0.1..=4.0,
                                        )
                                        .text(t("env.vol_splat_density") /* Vol Splat Density */),
                                    )
                                    .changed();
                            });
                        }

                        if v_changed || f_changed {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        volume: if v_changed { Some(v) } else { None },
                                        volumetric_fog: if f_changed { Some(f) } else { None },
                                        ..Default::default()
                                    },
                                },
                                Some("env:volumetrics".into()),
                            ));
                        }
                    });
            }
        });

    out
}

fn draw_scene_lights_mixer(
    ui: &mut egui::Ui,
    host: &EngineHost,
    is_playing: bool,
    commands: &mut CommandVec,
    out: &mut EnvironmentPanelOutput,
) {
    let world = host.active_world();
    let entities = world.list_entities(None);

    let mut dir_lights = Vec::new();
    let mut sky_lights = Vec::new();
    let mut local_light_count = 0usize;

    for ent in &entities {
        let has_dir = ent.components.iter().any(|c| c == "directional_light");
        let has_sky = ent.components.iter().any(|c| c == "sky_light");
        let has_local = ent
            .components
            .iter()
            .any(|c| c == "point_light" || c == "spot_light" || c == "rect_light");
        if has_dir {
            dir_lights.push((ent.id, ent.name.clone()));
        }
        if has_sky {
            sky_lights.push((ent.id, ent.name.clone()));
        }
        if has_local {
            local_light_count += 1;
        }
    }

    // ── Directional Lights (Sun) ──
    if dir_lights.is_empty() {
        ui.colored_label(
            theme::WARN_YELLOW,
            t("env.no_directionallight_scene_using_fallback") /* No DirectionalLight in scene (using fallback sun below) */,
        );
    } else {
        for (id, name) in &dir_lights {
            let Some(bp) = world.export_blueprint(*id) else {
                continue;
            };
            let Some(mut dl) = bp.get_comp::<DirectionalLightComp>("directional_light") else {
                continue;
            };
            let mut changed = false;
            ui.push_id(("mixer_dir", id.0), |ui| {
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!is_playing, |ui| {
                        changed |= ui.checkbox(&mut dl.enabled, "").changed();
                    });
                    ui.label(
                        egui::RichText::new(t("env.sun") /* SUN */)
                            .size(9.5)
                            .strong()
                            .color(theme::CAT_LIGHT),
                    );
                    ui.label(format!("#{} {}", id.0, name));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button(t("env.details") /* Details */)
                            .on_hover_text(t("env.select_directionallight_in_details_panel") /* Select DirectionalLight in Details panel */)
                            .clicked()
                        {
                            out.select_entity = Some(*id);
                            out.focus_inspector = true;
                        }
                        ui.add_enabled_ui(!is_playing, |ui| {
                            let mut rgb = [
                                (dl.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (dl.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (dl.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                            ];
                            if ui.color_edit_button_srgb(&mut rgb).changed() {
                                dl.color = [
                                    rgb[0] as f32 / 255.0,
                                    rgb[1] as f32 / 255.0,
                                    rgb[2] as f32 / 255.0,
                                ];
                                changed = true;
                            }
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut dl.intensity)
                                        .speed(0.02)
                                        .range(0.0..=5.0)
                                        .prefix(t("env.int") /* Int */),
                                )
                                .changed();
                        });
                    });
                });
            });
            if changed {
                commands.push((
                    EngineCommand::PatchEntity {
                        id: *id,
                        patch: EntityPatch::default().with_set("directional_light", &dl),
                    },
                    Some(format!("env_mixer_dir:{}", id.0)),
                ));
            }
        }
    }

    // ── Sky Lights (IBL / Atmosphere) ──
    if !sky_lights.is_empty() {
        ui.add_space(2.0);
        for (id, name) in &sky_lights {
            let Some(bp) = world.export_blueprint(*id) else {
                continue;
            };
            let Some(mut sky) = bp.get_comp::<SkyLightComp>("sky_light") else {
                continue;
            };
            let mut changed = false;
            ui.push_id(("mixer_sky", id.0), |ui| {
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!is_playing, |ui| {
                        changed |= ui.checkbox(&mut sky.enabled, "").changed();
                    });
                    ui.label(
                        egui::RichText::new(t("env.sky") /* SKY */)
                            .size(9.5)
                            .strong()
                            .color(theme::CAT_IMAGE),
                    );
                    ui.label(format!("#{} {}", id.0, name));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button(t("env.details") /* Details */)
                            .on_hover_text(t("env.select_skylight_in_details_panel") /* Select SkyLight in Details panel */)
                            .clicked()
                        {
                            out.select_entity = Some(*id);
                            out.focus_inspector = true;
                        }
                        ui.add_enabled_ui(!is_playing, |ui| {
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut sky.intensity)
                                        .speed(0.02)
                                        .range(0.0..=3.0)
                                        .prefix(t("env.int") /* Int */),
                                )
                                .changed();
                        });
                    });
                });
            });
            if changed {
                commands.push((
                    EngineCommand::PatchEntity {
                        id: *id,
                        patch: EntityPatch::default().with_set("sky_light", &sky),
                    },
                    Some(format!("env_mixer_sky:{}", id.0)),
                ));
            }
        }
    }

    if local_light_count > 0 {
        ui.small(
            egui::RichText::new(tf("env.local_scene_lights_point_spot", &[("local_light_count", &local_light_count)]) /* Local scene lights (Point/Spot/Rect): {local_light_count} (edit via Outliner → Details) */)
            .color(theme::TEXT_MUTED),
        );
    }

    // ── Quick Create Environment Actors (UE5 Env. Light Mixer style) ──
    ui.add_space(4.0);
    ui.add_enabled_ui(!is_playing, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.small_button(t("env.sunlight") /* + SunLight */).clicked() {
                commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "SunLight".into(),
                            tags: vec!["light".into(), "sun".into()],
                            transform: Transform {
                                pos: [2.5, 3.5, 2.0],
                                rot_deg: [-54.0, 38.0, 0.0],
                                scale: [1.0; 3],
                            },
                            ..Default::default()
                        }
                        .with_comp(
                            "directional_light",
                            &DirectionalLightComp {
                                color: [1.0, 1.0, 1.0],
                                intensity: 0.92,
                                ambient: 0.36,
                                enabled: true,
                                ..Default::default()
                            },
                        ),
                    },
                    None,
                ));
                out.focus_inspector = true;
            }
            if ui.small_button(t("env.skylight") /* + SkyLight */).clicked() {
                commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "SkyLight".into(),
                            tags: vec!["light".into(), "sky".into()],
                            ..Default::default()
                        }
                        .with_comp("sky_light", &SkyLightComp::default()),
                    },
                    None,
                ));
                out.focus_inspector = true;
            }
        });
    });
}
