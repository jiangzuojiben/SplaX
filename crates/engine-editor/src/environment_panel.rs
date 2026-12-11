//! UE5-inspired `Env & Light` panel (`EditorTab::EnvironmentLighting`).
//!
//! Unifies scene atmosphere & light actors (`DirectionalLight` / `SkyLight` inline mixer + fallback sun),
//! shadows & hybrid AO, multi-tier Global Illumination & reflections, and volumetrics / froxel fog,
//! with strict toggle/mode conditional visibility.

use crate::theme;
use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_core::render_settings::{GiTier, ShadowFilterMode, VolSplatBlendMode};
use engine_ecs::components::{DirectionalLightComp, EntityId, SkyLightComp, Transform};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_runtime::host::EngineHost;

type CommandVec = Vec<(EngineCommand, Option<String>)>;

const SHADOW_RESOLUTIONS: [u32; 4] = [256, 512, 1024, 2048];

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
            Self::All => "All",
            Self::LightsAndSky => "Lights & Sky",
            Self::ShadowsAndAo => "Shadows & AO",
            Self::GiAndReflections => "GI & Refl",
            Self::FogAndVolume => "Fog & Vol",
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
                .hint_text("Search environment, lights, GI, fog...")
                .desired_width(ui.available_width() - 26.0),
        );
        if !state.search.is_empty() && ui.small_button("×").on_hover_text("Clear search").clicked()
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
                "atmosphere scene lights sun directional sky light ibl background clear color mixer relight ambient azimuth elevation",
            ) {
                egui::CollapsingHeader::new("Atmosphere & Scene Lights")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        draw_scene_lights_mixer(ui, host, is_playing, commands, &mut out);

                        // Fallback Sun controls (only visible when no DirectionalLight actor exists in scene)
                        if !has_dir_light {
                            ui.add_space(4.0);
                            ui.separator();
                            ui.strong("Fallback Sun & Ambient");
                            if ui
                                .add(
                                    egui::Slider::new(&mut s.sun_azimuth_deg, -180.0..=180.0)
                                        .text("Sun Azimuth °"),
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
                                        .text("Sun Elevation °"),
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
                                ui.label("Sun Color:");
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
                                        .text("Sun Intensity"),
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
                                        .text("Fallback Ambient"),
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
                                    .text("Relight Strength"),
                            )
                            .on_hover_text(
                                "Blend between unlit baked splat albedo (0) and full dynamic PBR lighting (1)",
                            )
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
                            ui.label("Background Clear:");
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
                "shadows 3dgs shadow filter pcss pcf penumbra resolution tint bias alpha cutoff cookie gobo voxel soft shadow voxel cone ao vcao ambient occlusion",
            ) {
                egui::CollapsingHeader::new("Shadows & Ambient Occlusion")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        let mut l = s.lighting.clone();
                        let mut changed = false;

                        changed |= ui.checkbox(&mut l.shadows_enabled, "3DGS Shadows").changed();
                        if l.shadows_enabled {
                            ui.indent("env_shadows_opts", |ui| {
                                egui::ComboBox::from_label("Shadow Filter")
                                    .selected_text(l.shadow_filter.label())
                                    .show_ui(ui, |ui| {
                                        for sf in ShadowFilterMode::ALL {
                                            changed |= ui
                                                .selectable_value(
                                                    &mut l.shadow_filter,
                                                    sf,
                                                    sf.label(),
                                                )
                                                .changed();
                                        }
                                    });
                                egui::ComboBox::from_label("Shadow Resolution")
                                    .selected_text(format!("{}×{}", l.shadow_resolution, l.shadow_resolution))
                                    .show_ui(ui, |ui| {
                                        for res in SHADOW_RESOLUTIONS {
                                            changed |= ui
                                                .selectable_value(
                                                    &mut l.shadow_resolution,
                                                    res,
                                                    format!("{res}×{res}"),
                                                )
                                                .changed();
                                        }
                                    });
                                if l.shadow_filter == ShadowFilterMode::Pcss {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut l.pcss_light_size, 0.05..=8.0)
                                                .text("PCSS Light Size"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut l.pcss_min_penumbra_texels,
                                                0.25..=6.0,
                                            )
                                            .text("PCSS Min Penumbra"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut l.pcss_max_penumbra_texels,
                                                1.0..=32.0,
                                            )
                                            .text("PCSS Max Penumbra"),
                                        )
                                        .changed();
                                }
                                changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut l.voxel_soft_shadow_strength,
                                            0.0..=1.0,
                                        )
                                        .text("Voxel Soft Shadow"),
                                    )
                                    .changed();
                                ui.horizontal(|ui| {
                                    ui.label("Shadow Tint:");
                                    changed |= ui.color_edit_button_rgb(&mut l.shadow_tint).changed();
                                });
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.shadow_alpha_cutoff, 0.05..=0.95)
                                            .text("Shadow Alpha Cutoff"),
                                    )
                                    .changed();
                                if !has_dir_light {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut l.shadow_bias, 0.0..=0.02)
                                                .text("Shadow Depth Bias"),
                                        )
                                        .changed();
                                }
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.shadow_normal_bias, 0.0..=0.25)
                                            .text("Shadow Normal Bias"),
                                    )
                                    .changed();
                            });
                        }

                        egui::CollapsingHeader::new("Directional Light Cookie (Gobo)")
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("URI:");
                                    changed |=
                                        ui.text_edit_singleline(&mut l.dir_cookie_uri).changed();
                                });
                                if !l.dir_cookie_uri.trim().is_empty() {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut l.dir_cookie_strength, 0.0..=1.0)
                                                .text("Cookie Strength"),
                                        )
                                        .changed();
                                    ui.horizontal(|ui| {
                                        ui.label("Scale XY:");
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
                                        ui.label("Scroll XY:");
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
                                            .text("Cookie Rot °"),
                                        )
                                        .changed();
                                }
                            });

                        ui.separator();
                        ui.strong("Ambient Occlusion");
                        changed |= ui
                            .checkbox(&mut l.ao_enabled, "Voxel Cone AO (Soft VCAO)")
                            .changed();
                        if l.ao_enabled {
                            ui.indent("env_ao_opts", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ao_radius, 0.2..=3.5)
                                            .text("AO Radius (m)"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ao_intensity, 0.0..=2.0)
                                            .text("AO Intensity"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ao_min_floor, 0.1..=0.8)
                                            .text("AO Min Floor"),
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
                "global illumination gi tier surfel vct worldrc diffuse boost bounce saturation sky ibl reflections hi-z ssr roughness",
            ) {
                egui::CollapsingHeader::new("Global Illumination & Reflections")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        let mut l = s.lighting.clone();
                        let mut changed = false;

                        egui::ComboBox::from_label("GI Tier")
                            .selected_text(l.gi_tier.label())
                            .show_ui(ui, |ui| {
                                for gt in GiTier::ALL {
                                    changed |= ui
                                        .selectable_value(&mut l.gi_tier, gt, gt.label())
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(egui::Slider::new(&mut l.sky_intensity, 0.0..=2.5).text("Sky IBL"))
                            .changed();

                        if l.gi_tier != GiTier::SkyShOnly {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.surfel_gi_intensity, 0.0..=2.5)
                                        .text("Surfel VCT GI"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.gi_diffuse_color_boost, 0.5..=2.0)
                                        .text("GI Diffuse Boost"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.gi_bounce_saturation, 0.0..=2.5)
                                        .text("GI Bounce Saturation"),
                                )
                                .changed();
                        }

                        if l.gi_tier == GiTier::WorldRcVctSsr {
                            ui.separator();
                            ui.strong("Reflections");
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.ssr_intensity, 0.0..=2.0)
                                        .text("Hi-Z SSR"),
                                )
                                .changed();
                            if l.ssr_intensity > 1e-4 {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut l.ssr_max_roughness, 0.05..=0.75)
                                            .text("SSR Max Roughness"),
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
                "volumetrics fog smolder froxel density scattering color height falloff anisotropy wisp noise local volumes mboit adaptive threshold volumetric gaussians track b",
            ) {
                egui::CollapsingHeader::new("Volumetrics & Fog (Smolder)")
                    .default_open(false)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        let mut v = s.volume.clone();
                        let mut f = s.volumetric_fog.clone();
                        let mut v_changed = false;
                        let mut f_changed = false;

                        ui.strong("Global Froxel Fog (80x45x64)");
                        f_changed |= ui.checkbox(&mut f.enabled, "Enable Volumetric Fog").changed();
                        if f.enabled {
                            ui.indent("env_volfog_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Scattering Color:");
                                    f_changed |=
                                        ui.color_edit_button_rgb(&mut f.scattering_color).changed();
                                });
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.density, 0.0..=0.25)
                                            .text("Density"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.height_falloff, 0.0..=2.0)
                                            .text("Height Falloff"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.base_height, -4.0..=8.0)
                                            .text("Base Height"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.anisotropy, -0.8..=0.85)
                                            .text("Anisotropy g"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.max_distance, 8.0..=120.0)
                                            .text("Max Distance"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.start_distance, 0.0..=60.0)
                                            .text("Start Distance"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.start_fade_distance, 0.0..=20.0)
                                            .text("Start Fade"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.noise_strength, 0.0..=1.0)
                                            .text("3D Wisp Noise"),
                                    )
                                    .changed();
                                f_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut f.ambient_intensity, 0.0..=2.0)
                                            .text("Ambient Int."),
                                    )
                                    .changed();
                            });
                        }

                        ui.separator();
                        ui.strong("Smolder Local Volumes");
                        v_changed |= ui.checkbox(&mut v.enabled, "Enable Volumes").changed();
                        if v.enabled {
                            ui.indent("env_volumes_opts", |ui| {
                                v_changed |= ui
                                    .checkbox(&mut v.volumetric_shadows, "4-Moment MBOIT Vol Shadows")
                                    .changed();
                                v_changed |= ui
                                    .checkbox(
                                        &mut v.adaptive_sampling,
                                        "4x4 Adaptive Sampling Groups",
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
                                                .text("Half-Rate Thresh"),
                                            )
                                            .changed();
                                        v_changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut v.adaptive_quarter_threshold,
                                                    0.02..=0.85,
                                                )
                                                .text("Quarter-Rate Thresh"),
                                            )
                                            .changed();
                                    });
                                }
                                v_changed |= ui
                                    .checkbox(&mut v.blue_noise_jitter, "Blue-Noise Ray Jitter")
                                    .changed();
                                v_changed |= ui
                                    .checkbox(&mut v.use_mip1, "Use Sparse Mip 1 (Half-Res)")
                                    .changed();
                                v_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut v.step_scale, 0.4..=2.5)
                                            .text("Step Scale"),
                                    )
                                    .changed();
                                v_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut v.max_steps, 16..=128)
                                            .text("Max Steps"),
                                    )
                                    .changed();
                                v_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut v.gi_intensity, 0.0..=3.0)
                                            .text("Surfel GI Int."),
                                    )
                                    .changed();

                                ui.separator();
                                ui.strong("Native Volumetric Gaussians (Track B)");
                                egui::ComboBox::from_id_salt("env_vol_splat_blend_mode")
                                    .selected_text(v.vol_splat_blend_mode.label())
                                    .show_ui(ui, |ui| {
                                        for bm in VolSplatBlendMode::ALL {
                                            v_changed |= ui
                                                .selectable_value(
                                                    &mut v.vol_splat_blend_mode,
                                                    bm,
                                                    bm.label(),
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
                                        .text("Vol Splat Density"),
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
            "No DirectionalLight in scene (using fallback sun below)",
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
                        egui::RichText::new("SUN")
                            .size(9.5)
                            .strong()
                            .color(theme::CAT_LIGHT),
                    );
                    ui.label(format!("#{} {}", id.0, name));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Details")
                            .on_hover_text("Select DirectionalLight in Details panel")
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
                                        .prefix("Int "),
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
                        egui::RichText::new("SKY")
                            .size(9.5)
                            .strong()
                            .color(theme::CAT_IMAGE),
                    );
                    ui.label(format!("#{} {}", id.0, name));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Details")
                            .on_hover_text("Select SkyLight in Details panel")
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
                                        .prefix("Int "),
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
            egui::RichText::new(format!(
                "Local scene lights (Point/Spot/Rect): {} (edit via Outliner → Details)",
                local_light_count
            ))
            .color(theme::TEXT_MUTED),
        );
    }

    // ── Quick Create Environment Actors (UE5 Env. Light Mixer style) ──
    ui.add_space(4.0);
    ui.add_enabled_ui(!is_playing, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("+ SunLight").clicked() {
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
            if ui.small_button("+ SkyLight").clicked() {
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
