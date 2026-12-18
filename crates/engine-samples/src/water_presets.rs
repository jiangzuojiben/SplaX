use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_audio::{AudioSourceComp, AudioStreamSource, SynthPreset};
use engine_chemistry::{EnvironmentFieldComp, EnvironmentFieldConfig};
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_core::lighting::{AreaLightShape, AreaLightShadowMode};
use engine_render_config::render_settings::{
    BloomFftSize, BloomSpace, ColorManagementSettings, DebugView, ExposureMode, FootprintShape,
    GiTier, LightingSettings, PostProcessSettings, RenderSettings, ShadowFilterMode,
    StylizationPipelineMode, TonemapperKind, VolumetricFogSettings,
};
use engine_curve::{ControlPoint, CurveKind, Spline3D};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, EntityId, PointLightComp, RectLightComp, ScriptComp,
    ScriptValue, SkyLightComp, SkyLightMode, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
use engine_splat::proc_generators::{
    ArchBuildComp, ArchKind, CanopyStyle, GeoFormComp, GeoFormKind, VegetationComp, VegetationKind,
};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_terrain::{
    TerrainClipmapConfig, TerrainComp, TerrainGenConfig, TerrainRenderMode, TerrainSpline,
    TerrainSplineKind, TerrainWaterMode,
};
use engine_vfx::VfxEmitterComp;
use engine_water::{
    BuoyancyComp, BuoyancyProbe, OceanSpectrumConfig, WaterBodyComp, WaterMaterialPreset,
    WaterQualityTier, WaterfallParams,
};
use engine_wind::{WindFieldComp, WindResponderComp};
use glam::Vec3;

/// Compute exact Euler `rot_deg` (`YXZ`) matching `engine_scene::scene_doc::orbit_camera_from_comp`
/// so a camera at `eye` looks directly at `target` with zero roll.
fn look_at_rot_deg(eye: [f32; 3], target: [f32; 3]) -> [f32; 3] {
    let dir = (Vec3::from(target) - Vec3::from(eye)).normalize_or_zero();
    if dir.length_squared() < 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    let back = -dir;
    let pitch_deg = -back.y.clamp(-1.0, 1.0).asin().to_degrees();
    let yaw_deg = if back.x * back.x + back.z * back.z > 1e-6 {
        back.x.atan2(back.z).to_degrees()
    } else {
        0.0
    };
    [pitch_deg, yaw_deg, 0.0]
}

fn mat_solid(color: [u8; 3], color_alt: [u8; 3], roughness: f32, metallic: f32, ramp_id: u8) -> PixelMaterialComp {
    PixelMaterialComp {
        color,
        color_alt: Some(color_alt),
        color_noise: 0.08,
        ramp_id,
        footprint: FootprintShape::Square,
        roughness,
        metallic,
        specular: 0.5,
        opacity: 0.99,
        outline_group_id: 2,
        ..Default::default()
    }
}

fn spawn_camera(
    world: &mut GameWorld,
    name: &str,
    eye: [f32; 3],
    target: [f32; 3],
    fov_y_deg: f32,
    far: f32,
    is_primary: bool,
) -> EntityId {
    let dist = (Vec3::from(target) - Vec3::from(eye)).length().max(2.0);
    spawn_sample(
        world,
        SampleBlueprint {
            name: name.into(),
            tags: if is_primary {
                vec!["camera".into(), "main".into()]
            } else {
                vec!["camera".into(), "showcase".into()]
            },
            transform: Transform {
                pos: eye,
                rot_deg: look_at_rot_deg(eye, target),
                scale: [1.0, 1.0, 1.0],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Perspective,
                fov_y_deg,
                ortho_half_height: 4.5,
                near: 0.15,
                far,
                focus_distance: dist,
                is_primary,
                ..CameraComp::default()
            }),
            ..Default::default()
        },
    )
}

fn spawn_point_light(
    world: &mut GameWorld,
    name: &str,
    pos: [f32; 3],
    color: [f32; 3],
    intensity: f32,
    radius: f32,
    cast_shadows: bool,
    extra_tag: &str,
) -> EntityId {
    spawn_sample(
        world,
        SampleBlueprint {
            name: name.into(),
            tags: vec!["light".into(), "point".into(), extra_tag.into()],
            transform: Transform {
                pos,
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color,
                intensity,
                radius,
                source_radius: 0.16,
                falloff_exponent: 2.0,
                use_inverse_squared: true,
                cast_shadows,
                enabled: true,
            }),
            ..Default::default()
        },
    )
}

fn spawn_rock(
    world: &mut GameWorld,
    name: &str,
    pos: [f32; 3],
    rot_y_deg: f32,
    size: [f32; 3],
    kind: GeoFormKind,
    seed: u32,
    primary: [u8; 3],
    secondary: [u8; 3],
) {
    spawn_sample(
        world,
        SampleBlueprint {
            name: name.into(),
            tags: vec!["static".into(), "rock".into(), "geology".into()],
            transform: Transform {
                pos,
                rot_deg: [0.0, rot_y_deg, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            geo_form: Some(GeoFormComp {
                kind,
                seed,
                size,
                strata_count: 5,
                detail_noise: 0.34,
                facet_sharpness: 0.68,
                primary_color: primary,
                secondary_color: secondary,
                snow_cap: 0.0,
                splat_res: 0.10,
            }),
            ..Default::default()
        },
    );
}

fn spawn_tree(
    world: &mut GameWorld,
    name: &str,
    pos: [f32; 3],
    canopy_style: CanopyStyle,
    height: f32,
    canopy_radius: f32,
    seed: u32,
    leaf_color: [u8; 3],
    leaf_tip_color: [u8; 3],
    stiffness: f32,
) {
    spawn_sample(
        world,
        SampleBlueprint {
            name: name.into(),
            tags: vec!["vegetation".into(), "tree".into()],
            transform: Transform {
                pos,
                rot_deg: [0.0, (seed as f32 * 47.0) % 360.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            vegetation: Some(VegetationComp {
                kind: VegetationKind::Tree,
                canopy_style,
                seed,
                height,
                trunk_radius: 0.18,
                canopy_radius,
                branch_levels: 2,
                branch_spread: 0.72,
                leaf_density: 0.92,
                bark_color: [98, 72, 54],
                leaf_color,
                leaf_tip_color,
                wind_weight: 1.0,
                splat_res: 0.11,
                vine_anchors: Vec::new(),
            }),
            wind_responder: Some(WindResponderComp {
                enabled: true,
                stiffness,
                damping: 3.4,
                bend_scale: 0.14,
                flutter_scale: 0.24,
                ..WindResponderComp::default()
            }),
            ..Default::default()
        },
    );
}

/// Default `RenderSettings` baseline for the Water Showcase scenes (all default to `StylizedHdrToPixel`).
pub fn water_showcase_render_settings(name: &str) -> Option<RenderSettings> {
    match name {
        "water_ocean_coast" => Some(RenderSettings {
            pixel_scale: 1,
            splat_scale: 1.15,
            dither_strength: 0.06,
            outline_enabled: true,
            outline_depth_thresh: 1.45,
            outline_normal_thresh: -1.0,
            outline_color_srgb: [0.06, 0.09, 0.14],
            sun_azimuth_deg: -52.0,
            sun_elevation_deg: 28.0,
            sun_color_srgb: [1.0, 0.90, 0.72],
            sun_intensity: 2.55,
            relight_strength: 1.0,
            ambient_strength: 0.40,
            background_srgb: [0.36, 0.62, 0.88],
            animate: true,
            debug_view: DebugView::Final,
            pipeline_mode: StylizationPipelineMode::StylizedHdrToPixel,
            lighting: LightingSettings {
                shadows_enabled: true,
                shadow_filter: ShadowFilterMode::SmoothPcf,
                shadow_resolution: 2048,
                gi_tier: GiTier::WorldRcVctSsr,
                surfel_gi_intensity: 1.45,
                ssr_intensity: 0.85,
                sky_intensity: 1.50,
                ssr_max_roughness: 0.50,
                ..LightingSettings::default()
            },
            color: ColorManagementSettings {
                tonemapper: TonemapperKind::AgX,
                white_temp_k: 6100.0,
                ..ColorManagementSettings::default()
            },
            post: PostProcessSettings {
                exposure_mode: ExposureMode::Manual,
                exposure_ev100: 0.55,
                bloom_enabled: true,
                bloom_space: BloomSpace::FullRes,
                bloom_fft_size: BloomFftSize::Medium512,
                bloom_threshold: 1.25,
                bloom_intensity: 0.14,
                vignette_intensity: 0.08,
                ..PostProcessSettings::default()
            },
            volumetric_fog: VolumetricFogSettings {
                enabled: true,
                density: 0.0045,
                height_falloff: 0.12,
                base_height: 0.0,
                scattering_color: [0.76, 0.88, 0.98],
                anisotropy: 0.62,
                start_distance: 18.0,
                start_fade_distance: 12.0,
                max_distance: 180.0,
                noise_strength: 0.12,
                ambient_intensity: 0.40,
            },
            ..RenderSettings::default()
        }),
        "water_river_waterfall" => Some(RenderSettings {
            pixel_scale: 1,
            splat_scale: 1.12,
            dither_strength: 0.06,
            outline_enabled: true,
            outline_depth_thresh: 1.35,
            outline_normal_thresh: -1.0,
            outline_color_srgb: [0.06, 0.08, 0.09],
            sun_azimuth_deg: -46.0,
            sun_elevation_deg: 38.0,
            sun_color_srgb: [1.0, 0.93, 0.80],
            sun_intensity: 2.35,
            relight_strength: 1.0,
            ambient_strength: 0.36,
            background_srgb: [0.34, 0.58, 0.82],
            animate: true,
            debug_view: DebugView::Final,
            pipeline_mode: StylizationPipelineMode::StylizedHdrToPixel,
            lighting: LightingSettings {
                shadows_enabled: true,
                shadow_filter: ShadowFilterMode::SmoothPcf,
                shadow_resolution: 2048,
                gi_tier: GiTier::WorldRcVctSsr,
                surfel_gi_intensity: 1.55,
                ssr_intensity: 0.78,
                sky_intensity: 1.45,
                ssr_max_roughness: 0.50,
                ..LightingSettings::default()
            },
            color: ColorManagementSettings {
                tonemapper: TonemapperKind::AgX,
                white_temp_k: 6200.0,
                ..ColorManagementSettings::default()
            },
            post: PostProcessSettings {
                exposure_mode: ExposureMode::Manual,
                exposure_ev100: 0.50,
                bloom_enabled: true,
                bloom_space: BloomSpace::FullRes,
                bloom_fft_size: BloomFftSize::Medium512,
                bloom_threshold: 1.05,
                bloom_intensity: 0.18,
                vignette_intensity: 0.10,
                ..PostProcessSettings::default()
            },
            volumetric_fog: VolumetricFogSettings {
                enabled: true,
                density: 0.0085,
                height_falloff: 0.18,
                base_height: 0.0,
                scattering_color: [0.80, 0.90, 0.98],
                anisotropy: 0.58,
                start_distance: 6.0,
                start_fade_distance: 5.0,
                max_distance: 70.0,
                noise_strength: 0.22,
                ambient_intensity: 0.38,
            },
            ..RenderSettings::default()
        }),
        "water_night_canal" => Some(RenderSettings {
            pixel_scale: 1,
            splat_scale: 1.12,
            dither_strength: 0.07,
            outline_enabled: true,
            outline_depth_thresh: 1.30,
            outline_normal_thresh: -1.0,
            outline_color_srgb: [0.03, 0.04, 0.08],
            sun_azimuth_deg: 135.0,
            sun_elevation_deg: 24.0,
            sun_color_srgb: [0.46, 0.62, 0.98],
            sun_intensity: 0.45,
            relight_strength: 1.0,
            ambient_strength: 0.20,
            background_srgb: [0.04, 0.06, 0.14],
            animate: true,
            debug_view: DebugView::Final,
            pipeline_mode: StylizationPipelineMode::StylizedHdrToPixel,
            lighting: LightingSettings {
                shadows_enabled: true,
                shadow_filter: ShadowFilterMode::SmoothPcf,
                shadow_resolution: 2048,
                gi_tier: GiTier::WorldRcVctSsr,
                surfel_gi_intensity: 1.65,
                ssr_intensity: 1.0,
                sky_intensity: 0.85,
                ssr_max_roughness: 0.55,
                ..LightingSettings::default()
            },
            color: ColorManagementSettings {
                tonemapper: TonemapperKind::AgX,
                white_temp_k: 5600.0,
                ..ColorManagementSettings::default()
            },
            post: PostProcessSettings {
                exposure_mode: ExposureMode::Manual,
                exposure_ev100: 0.35,
                bloom_enabled: true,
                bloom_space: BloomSpace::FullRes,
                bloom_fft_size: BloomFftSize::Medium512,
                bloom_threshold: 0.92,
                bloom_intensity: 0.24,
                vignette_intensity: 0.14,
                ..PostProcessSettings::default()
            },
            volumetric_fog: VolumetricFogSettings {
                enabled: true,
                density: 0.011,
                height_falloff: 0.18,
                base_height: 0.0,
                scattering_color: [0.22, 0.34, 0.64],
                anisotropy: 0.55,
                start_distance: 4.0,
                start_fade_distance: 4.0,
                max_distance: 65.0,
                noise_strength: 0.20,
                ambient_intensity: 0.28,
            },
            ..RenderSettings::default()
        }),
        _ => None,
    }
}

pub fn water_showcase_editor_camera(name: &str) -> Option<OrbitCamera> {
    let base = OrbitCamera::new_isometric();
    let (eye, target, fov, far) = match name {
        "water_ocean_coast" => ([68.0, 10.5, 52.0], [26.0, 2.4, 18.0], 42.0, 600.0),
        "water_river_waterfall" => ([9.2, 5.4, 16.5], [0.0, 2.8, 1.8], 42.0, 220.0),
        "water_night_canal" => ([1.8, 2.35, 16.0], [0.0, 1.35, -3.5], 44.0, 180.0),
        _ => return None,
    };
    let dir = (Vec3::from(target) - Vec3::from(eye)).normalize();
    let back = -dir;
    let dist = (Vec3::from(target) - Vec3::from(eye)).length();
    Some(OrbitCamera {
        target: Vec3::from(target),
        yaw: back.x.atan2(back.z),
        pitch: back.y.clamp(-1.0, 1.0).asin(),
        roll_rad: 0.0,
        distance: dist,
        fov_y_deg: fov,
        near: 0.15,
        far,
        ..base
    })
}

/// Showcase 1 (`water_ocean_coast`):
/// 512x512 GpuClipmapSplats volcanic archipelago + 3-Cascade JONSWAP FFT Ocean + Wind Coupling
/// + Harbor Pier & Lighthouse + Luau-scripted PatrolBoat generating Kelvin Wave Particle wakes.
pub fn preset_water_ocean_coast() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Water Showcase 1: Large-Scale Clipmap Coast & FFT Ocean".to_string(),
        default_res: 0.14,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.36, 0.62, 0.88],
    });

    // 1. 512x512 GPU Clipmap Coastal Island (`render_mode: gpu_clipmap_splats`, seabed preserved)
    let terrain_cfg = TerrainGenConfig {
        seed: 4096,
        grid_x: 512,
        grid_z: 512,
        cell_size: 0.5,
        chunk_size: 32,
        amplitude: 14.0,
        frequency: 0.045,
        octaves: 5,
        ridge_weight: 0.42,
        terrace_steps: None,
        island_falloff: 0.72,
        erosion_iterations: 4,
        water_level: Some(0.0),
        contour_enabled: false,
        cliff_fill_enabled: true,
        scatter_enabled: false,
        splat_scale: 0.94,
        render_mode: TerrainRenderMode::GpuClipmapSplats,
        water_mode: TerrainWaterMode::ExternalWaterSystem,
        clipmap: TerrainClipmapConfig {
            rings: 6,
            ring_grid: 80,
            inner_step: 0.22,
            cliff_fill: true,
            macro_detail_strength: 0.28,
            max_splats: 65536,
        },
        ..TerrainGenConfig::default()
    };
    let terrain_comp = TerrainComp::new(terrain_cfg.clone());
    let grid = engine_terrain::generate_heightfield(&terrain_comp.config, &terrain_comp.biomes);

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CoastalClipmapIsland".into(),
            tags: vec!["terrain".into(), "clipmap".into(), "coast".into()],
            terrain: Some(terrain_comp),
            ..Default::default()
        },
    );

    // 2. Infinite 3-Cascade JONSWAP FFT Ocean + GPU Wave Particles
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "InfiniteFftOcean".into(),
            tags: vec!["water".into(), "ocean".into(), "fft".into()],
            water_body: Some(WaterBodyComp {
                enabled: true,
                kind: engine_water::WaterKind::Ocean,
                material: engine_water::WaterMaterial::from_preset(WaterMaterialPreset::ClearTropical),
                ocean_spectrum: OceanSpectrumConfig {
                    wind_speed: 10.2,
                    wind_angle_deg: 32.0,
                    fetch: 140_000.0,
                    swell: 0.56,
                    choppiness: 1.35,
                    wave_scale: 1.0,
                    cascade_lengths: [250.0, 45.0, 7.0],
                    wind_field_coupling: 1.0,
                    foam_bias: 0.30,
                },
                splat_density: 1.15,
                quality_tier: WaterQualityTier::High,
                enable_splat_spray: true,
                terrain_sync: true,
                ..WaterBodyComp::default()
            }),
            ..Default::default()
        },
    );

    // 3. Coupled Coastal Sea Breeze WindField
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CoastalWindField".into(),
            tags: vec!["wind".into(), "environment".into()],
            wind_field: Some(WindFieldComp {
                enabled: true,
                follow_focus: true,
                global_direction: [0.84, 0.02, 0.54],
                global_speed: 7.2,
                gust_strength: 2.6,
                gust_frequency: 0.45,
                turbulence_strength: 1.15,
                vfx_drag_strength: 2.2,
                show_wind_streaks: true,
                streak_count: 14,
                ..WindFieldComp::default()
            }),
            ..Default::default()
        },
    );

    // Find highest dry coastal headland in the SE quadrant for the Lighthouse!
    let mut lh_pos = [32.0f32, 2.5f32, 20.0f32];
    let mut best_lh_h = -99.0f32;
    for ix in 20..=44 {
        for iz in 10..=30 {
            let x = ix as f32;
            let z = iz as f32;
            let h = grid.sample_height(x, z);
            if h > best_lh_h {
                best_lh_h = h;
                lh_pos = [x, h, z];
            }
        }
    }

    // Find a shallow shoreline point along radial line outward from lighthouse toward SE bay
    let dir_out = Vec3::new(lh_pos[0], 0.0, lh_pos[2]).normalize_or_zero();
    let mut pier_anchor = [lh_pos[0] + dir_out.x * 12.0, 0.0f32, lh_pos[2] + dir_out.z * 12.0];
    for step in 4..40 {
        let d = step as f32 * 0.75;
        let px = lh_pos[0] + dir_out.x * d;
        let pz = lh_pos[2] + dir_out.z * d;
        let h = grid.sample_height(px, pz);
        if h <= 0.15 && h >= -0.8 {
            pier_anchor = [px, 0.0, pz];
            break;
        }
    }
    let yaw_bay = dir_out.x.atan2(dir_out.z).to_degrees();

    // 4. Headland Lighthouse (Stone Base + Tower + Lantern Room + Warm Beacon PointLight)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LighthouseBase".into(),
            tags: vec!["static".into(), "lighthouse".into(), "architecture".into()],
            transform: Transform {
                pos: [lh_pos[0], lh_pos[1] + 0.55, lh_pos[2]],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder { radius: 2.4, half_height: 1.2 },
                op: CsgOp::Union,
                res_override: Some(0.14),
                ..Default::default()
            }),
            material: Some(mat_solid([134, 138, 146], [102, 106, 114], 0.85, 0.0, 0)),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LighthouseTower".into(),
            tags: vec!["static".into(), "lighthouse".into()],
            transform: Transform {
                pos: [lh_pos[0], lh_pos[1] + 5.55, lh_pos[2]],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder { radius: 1.45, half_height: 3.8 },
                op: CsgOp::Union,
                res_override: Some(0.13),
                ..Default::default()
            }),
            material: Some(mat_solid([236, 232, 224], [198, 56, 46], 0.55, 0.05, 0)),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LighthouseLanternCap".into(),
            tags: vec!["static".into(), "lighthouse".into()],
            transform: Transform {
                pos: [lh_pos[0], lh_pos[1] + 9.80, lh_pos[2]],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder { radius: 1.65, half_height: 0.45 },
                op: CsgOp::Union,
                res_override: Some(0.12),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                emissive_color: [1.0, 0.78, 0.36],
                emissive_intensity: 4.5,
                ..mat_solid([255, 220, 142], [255, 192, 92], 0.25, 0.4, 0)
            }),
            ..Default::default()
        },
    );
    spawn_point_light(
        &mut world,
        "LighthouseBeaconLight",
        [lh_pos[0], lh_pos[1] + 9.8, lh_pos[2]],
        [1.0, 0.82, 0.46],
        38.0,
        45.0,
        false,
        "beacon",
    );

    // 5. Harbor Pier + Submerged Pilings anchored cleanly into terrain heightfield
    let pier_center = [
        pier_anchor[0] + dir_out.x * 3.0,
        0.78,
        pier_anchor[2] + dir_out.z * 3.0,
    ];
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "HarborPierDeck".into(),
            tags: vec!["static".into(), "pier".into(), "wood".into()],
            transform: Transform {
                pos: pier_center,
                rot_deg: [0.0, yaw_bay, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [1.35, 0.14, 4.6],
                    radius: 0.04,
                },
                op: CsgOp::Union,
                res_override: Some(0.10),
                ..Default::default()
            }),
            material: Some(mat_solid([142, 98, 62], [108, 72, 46], 0.78, 0.0, 0)),
            ..Default::default()
        },
    );
    let side = Vec3::new(-dir_out.z, 0.0, dir_out.x);
    for (idx, along) in [-3.4f32, 0.0, 3.4].iter().enumerate() {
        for (s_idx, s_sign) in [-1.05f32, 1.05].iter().enumerate() {
            let px = pier_center[0] + dir_out.x * *along + side.x * *s_sign;
            let pz = pier_center[2] + dir_out.z * *along + side.z * *s_sign;
            let bed_y = grid.sample_height(px, pz).min(-0.6) - 0.35;
            let top_y = 1.25;
            let half_h = ((top_y - bed_y) * 0.5).max(0.6);
            spawn_sample(
                &mut world,
                SampleBlueprint {
                    name: format!("PierPiling_{idx}_{s_idx}"),
                    tags: vec!["static".into(), "pier".into(), "ground".into()],
                    transform: Transform {
                        pos: [px, (top_y + bed_y) * 0.5, pz],
                        ..Default::default()
                    },
                    sdf: Some(ProceduralSdfComp {
                        shape: SdfShape::Cylinder {
                            radius: 0.16,
                            half_height: half_h,
                        },
                        op: CsgOp::Union,
                        res_override: Some(0.08),
                        ..Default::default()
                    }),
                    material: Some(mat_solid([92, 66, 48], [68, 48, 36], 0.85, 0.0, 0)),
                    ..Default::default()
                },
            );
        }
    }
    spawn_point_light(
        &mut world,
        "PierLanternLight",
        [
            pier_center[0] + dir_out.x * 4.0,
            1.65,
            pier_center[2] + dir_out.z * 4.0,
        ],
        [1.0, 0.74, 0.38],
        6.5,
        12.0,
        false,
        "lantern",
    );

    // 6. Coastal Palm & Pine Trees + Layered Shore Rocks snapped to terrain height
    let island_spots: [([f32; 2], CanopyStyle, f32); 6] = [
        ([lh_pos[0] - 6.8, lh_pos[2] - 5.2], CanopyStyle::PalmFronds, 5.2),
        ([lh_pos[0] + 5.8, lh_pos[2] - 6.5], CanopyStyle::PalmFronds, 4.6),
        ([18.0, 12.0], CanopyStyle::ConiferTiers, 6.2),
        ([12.0, 22.0], CanopyStyle::ConiferTiers, 5.8),
        ([24.0, 6.0], CanopyStyle::BillowCloud, 4.9),
        ([8.0, -8.0], CanopyStyle::ConiferTiers, 6.5),
    ];
    for (i, (xz, style, h)) in island_spots.iter().enumerate() {
        let th = grid.sample_height(xz[0], xz[1]);
        if th > 0.35 {
            spawn_tree(
                &mut world,
                &format!("CoastTree_{i}"),
                [xz[0], th - 0.1, xz[1]],
                *style,
                *h,
                1.65,
                200 + i as u32 * 13,
                [48, 128, 66],
                [98, 168, 84],
                12.0,
            );
        }
    }
    for (i, (ox, oz, sz)) in [
        (lh_pos[0] + 5.5, lh_pos[2] + 3.5, [2.6, 1.5, 2.2]),
        (pier_anchor[0] - side.x * 4.5, pier_anchor[2] - side.z * 4.5, [2.4, 1.4, 2.1]),
        (pier_anchor[0] + side.x * 5.2, pier_anchor[2] + side.z * 5.2, [3.1, 1.7, 2.5]),
    ]
    .iter()
    .enumerate()
    {
        let rh = grid.sample_height(*ox, *oz);
        spawn_rock(
            &mut world,
            &format!("ShoreBoulder_{i}"),
            [*ox, rh + sz[1] * 0.10, *oz],
            (i as f32) * 52.0,
            *sz,
            GeoFormKind::LayeredRock,
            310 + i as u32 * 17,
            [116, 112, 106],
            [162, 152, 134],
        );
    }

    // 7. Luau-Scripted Buoyant Patrol Boat cruising the bay & emitting Kelvin Wave Particle wakes
    let start_angle = 0.45f32;
    let rx = 68.0f32;
    let rz = 60.0f32;
    let boat_x = rx * start_angle.cos();
    let boat_z = rz * start_angle.sin();
    let dir_x = -rx * start_angle.sin();
    let dir_z = rz * start_angle.cos();
    let boat_yaw = dir_x.atan2(dir_z).to_degrees();

    let boat_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "PatrolBoat".into(),
            tags: vec!["dynamic".into(), "boat".into(), "buoyant".into()],
            transform: Transform {
                pos: [boat_x, 0.12, boat_z],
                rot_deg: [0.0, boat_yaw, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [1.05, 0.45, 2.35],
                    radius: 0.22,
                },
                op: CsgOp::Union,
                res_override: Some(0.11),
                ..Default::default()
            }),
            material: Some(mat_solid([154, 92, 54], [116, 68, 42], 0.62, 0.08, 0)),
            buoyancy: Some(BuoyancyComp {
                enabled: true,
                mass: 220.0,
                linear_drag: 2.0,
                angular_drag: 3.0,
                flow_coupling: 0.45,
                emit_wake_particles: true,
                probes: vec![
                    BuoyancyProbe { local_offset: [-0.85, -0.15, -1.85], radius: 0.55, lift_factor: 1.75 },
                    BuoyancyProbe { local_offset: [0.85, -0.15, -1.85], radius: 0.55, lift_factor: 1.75 },
                    BuoyancyProbe { local_offset: [-0.85, -0.15, 1.85], radius: 0.55, lift_factor: 1.75 },
                    BuoyancyProbe { local_offset: [0.85, -0.15, 1.85], radius: 0.55, lift_factor: 1.75 },
                ],
                velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
            }),
            script: Some(ScriptComp {
                enabled: true,
                script_path: "scripts/behaviors/water_coast_patrol.luau".to_string(),
                params: [
                    ("center_x".to_string(), ScriptValue::Number(0.0)),
                    ("center_z".to_string(), ScriptValue::Number(0.0)),
                    ("radius_x".to_string(), ScriptValue::Number(rx as f64)),
                    ("radius_z".to_string(), ScriptValue::Number(rz as f64)),
                    ("angular_speed".to_string(), ScriptValue::Number(0.13)),
                    ("start_angle".to_string(), ScriptValue::Number(start_angle as f64)),
                ]
                .into_iter()
                .collect(),
            }),
            ..Default::default()
        },
    );
    // Boat wheelhouse cabin & bow lantern as children of PatrolBoat
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "PatrolBoatCabin".into(),
            tags: vec!["boat".into()],
            parent: Some(boat_id),
            transform: Transform {
                pos: [0.0, 0.78, -0.35],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.68, 0.55, 0.85],
                    radius: 0.08,
                },
                op: CsgOp::Union,
                res_override: Some(0.10),
                ..Default::default()
            }),
            material: Some(mat_solid([232, 228, 218], [52, 86, 134], 0.52, 0.05, 0)),
            ..Default::default()
        },
    );

    // Floating Wooden Harbor Raft / Crate near pier
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "BuoyantRaft".into(),
            tags: vec!["dynamic".into(), "buoyant".into()],
            transform: Transform {
                pos: [
                    pier_center[0] + side.x * 5.0 + dir_out.x * 4.5,
                    0.1,
                    pier_center[2] + side.z * 5.0 + dir_out.z * 4.5,
                ],
                rot_deg: [0.0, yaw_bay + 24.0, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [1.1, 0.22, 1.6],
                    radius: 0.06,
                },
                op: CsgOp::Union,
                res_override: Some(0.10),
                ..Default::default()
            }),
            material: Some(mat_solid([168, 118, 74], [134, 88, 52], 0.76, 0.0, 0)),
            buoyancy: Some(BuoyancyComp::default()),
            ..Default::default()
        },
    );

    // 8. Coastal VFX Sea Spray + Ambient Ocean Audio
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ShoreBreakerSpray".into(),
            tags: vec!["vfx".into(), "spray".into()],
            transform: Transform {
                pos: [pier_anchor[0], 0.35, pier_anchor[2]],
                ..Default::default()
            },
            vfx_emitter: Some(VfxEmitterComp {
                recipe_uri: "water_splash".into(),
                auto_play: true,
                preview_in_edit: true,
                scale: 1.4,
                ..VfxEmitterComp::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "OceanSurfAudio".into(),
            tags: vec!["audio".into(), "ambient".into()],
            transform: Transform {
                pos: [pier_center[0], 1.2, pier_center[2]],
                ..Default::default()
            },
            audio_source: Some(AudioSourceComp {
                enabled: true,
                is_3d: true,
                stream: AudioStreamSource::Procedural { preset: SynthPreset::AmbientWindLoop },
                bus: "Ambient".into(),
                volume_db: -6.0,
                looping: true,
                play_on_start: true,
                ..AudioSourceComp::default()
            }),
            ..Default::default()
        },
    );

    // 9. Golden Afternoon Sun + Maritime Sky + 3 Showcase Cameras
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SunLight".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [0.0, 24.0, 0.0],
                rot_deg: [-28.0, -52.0, 0.0],
                ..Default::default()
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.90, 0.72],
                intensity: 2.55,
                ambient: 0.24,
                enabled: true,
                cast_shadows: true,
                ..DirectionalLightComp::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MaritimeSky".into(),
            tags: vec!["light".into(), "sky".into()],
            transform: Transform {
                pos: [0.0, 18.0, 0.0],
                ..Default::default()
            },
            sky_light: Some(SkyLightComp {
                mode: SkyLightMode::ProceduralAtmosphere,
                zenith_color: [0.18, 0.42, 0.86],
                horizon_color: [0.68, 0.82, 0.96],
                ground_color: [0.08, 0.22, 0.30],
                intensity: 1.35,
                enabled: true,
            }),
            ..Default::default()
        },
    );

    // Frame MainCamera out over the open ocean bay looking back at PatrolBoat, Pier, Lighthouse & Island!
    let main_eye = [
        pier_center[0] + dir_out.x * 26.0 + side.x * 13.0,
        10.2,
        pier_center[2] + dir_out.z * 26.0 + side.z * 13.0,
    ];
    let main_target = [
        (lh_pos[0] + pier_center[0]) * 0.5,
        2.6,
        (lh_pos[2] + pier_center[2]) * 0.5,
    ];
    spawn_camera(
        &mut world,
        "MainCamera",
        main_eye,
        main_target,
        44.0,
        600.0,
        true,
    );
    spawn_camera(
        &mut world,
        "Cam_HarborPier",
        [
            pier_center[0] + dir_out.x * 16.0 + side.x * 9.0,
            4.8,
            pier_center[2] + dir_out.z * 16.0 + side.z * 9.0,
        ],
        [lh_pos[0], 3.2, lh_pos[2]],
        44.0,
        400.0,
        false,
    );
    spawn_camera(
        &mut world,
        "Cam_UnderwaterSplit",
        [
            pier_center[0] + dir_out.x * 11.0,
            0.03,
            pier_center[2] + dir_out.z * 11.0,
        ],
        [pier_center[0], 0.2, pier_center[2]],
        48.0,
        300.0,
        false,
    );

    world
}

/// Showcase 2 (`water_river_waterfall`):
/// Spline3D Alpine FlowMap River + 4-Stage Parabolic Waterfall + Recessed Glowing Crystal/Campfire Cave
/// refracting through the falling curtain + Plunge Pool Wave Particles + Wading Hero + Volumetric Mist.
pub fn preset_water_river_waterfall() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Water Showcase 2: Spline3D River, Waterfall & Glowing Cave Refraction".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.34, 0.58, 0.82],
    });

    // 1. Gorge Terrain with Upper Plateau + Plunge Basin
    let mut canyon_tc = TerrainComp::new(TerrainGenConfig {
        seed: 7171,
        grid_x: 128,
        grid_z: 128,
        cell_size: 0.35,
        chunk_size: 32,
        amplitude: 5.5,
        frequency: 0.08,
        octaves: 4,
        ridge_weight: 0.35,
        terrace_steps: Some(6),
        island_falloff: 0.0,
        erosion_iterations: 4,
        water_level: Some(-0.6),
        contour_enabled: false,
        cliff_fill_enabled: true,
        scatter_enabled: false,
        render_mode: TerrainRenderMode::StaticBakedSplats,
        water_mode: TerrainWaterMode::ExternalWaterSystem,
        ..TerrainGenConfig::default()
    });
    canyon_tc.splines = vec![TerrainSpline {
        name: "GorgeBasinChannel".into(),
        kind: TerrainSplineKind::River,
        points_xz: vec![[0.0, -14.0], [0.0, -4.0], [0.0, 5.0], [1.5, 16.0]],
        spline3d: None,
        width: 4.5,
        falloff: 3.2,
        depth: 3.8,
        biome_id: 5,
        flow_speed: 2.8,
    }];
    let grid = engine_terrain::generate_heightfield(&canyon_tc.config, &canyon_tc.biomes);

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WaterfallCanyonTerrain".into(),
            tags: vec!["terrain".into(), "canyon".into()],
            terrain: Some(canyon_tc),
            ..Default::default()
        },
    );

    // 2. Sculpted Basalt Cliff Buttresses & Cave Overhang behind the Waterfall Curtain (`z = -5.6 .. -1.0`)
    spawn_rock(
        &mut world,
        "CliffButtress_West",
        [-5.8, -2.2, -1.6],
        18.0,
        [4.8, 8.8, 4.6],
        GeoFormKind::BasaltColumns,
        501,
        [94, 96, 102],
        [136, 134, 128],
    );
    spawn_rock(
        &mut world,
        "CliffButtress_East",
        [5.8, -2.2, -1.6],
        -22.0,
        [4.8, 8.8, 4.6],
        GeoFormKind::BasaltColumns,
        502,
        [90, 92, 98],
        [132, 130, 124],
    );
    spawn_rock(
        &mut world,
        "CaveBackWall",
        [0.0, -2.2, -6.5],
        0.0,
        [6.6, 8.6, 2.4],
        GeoFormKind::LayeredRock,
        503,
        [72, 74, 82],
        [108, 104, 102],
    );
    // Upper stone spillway lip slab overhanging the hollow cave (y = 6.5, front edge at z = -1.3)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WaterfallLipOverhang".into(),
            tags: vec!["static".into(), "cliff".into()],
            transform: Transform {
                pos: [0.0, 6.25, -3.2],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [4.2, 0.52, 2.1],
                    radius: 0.14,
                },
                op: CsgOp::Union,
                res_override: Some(0.11),
                ..Default::default()
            }),
            material: Some(mat_solid([96, 98, 104], [74, 88, 72], 0.88, 0.0, 0)),
            ..Default::default()
        },
    );
    // Dry cave stone ledge grounded into canyon bedrock behind curtain (`top = +0.45`, `z = -4.6 .. -2.2`)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CaveGrottoLedge".into(),
            tags: vec!["static".into(), "cave".into()],
            transform: Transform {
                pos: [0.0, -1.05, -3.4],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [2.6, 1.50, 1.2],
                    radius: 0.15,
                },
                op: CsgOp::Union,
                res_override: Some(0.10),
                ..Default::default()
            }),
            material: Some(mat_solid([76, 78, 86], [58, 62, 72], 0.85, 0.0, 0)),
            ..Default::default()
        },
    );

    // 3. Recessed Glowing Crystal Clusters & Campfire inside the Cave behind the Waterfall!
    for (idx, pos, primary, sec) in [
        (0, [-1.7, 0.45, -3.1], [48, 210, 255], [190, 248, 255]),
        (1, [1.7, 0.45, -3.1], [130, 110, 255], [220, 210, 255]),
        (2, [0.0, 0.45, -3.7], [58, 224, 218], [200, 255, 245]),
    ] {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("CaveCrystalCluster_{idx}"),
                tags: vec!["cave".into(), "crystal".into(), "emissive".into()],
                transform: Transform {
                    pos,
                    rot_deg: [0.0, idx as f32 * 40.0, 0.0],
                    ..Default::default()
                },
                geo_form: Some(GeoFormComp {
                    kind: GeoFormKind::CrystalCluster,
                    seed: 800 + idx as u32,
                    size: [1.1, 1.5, 1.1],
                    primary_color: primary,
                    secondary_color: sec,
                    splat_res: 0.075,
                    ..GeoFormComp::default()
                }),
                material: Some(PixelMaterialComp {
                    emissive_color: [
                        primary[0] as f32 / 255.0,
                        primary[1] as f32 / 255.0,
                        primary[2] as f32 / 255.0,
                    ],
                    emissive_intensity: 1.85,
                    ..mat_solid(primary, sec, 0.18, 0.2, 0)
                }),
                ..Default::default()
            },
        );
    }
    spawn_point_light(
        &mut world,
        "CaveCrystalGlowLight",
        [-0.4, 2.1, -2.4],
        [0.24, 0.84, 1.0],
        18.0,
        11.0,
        false,
        "cave_crystal",
    );
    spawn_point_light(
        &mut world,
        "CaveCampfireLight",
        [0.5, 1.35, -2.0],
        [1.0, 0.56, 0.18],
        22.0,
        12.0,
        true,
        "campfire",
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CaveCampfireEmbers".into(),
            tags: vec!["vfx".into(), "cave".into()],
            transform: Transform {
                pos: [0.5, 0.72, -2.0],
                ..Default::default()
            },
            vfx_emitter: Some(VfxEmitterComp {
                recipe_uri: "fire_ember".into(),
                auto_play: true,
                preview_in_edit: true,
                scale: 1.2,
                ..VfxEmitterComp::default()
            }),
            environment_field: Some(EnvironmentFieldComp {
                config: EnvironmentFieldConfig {
                    grid_x: 32,
                    grid_z: 32,
                    cell_size: 0.75,
                    ..EnvironmentFieldConfig::default()
                },
                ..EnvironmentFieldComp::default()
            }),
            ..Default::default()
        },
    );

    // 4. Upper Sloping Spline3D FlowMap River feeding the Waterfall Brink
    let river_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: false,
        resolution_per_seg: 16,
        points: vec![
            ControlPoint::at([-6.0, 7.85, -18.0]).with_width(4.4),
            ControlPoint::at([-2.4, 7.35, -12.0]).with_width(4.0),
            ControlPoint::at([-0.4, 6.95, -6.5]).with_width(3.8),
            ControlPoint::at([0.0, 6.80, -1.4]).with_width(4.2),
        ],
        ..Spline3D::default()
    };
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "UpperSplineRiver".into(),
            tags: vec!["water".into(), "river".into()],
            water_body: Some(WaterBodyComp::river(river_spline, 4.0, 3.2)),
            ..Default::default()
        },
    );

    // 5. Continuous MLS-MPM Waterfall Stream (`WaterfallParams` -> `MpmSolver` MAT_FLUID)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "GrandWaterfall".into(),
            tags: vec!["water".into(), "waterfall".into()],
            transform: Transform {
                pos: [0.0, 6.88, -1.02],
                ..Default::default()
            },
            water_body: Some(WaterBodyComp {
                enable_splat_spray: true,
                terrain_sync: true,
                mpm_fluid_budget: 3_600,
                mpm_recycle_basin_y: Some(-0.25),
                ..WaterBodyComp::waterfall(WaterfallParams {
                    width: 4.2,
                    drop_height: 6.90,
                    initial_speed: 2.05,
                    gravity: 9.81,
                    foam_intensity: 1.25,
                    mist_rate: 1.35,
                    rainbow_strength: 0.45,
                    plunge_splash_strength: 1.35,
                })
            }),
            ..Default::default()
        },
    );

    // 6. Plunge Pool Basin (`Lake` Splat Surface) + Refracting Cave Light
    let mut pool_wb = WaterBodyComp::lake([28.0, 24.0], WaterMaterialPreset::AlpineRiver);
    pool_wb.splat_density = 1.25;
    pool_wb.material.scatter_rgb = [0.006, 0.18, 0.30];
    pool_wb.material.absorption_rgb = [0.85, 0.24, 0.08];
    pool_wb.material.roughness = 0.14;
    pool_wb.ocean_spectrum.wave_scale = 0.45;
    pool_wb.terrain_sync = true;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "PlungePoolBasin".into(),
            tags: vec!["water".into(), "lake".into(), "pool".into()],
            transform: Transform {
                pos: [0.0, 0.0, 8.0],
                ..Default::default()
            },
            water_body: Some(pool_wb),
            ..Default::default()
        },
    );

    // 7. Drifting River Log (`BuoyancyComp`) + Plunge Mist VFX + Boulders + Pines + Audio
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DriftingRiverLog".into(),
            tags: vec!["dynamic".into(), "buoyant".into()],
            transform: Transform {
                pos: [-2.8, 0.02, 6.2],
                rot_deg: [90.0, 32.0, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.34,
                    half_height: 1.65,
                },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(mat_solid([126, 84, 52], [96, 64, 38], 0.84, 0.0, 0)),
            buoyancy: Some(BuoyancyComp::default()),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "PlungeSplashMist".into(),
            tags: vec!["vfx".into(), "waterfall".into()],
            transform: Transform {
                pos: [0.0, 0.25, 1.35],
                ..Default::default()
            },
            vfx_emitter: Some(VfxEmitterComp {
                recipe_uri: "water_splash".into(),
                auto_play: true,
                preview_in_edit: true,
                scale: 1.6,
                ..VfxEmitterComp::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WaterfallRoarAudio".into(),
            tags: vec!["audio".into(), "ambient".into()],
            transform: Transform {
                pos: [0.0, 2.0, 1.2],
                ..Default::default()
            },
            audio_source: Some(AudioSourceComp {
                enabled: true,
                is_3d: true,
                stream: AudioStreamSource::Procedural { preset: SynthPreset::AmbientFountainLoop },
                bus: "Ambient".into(),
                volume_db: -4.0,
                looping: true,
                play_on_start: true,
                ..AudioSourceComp::default()
            }),
            ..Default::default()
        },
    );

    // Canyon Wind + Bank Pines & Boulders
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "AlpineGorgeWind".into(),
            tags: vec!["wind".into()],
            wind_field: Some(WindFieldComp {
                enabled: true,
                global_direction: [0.25, 0.12, 0.96],
                global_speed: 4.5,
                gust_strength: 1.8,
                show_wind_streaks: false,
                ..WindFieldComp::default()
            }),
            ..Default::default()
        },
    );
    for (i, (px, pz, s)) in [
        (-9.8, 3.8, 5.8),
        (-10.4, 9.8, 6.4),
        (9.6, 4.4, 5.4),
        (10.8, 11.0, 6.2),
        (-9.2, -7.8, 5.6),
        (9.4, -6.5, 5.2),
    ]
    .iter()
    .enumerate()
    {
        let h = grid.sample_height(*px, *pz);
        spawn_tree(
            &mut world,
            &format!("GorgePine_{i}"),
            [*px, h - 0.1, *pz],
            CanopyStyle::ConiferTiers,
            *s,
            1.45,
            620 + i as u32 * 11,
            [38, 108, 58],
            [78, 152, 86],
            14.0,
        );
    }
    for (i, (rx, rz, sz)) in [
        (-4.6, 4.8, [2.1, 1.3, 1.9]),
        (5.1, 6.0, [2.3, 1.4, 2.0]),
        (-6.2, 11.4, [1.8, 1.1, 1.7]),
    ]
    .iter()
    .enumerate()
    {
        let h = grid.sample_height(*rx, *rz);
        spawn_rock(
            &mut world,
            &format!("BankBoulder_{i}"),
            [*rx, h + sz[1] * 0.25, *rz],
            i as f32 * 64.0,
            *sz,
            GeoFormKind::Boulder,
            710 + i as u32 * 13,
            [102, 104, 106],
            [138, 134, 122],
        );
    }

    // 8. Lighting & 3 Cameras (3/4 Hero, Frontal Cave-Refraction, Upper River Brink)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SunLight".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [0.0, 22.0, 0.0],
                rot_deg: [-38.0, -46.0, 0.0],
                ..Default::default()
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.93, 0.80],
                intensity: 2.35,
                ambient: 0.22,
                enabled: true,
                cast_shadows: true,
                ..DirectionalLightComp::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "AlpineSky".into(),
            tags: vec!["light".into(), "sky".into()],
            transform: Transform {
                pos: [0.0, 16.0, 0.0],
                ..Default::default()
            },
            sky_light: Some(SkyLightComp {
                mode: SkyLightMode::ProceduralAtmosphere,
                zenith_color: [0.16, 0.40, 0.84],
                horizon_color: [0.66, 0.84, 0.96],
                ground_color: [0.10, 0.18, 0.14],
                intensity: 1.25,
                enabled: true,
            }),
            ..Default::default()
        },
    );

    spawn_camera(
        &mut world,
        "MainCamera",
        [9.2, 5.4, 16.5],
        [0.0, 2.8, 1.8],
        42.0,
        220.0,
        true,
    );
    spawn_camera(
        &mut world,
        "Cam_CaveFrontal",
        [1.4, 1.85, 9.0],
        [0.0, 2.2, -1.4],
        42.0,
        160.0,
        false,
    );
    spawn_camera(
        &mut world,
        "Cam_UpperLip",
        [-7.5, 11.4, -12.0],
        [0.0, 6.2, -1.2],
        45.0,
        200.0,
        false,
    );

    world
}

/// Showcase 3 (`water_night_canal`):
/// Nocturnal Venetian / Pixel-Noir Canal Quarter featuring Arched Stone Bridge, Quayside Walls,
/// Visible LTC Area Lights (`RectLightComp`), Amber Point Lanterns, Gliding Gondola & Hi-Z SSR Mirror Reflections.
pub fn preset_water_night_canal() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Water Showcase 3: Night Urban Canal & Multi-Light SSR".to_string(),
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.04, 0.06, 0.14],
    });

    // 1. Recessed Cobblestone Canal Bed (y = -2.1) + Left/Right Quaysides (`|x| >= 5.6`, top at `y = +0.55`)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CanalCobbleBed".into(),
            tags: vec!["static".into(), "canal".into(), "floor".into()],
            transform: Transform {
                pos: [0.0, -2.15, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [6.8, 0.35, 25.0],
                    radius: 0.08,
                },
                op: CsgOp::Union,
                res_override: Some(0.14),
                ..Default::default()
            }),
            material: Some(mat_solid([46, 52, 62], [36, 40, 50], 0.82, 0.0, 0)),
            ..Default::default()
        },
    );

    for (side_name, sx) in [("West", -8.8f32), ("East", 8.8f32)] {
        // Vertical wet seawall face right at `|x| = 5.6` from `y = -2.2 .. +0.62`
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("CanalSeawall_{side_name}"),
                tags: vec!["static".into(), "canal".into(), "stone".into(), "floor".into()],
                transform: Transform {
                    pos: [sx, -0.80, 0.0],
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::RoundBox {
                        half_extents: [3.2, 1.42, 24.0],
                        radius: 0.06,
                    },
                    op: CsgOp::Union,
                    res_override: Some(0.24),
                    ..Default::default()
                }),
                material: Some(mat_solid([96, 98, 108], [72, 74, 86], 0.72, 0.02, 0)),
                ..Default::default()
            },
        );
    }

    // 2. Night Canal Water (`WaterBodyComp`, `WaterMaterialPreset::NightCanal` + Track A ClearCoat SSR + LTC)
    let mut canal_wb = WaterBodyComp::lake([11.2, 46.0], WaterMaterialPreset::NightCanal);
    canal_wb.splat_density = 1.25;
    canal_wb.material.scatter_rgb = [0.03, 0.14, 0.24];
    canal_wb.material.absorption_rgb = [0.65, 0.42, 0.28];
    canal_wb.ocean_spectrum.wave_scale = 0.28;
    canal_wb.ocean_spectrum.choppiness = 0.65;
    canal_wb.ocean_spectrum.wind_speed = 4.5;
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "NightCanalWater".into(),
            tags: vec!["water".into(), "canal".into(), "night".into()],
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            water_body: Some(canal_wb),
            ..Default::default()
        },
    );

    // 3. Arched Stone Canal Bridge spanning `x = -6.2..+6.2` flush on seawalls (`y = 0.62`)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CanalBridgeArch".into(),
            tags: vec!["static".into(), "bridge".into(), "architecture".into()],
            transform: Transform {
                pos: [0.0, 0.62, -4.5],
                rot_deg: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            arch_build: Some(ArchBuildComp {
                kind: ArchKind::Arch,
                width: 12.4,
                height: 3.3,
                depth: 3.0,
                segments: 14,
                thickness: 0.56,
                relief_depth: 0.06,
                primary_color: [168, 156, 138],
                trim_color: [118, 110, 98],
                seed: 901,
                splat_res: 0.11,
            }),
            ..Default::default()
        },
    );

    // 4. Quayside Historic Buildings seated cleanly at `y = +0.62` (`pos.y = 0.62 + half_ext[1]`)
    let building_specs: [(&str, [f32; 3], [f32; 3], [u8; 3], [u8; 3]); 6] = [
        ("QuayHouse_W1", [-10.2, 3.82, -11.0], [2.2, 3.2, 4.2], [116, 98, 92], [86, 72, 68]),
        ("QuayHouse_W2", [-10.0, 4.42, -1.5], [2.1, 3.8, 4.0], [104, 110, 124], [76, 82, 94]),
        ("QuayHouse_W3", [-10.2, 3.52, 8.5], [2.2, 2.9, 4.2], [134, 102, 84], [98, 76, 62]),
        ("QuayHouse_E1", [10.2, 4.02, -10.5], [2.2, 3.4, 4.2], [108, 102, 118], [80, 74, 88]),
        ("QuayHouse_E2", [10.0, 4.72, -0.8], [2.1, 4.1, 4.1], [128, 116, 104], [96, 86, 78]),
        ("QuayHouse_E3", [10.2, 3.42, 9.0], [2.2, 2.8, 4.2], [96, 114, 122], [68, 84, 92]),
    ];
    for (bname, pos, half_ext, col, alt) in building_specs {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: bname.into(),
                tags: vec!["static".into(), "building".into()],
                transform: Transform { pos, ..Default::default() },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: half_ext, radius: 0.06 },
                    op: CsgOp::Union,
                    res_override: Some(0.14),
                    ..Default::default()
                }),
                material: Some(mat_solid(col, alt, 0.78, 0.02, 0)),
                ..Default::default()
            },
        );
    }

    // Visible LTC Area Lights mounted along left & right canal storefronts for long colorful water specular ribbons!
    let ltc_panels: [(&str, [f32; 3], [f32; 3], [f32; 3], f32, [f32; 2]); 4] = [
        ("NeonSign_WestCyan", [-7.7, 2.8, 1.5], [0.0, 90.0, 0.0], [0.18, 0.92, 1.0], 13.5, [2.2, 0.75]),
        ("TavernWindow_WestGold", [-7.7, 2.1, 8.2], [0.0, 90.0, 0.0], [1.0, 0.66, 0.24], 11.5, [1.8, 1.35]),
        ("NeonSign_EastMagenta", [7.7, 2.9, -1.2], [0.0, -90.0, 0.0], [1.0, 0.24, 0.68], 13.5, [2.2, 0.75]),
        ("TavernWindow_EastWarm", [7.7, 2.05, 8.8], [0.0, -90.0, 0.0], [1.0, 0.72, 0.34], 11.2, [1.8, 1.35]),
    ];
    for (lname, pos, rot, color, intensity, dims) in ltc_panels {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: lname.into(),
                tags: vec!["light".into(), "rect".into(), "neon".into()],
                transform: Transform {
                    pos,
                    rot_deg: rot,
                    ..Default::default()
                },
                rect_light: Some(RectLightComp {
                    shape: AreaLightShape::Rect,
                    color,
                    intensity,
                    radius: 18.0,
                    width: dims[0],
                    height: dims[1],
                    enabled: true,
                    visible_to_camera: true,
                    shadow_mode: AreaLightShadowMode::None,
                    ..RectLightComp::default()
                }),
                ..Default::default()
            },
        );
    }

    // Distant canal-end facade & glowing LTC neon sign visible through the arch bridge!
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "FarCanalFacade".into(),
            tags: vec!["static".into(), "building".into(), "ground".into()],
            transform: Transform {
                pos: [0.0, 2.2, -23.5],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox { half_extents: [5.4, 4.4, 1.4], radius: 0.08 },
                op: CsgOp::Union,
                res_override: Some(0.18),
                ..Default::default()
            }),
            material: Some(mat_solid([82, 88, 108], [62, 66, 84], 0.78, 0.02, 0)),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "NeonSign_FarBridge".into(),
            tags: vec!["light".into(), "rect".into(), "neon".into()],
            transform: Transform {
                pos: [0.0, 2.6, -21.9],
                rot_deg: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            rect_light: Some(RectLightComp {
                shape: AreaLightShape::Rect,
                color: [0.22, 0.94, 1.0],
                intensity: 14.0,
                radius: 30.0,
                width: 3.4,
                height: 1.0,
                enabled: true,
                visible_to_camera: true,
                shadow_mode: AreaLightShadowMode::None,
                ..RectLightComp::default()
            }),
            ..Default::default()
        },
    );

    // 6 Warm Amber Quayside & Bridge Point Lanterns
    for (i, pos) in [
        [-5.8, 2.35, 11.5],
        [-5.8, 2.35, 3.8],
        [-5.8, 2.35, -8.5],
        [5.8, 2.35, 11.5],
        [5.8, 2.35, 3.8],
        [5.8, 2.35, -8.5],
    ]
    .iter()
    .enumerate()
    {
        spawn_point_light(
            &mut world,
            &format!("CanalLanternLight_{i}"),
            *pos,
            [1.0, 0.68, 0.30],
            14.0,
            16.0,
            i == 1 || i == 4,
            "lantern",
        );
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("LanternPost_{i}"),
                tags: vec!["static".into(), "lantern".into()],
                transform: Transform {
                    pos: [pos[0], 1.52, pos[2]],
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Cylinder { radius: 0.08, half_height: 0.90 },
                    op: CsgOp::Union,
                    res_override: Some(0.08),
                    ..Default::default()
                }),
                material: Some(mat_solid([38, 42, 52], [26, 30, 38], 0.45, 0.65, 0)),
                ..Default::default()
            },
        );
    }

    // 5. Buoyant Canal Gondola + Overhanging Weeping Willows
    let gondola_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CanalGondola".into(),
            tags: vec!["dynamic".into(), "boat".into(), "buoyant".into()],
            transform: Transform {
                pos: [1.35, 0.10, 4.6],
                rot_deg: [0.0, -12.0, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.68, 0.28, 2.45],
                    radius: 0.16,
                },
                op: CsgOp::Union,
                res_override: Some(0.09),
                ..Default::default()
            }),
            material: Some(mat_solid([136, 72, 46], [198, 72, 54], 0.42, 0.10, 0)),
            buoyancy: Some(BuoyancyComp::default()),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "GondolaBowLantern".into(),
            tags: vec!["light".into(), "lantern".into()],
            parent: Some(gondola_id),
            transform: Transform {
                pos: [0.0, 0.72, -2.0],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [1.0, 0.72, 0.34],
                intensity: 8.5,
                radius: 10.0,
                cast_shadows: false,
                enabled: true,
                ..PointLightComp::default()
            }),
            ..Default::default()
        },
    );

    spawn_tree(
        &mut world,
        "CanalWillow_West",
        [-6.3, 0.62, 3.6],
        CanopyStyle::WeepingWillow,
        4.8,
        1.45,
        911,
        [34, 86, 58],
        [62, 118, 82],
        10.0,
    );
    spawn_tree(
        &mut world,
        "CanalWillow_East",
        [6.3, 0.62, -8.0],
        CanopyStyle::WeepingWillow,
        5.0,
        1.55,
        912,
        [32, 82, 56],
        [58, 112, 78],
        10.0,
    );

    // 6. Cool Indigo Moonlight & Sky + 3 Cameras
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MoonLight".into(),
            tags: vec!["light".into(), "moon".into()],
            transform: Transform {
                pos: [0.0, 22.0, 0.0],
                rot_deg: [-24.0, 135.0, 0.0],
                ..Default::default()
            },
            directional_light: Some(DirectionalLightComp {
                color: [0.46, 0.62, 0.98],
                intensity: 0.45,
                ambient: 0.12,
                enabled: true,
                cast_shadows: true,
                ..DirectionalLightComp::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "NightCanalSky".into(),
            tags: vec!["light".into(), "sky".into()],
            transform: Transform {
                pos: [0.0, 16.0, 0.0],
                ..Default::default()
            },
            sky_light: Some(SkyLightComp {
                mode: SkyLightMode::ProceduralAtmosphere,
                zenith_color: [0.03, 0.05, 0.14],
                horizon_color: [0.10, 0.15, 0.30],
                ground_color: [0.04, 0.05, 0.09],
                intensity: 0.80,
                enabled: true,
            }),
            ..Default::default()
        },
    );

    spawn_camera(
        &mut world,
        "MainCamera",
        [1.8, 2.35, 16.0],
        [0.0, 1.35, -3.5],
        44.0,
        180.0,
        true,
    );
    spawn_camera(
        &mut world,
        "Cam_BridgeTop",
        [9.5, 8.8, 13.0],
        [0.0, 1.0, -1.5],
        45.0,
        180.0,
        false,
    );
    spawn_camera(
        &mut world,
        "Cam_GondolaLevel",
        [-1.8, 0.85, 11.0],
        [0.5, 1.2, -2.5],
        44.0,
        160.0,
        false,
    );

    world
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::scene_doc::SceneDoc;
    use std::path::PathBuf;

    fn export_one(name: &str, world: &GameWorld) {
        let doc = SceneDoc::from_world_with_settings(
            world,
            water_showcase_render_settings(name),
            water_showcase_editor_camera(name),
        );
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scenes")
            .join(format!("{name}.ron"));
        doc.save_ron(&root)
            .unwrap_or_else(|e| panic!("failed to save {}: {e}", root.display()));
    }

    #[test]
    fn water_presets_compile_and_roundtrip() {
        for (name, world) in [
            ("water_ocean_coast", preset_water_ocean_coast()),
            ("water_river_waterfall", preset_water_river_waterfall()),
            ("water_night_canal", preset_water_night_canal()),
        ] {
            let doc = SceneDoc::from_world_with_settings(
                &world,
                water_showcase_render_settings(name),
                water_showcase_editor_camera(name),
            );
            assert!(
                !doc.entities.is_empty(),
                "{name} must spawn entities"
            );
            assert_eq!(
                doc.render_settings.as_ref().map(|s| s.pipeline_mode),
                Some(StylizationPipelineMode::StylizedHdrToPixel),
                "{name} must default to StylizedHdrToPixel"
            );
            let round = doc.to_world();
            assert_eq!(
                round.entity_count(),
                world.entity_count(),
                "{name} roundtrip must preserve entity count"
            );
        }
    }

    #[test]
    #[ignore = "Generates scenes/water_*.ron files on demand"]
    fn export_water_showcase_scenes() {
        export_one("water_ocean_coast", &preset_water_ocean_coast());
        export_one("water_river_waterfall", &preset_water_river_waterfall());
        export_one("water_night_canal", &preset_water_night_canal());
    }
}
