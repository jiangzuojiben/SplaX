//! Declarative UE5-style Actor Spawn Catalog driving both Main Toolbar `+ Add` and `Place Actors` panel.
//! Replaces the 28-button wall that previously cluttered the left Hierarchy panel.

use crate::i18n::{UiLanguage, t, t_lang};
use crate::icons::IconKind;
use crate::theme;
use egui::Color32;
use engine_audio::{AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp};
use engine_chemistry::EnvironmentFieldComp;
use engine_element::{ElementType, ElementalComp, WeightClass};
use engine_cinematics::{CameraBodyMode, SequencerComp, SpringArmConfig, VirtualCameraComp};
use engine_render_config::render_settings::FootprintShape;
use engine_curve::SplineComp;
use engine_destruct::{DestructibleVoxelComp, VoxelRecipe};
use engine_ecs::components::{
    AreaLightShape, CameraComp, ClothPinMode, ClothSheetComp, DirectionalLightComp, EntityId,
    ForceFieldComp, ForceFieldKind, MpmBodyComp, MpmMaterialKind, ParticleVolumeComp,
    PointLightComp, RectLightComp, SkyLightComp, SplatAssetRefComp, SpotLightComp, Transform,
};
use engine_ecs::world::EntityBlueprint;
use engine_gameplay::{CharacterControllerComp, NavGridComp, TriggerVolumeComp};
use engine_splat::proc_generators::{
    ArchBuildComp, ArchKind, CableAndClothComp, CableClothKind, CanopyStyle, GeoFormComp,
    GeoFormKind, VegetationComp, VegetationKind,
};
use engine_splat::sdf::{CsgOp, SdfModifier, SdfShape, VoxelSurfaceStyle};
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeComp, SpriteExtrudeProfile};
use engine_splat::text_sdf::TextAlign;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::TerrainComp;
use engine_vfx::VfxEmitterComp;
use engine_volume::VolumeComp;
use engine_water::{
    BuoyancyComp, WaterBodyComp, WaterMaterialPreset, WaterfallParams,
};
use engine_wind::{WindFieldComp, WindMotorComp};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ActorCategory {
    Basic,
    Whitebox,
    ProceduralWorld,
    Lights,
    Volumes,
    PhysicsAndDestruct,
    GameplayAndAi,
    CinematicsAndVfx,
    Audio,
}

impl ActorCategory {
    pub const ALL: &'static [ActorCategory] = &[
        ActorCategory::Basic,
        ActorCategory::Whitebox,
        ActorCategory::ProceduralWorld,
        ActorCategory::Lights,
        ActorCategory::Volumes,
        ActorCategory::PhysicsAndDestruct,
        ActorCategory::GameplayAndAi,
        ActorCategory::CinematicsAndVfx,
        ActorCategory::Audio,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Basic => t("actor.cat.basic_shapes") /* Basic & Shapes */,
            Self::Whitebox => t("actor.cat.whitebox") /* Whitebox */,
            Self::ProceduralWorld => t("actor.cat.nature_arch_cables") /* Nature, Arch & Cables */,
            Self::Lights => t("actor.cat.lights_sky") /* Lights & Sky */,
            Self::Volumes => t("actor.cat.volumes_weather") /* Volumes & Weather */,
            Self::PhysicsAndDestruct => t("actor.cat.physics_destructibles") /* Physics & Destructibles */,
            Self::GameplayAndAi => t("actor.cat.gameplay_ai") /* Gameplay & AI */,
            Self::CinematicsAndVfx => t("actor.cat.cinematics_vfx_splines") /* Cinematics, VFX & Splines */,
            Self::Audio => t("actor.cat.audio") /* Audio */,
        }
    }

    /// Stable English category name used for bilingual keyword search.
    pub fn label_en(self) -> &'static str {
        match self {
            Self::Basic => t_lang(UiLanguage::EnUs, "actor.cat.basic_shapes") /* Basic & Shapes */,
            Self::Whitebox => t_lang(UiLanguage::EnUs, "actor.cat.whitebox") /* Whitebox */,
            Self::ProceduralWorld => t_lang(UiLanguage::EnUs, "actor.cat.nature_arch_cables") /* Nature, Arch & Cables */,
            Self::Lights => t_lang(UiLanguage::EnUs, "actor.cat.lights_sky") /* Lights & Sky */,
            Self::Volumes => t_lang(UiLanguage::EnUs, "actor.cat.volumes_weather") /* Volumes & Weather */,
            Self::PhysicsAndDestruct => t_lang(UiLanguage::EnUs, "actor.cat.physics_destructibles") /* Physics & Destructibles */,
            Self::GameplayAndAi => t_lang(UiLanguage::EnUs, "actor.cat.gameplay_ai") /* Gameplay & AI */,
            Self::CinematicsAndVfx => t_lang(UiLanguage::EnUs, "actor.cat.cinematics_vfx_splines") /* Cinematics, VFX & Splines */,
            Self::Audio => t_lang(UiLanguage::EnUs, "actor.cat.audio") /* Audio */,
        }
    }

    pub fn icon(self) -> IconKind {
        match self {
            Self::Basic => IconKind::Cube,
            Self::Whitebox => IconKind::Grid,
            Self::ProceduralWorld => IconKind::Terrain,
            Self::Lights => IconKind::Light,
            Self::Volumes => IconKind::Volume,
            Self::PhysicsAndDestruct => IconKind::Physics,
            Self::GameplayAndAi => IconKind::Character,
            Self::CinematicsAndVfx => IconKind::Vfx,
            Self::Audio => IconKind::Audio,
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::Basic => theme::CAT_MESH,
            Self::Whitebox => Color32::from_rgb(205, 212, 224),
            Self::ProceduralWorld => theme::CAT_TERRAIN,
            Self::Lights => theme::CAT_LIGHT,
            Self::Volumes => theme::CAT_TERRAIN,
            Self::PhysicsAndDestruct => theme::CAT_PHYSICS,
            Self::GameplayAndAi => theme::CAT_GAMEPLAY,
            Self::CinematicsAndVfx => theme::CAT_VFX,
            Self::Audio => theme::CAT_AUDIO,
        }
    }
}

pub struct ActorTemplate {
    pub id: &'static str,
    pub label: &'static str,
    pub category: ActorCategory,
    pub icon: IconKind,
    pub tooltip: &'static str,
    pub build: fn(usize, Option<EntityId>) -> EntityBlueprint,
}

impl ActorTemplate {
    /// Localized display label for UI lists, menus, and Command Palette.
    pub fn display_label(&self) -> &'static str {
        match self.id {
            // Basic & Shapes
            "sdf_box" => t("actor.sdf_box.label") /* SDF Box */,
            "sdf_sphere" => t("actor.sdf_sphere.label") /* SDF Sphere */,
            "sdf_cylinder" => t("actor.sdf_cylinder.label") /* SDF Cylinder */,
            "sdf_torus" => t("actor.sdf_torus.label") /* SDF Torus */,
            "sdf_text3d" => t("actor.sdf_text3d.label") /* 3D Text (Extruded) */,
            "sdf_voxel_sphere" => t("actor.sdf_voxel_sphere.label") /* Voxelized SDF Orb */,
            "sdf_faceted_gem" => t("actor.sdf_faceted_gem.label") /* Faceted SDF Gem */,
            "empty" => t("actor.empty.label") /* Empty Actor */,
            "terrain" => t("actor.terrain.label") /* Terrain Heightfield */,
            "sprite_2d" => t("actor.sprite_2d.label") /* Pixel Sprite 2D */,
            // Whitebox / Level Blockout Primitives
            "wb_floor" => t("actor.wb_floor.label") /* Whitebox Floor (10x10m) */,
            "wb_wall" => t("actor.wb_wall.label") /* Whitebox Wall (6x3m) */,
            "wb_block" => t("actor.wb_block.label") /* Whitebox Block (2x2x2m) */,
            "wb_platform" => t("actor.wb_platform.label") /* Whitebox Platform (4x4m) */,
            "wb_ramp" => t("actor.wb_ramp.label") /* Whitebox Ramp (Slope) */,
            "wb_stairs" => t("actor.wb_stairs.label") /* Whitebox Stairs */,
            "wb_arch" => t("actor.wb_arch.label") /* Whitebox Doorway / Arch */,
            "wb_pillar" => t("actor.wb_pillar.label") /* Whitebox Pillar (4m) */,
            "wb_cover" => t("actor.wb_cover.label") /* Whitebox Cover (Waist-High) */,
            "wb_bridge" => t("actor.wb_bridge.label") /* Whitebox Bridge (8m) */,
            "wb_human_ref" => t("actor.wb_human_ref.label") /* Scale Reference Dummy (1.8m) */,
            // Nature, Arch, Water & Cables
            "proc_tree_billow" => t("actor.proc_tree_billow.label") /* Stylized Tree (Billow) */,
            "proc_tree_conifer" => t("actor.proc_tree_conifer.label") /* Conifer Pine Tree */,
            "proc_tree_palm" => t("actor.proc_tree_palm.label") /* Palm Tree */,
            "proc_surface_vine" => t("actor.proc_surface_vine.label") /* Climbing Surface Vine */,
            "proc_layered_rock" => t("actor.proc_layered_rock.label") /* Layered Rock */,
            "proc_basalt_columns" => t("actor.proc_basalt_columns.label") /* Basalt Columns */,
            "proc_crystal_cluster" => t("actor.proc_crystal_cluster.label") /* Crystal Cluster */,
            "proc_arch_stone" => t("actor.proc_arch_stone.label") /* Modular Stone Arch */,
            "proc_arch_stairs" => t("actor.proc_arch_stairs.label") /* Modular Stone Stairs */,
            "proc_arch_pillar" => t("actor.proc_arch_pillar.label") /* Modular Pillar */,
            "proc_arch_wall" => t("actor.proc_arch_wall.label") /* Masonry Wall */,
            "proc_bistro_lights" => t("actor.proc_bistro_lights.label") /* Bistro Light String */,
            "proc_cafe_awning" => t("actor.proc_cafe_awning.label") /* Striped Café Awning */,
            "proc_banner" => t("actor.proc_banner.label") /* Hanging Banner */,
            "water_ocean_fft" => t("actor.water_ocean_fft.label") /* Water Ocean (Infinite CDLOD + FFT) */,
            "water_lake_clear" => t("actor.water_lake_clear.label") /* Water Lake (Clear Tropical) */,
            "water_river_spline" => t("actor.water_river_spline.label") /* Water River (Spline3D FlowMap) */,
            "water_waterfall_4stage" => t("actor.water_waterfall_4stage.label") /* Waterfall (4-Stage Parabolic) */,
            // Lights & Sky
            "dir_light" => t("actor.dir_light.label") /* Directional Sun Light */,
            "point_light" => t("actor.point_light.label") /* Point Light */,
            "spot_light" => t("actor.spot_light.label") /* Spot Light */,
            "rect_light" => t("actor.rect_light.label") /* Rect Area Light */,
            "disk_light" => t("actor.disk_light.label") /* Disk Area Light */,
            "tube_light" => t("actor.tube_light.label") /* Tube Area Light */,
            "sky_light" => t("actor.sky_light.label") /* Sky Light (SH IBL) */,
            // Volumes & Weather
            "vol_smoke" => t("actor.vol_smoke.label") /* Smoke Plume Volume */,
            "vol_fire" => t("actor.vol_fire.label") /* Fireball Volume */,
            "vol_cloud" => t("actor.vol_cloud.label") /* Cumulus Cloud Volume */,
            "vol_fluid" => t("actor.vol_fluid.label") /* Fluid Smoke Simulation */,
            "vol_gaussian_cloud" => t("actor.vol_gaussian_cloud.label") /* Gaussian Cloud (Track B) */,
            "vol_mpm_smoke" => t("actor.vol_mpm_smoke.label") /* MPM Smoke Plume */,
            "chem_field" => t("actor.chem_field.label") /* Chemistry Environment Field */,
            "unified_wind_field" => t("actor.unified_wind_field.label") /* Unified 3D Wind Field */,
            "wind_motor_vortex" => t("actor.wind_motor_vortex.label") /* Wind Motor (Vortex Tornado) */,
            "wind_motor_fan" => t("actor.wind_motor_fan.label") /* Wind Motor (Directional Fan) */,
            "wind_motor_thermal" => t("actor.wind_motor_thermal.label") /* Wind Motor (Thermal Updraft) */,
            "wind_field" => t("actor.wind_field.label") /* Wind Force Field */,
            // Physics & Destructibles
            "water_buoyant_raft" => t("actor.water_buoyant_raft.label") /* Buoyant Wooden Raft */,
            "elastic_sphere" => t("actor.elastic_sphere.label") /* Elastic Sphere (MPM) */,
            "rigid_crate" => t("actor.rigid_crate.label") /* Rigid Crate (MPM) */,
            "cloth_flag" => t("actor.cloth_flag.label") /* Cloth Banner */,
            "watchtower" => t("actor.watchtower.label") /* Destructible Watchtower */,
            "wooden_bridge" => t("actor.wooden_bridge.label") /* Destructible Wooden Bridge */,
            "oil_barrel" => t("actor.oil_barrel.label") /* Explosive Oil Barrel */,
            // Gameplay & AI
            "character" => t("actor.character.label") /* Character Controller (KCC) */,
            "trigger_volume" => t("actor.trigger_volume.label") /* Trigger Volume */,
            "nav_grid" => t("actor.nav_grid.label") /* Navigation Grid 2.5D */,
            "elem_fire" => t("actor.elem_fire.label") /* Elemental Flame (Fire) */,
            "elem_solid_fire" => t("actor.elem_solid_fire.label") /* Solidified Brazier (Fire) */,
            "elem_water" => t("actor.elem_water.label") /* Elemental Water Pool */,
            "elem_earth" => t("actor.elem_earth.label") /* Elemental Earth Block */,
            "elem_ice" => t("actor.elem_ice.label") /* Elemental Ice Block */,
            "elem_grass" => t("actor.elem_grass.label") /* Elemental Grass Tuft (Light) */,
            "elem_wind" => t("actor.elem_wind.label") /* Elemental Wind Source */,
            "elem_lightning" => t("actor.elem_lightning.label") /* Elemental Lightning Crystal */,
            // Cinematics, VFX & Splines
            "camera" => t("actor.camera.label") /* Game Camera */,
            "virtual_camera" => t("actor.virtual_camera.label") /* Virtual Camera Rig */,
            "third_person_camera" => t("actor.third_person_camera.label") /* Third-Person Camera Rig */,
            "sequencer" => t("actor.sequencer.label") /* Level Sequencer */,
            "spline" => t("actor.spline.label") /* 3D Parametric Spline */,
            "vfx_emitter" => t("actor.vfx_emitter.label") /* VFX Recipe Emitter */,
            // Audio
            "audio_source" => t("actor.audio_source.label") /* Audio Source 3D */,
            "audio_listener" => t("actor.audio_listener.label") /* Audio Listener 3D */,
            "audio_room" => t("actor.audio_room.label") /* Audio Reverb Room */,
            "audio_bank" => t("actor.audio_bank.label") /* Audio Bank & Bus */,
            _ => self.label,
        }
    }

    /// Localized tooltip / description for UI hover hints and `Place Actors`.
    pub fn display_description(&self) -> &'static str {
        match self.id {
            // Basic & Shapes
            "sdf_box" => t("actor.sdf_box.desc") /* Static analytic Rounded Box SDF solid */,
            "sdf_sphere" => t("actor.sdf_sphere.desc") /* Static analytic Sphere SDF solid */,
            "sdf_cylinder" => t("actor.sdf_cylinder.desc") /* Static analytic Cylinder SDF solid */,
            "sdf_torus" => t("actor.sdf_torus.desc") /* Static analytic Torus SDF solid */,
            "sdf_text3d" => t("actor.sdf_text3d.desc") /* Extruded 3D SDF lettering with bevel & TTF/OTF font support */,
            "sdf_voxel_sphere" => t("actor.sdf_voxel_sphere.desc") /* SDF Sphere with Ink Studio VoxelSurface modifier (Cubes) */,
            "sdf_faceted_gem" => t("actor.sdf_faceted_gem.desc") /* SDF Octahedron/Sphere with FacetedSurface planar chiseled modifier */,
            "empty" => t("actor.empty.desc") /* Empty transform node (child of currently selected entity if any) */,
            "terrain" => t("actor.terrain.desc") /* Chunked 2.5D sculptable heightfield terrain */,
            "sprite_2d" => t("actor.sprite_2d.desc") /* 2D Pixel Art Sprite Extrusion (Inflated 16x16 Sword) */,
            // Whitebox / Level Blockout Primitives
            "wb_floor" => t("actor.wb_floor.desc") /* 10m x 10m neutral greybox floor slab for level blockout */,
            "wb_wall" => t("actor.wb_wall.desc") /* 6m wide x 3m tall greybox wall segment */,
            "wb_block" => t("actor.wb_block.desc") /* 2m x 2m x 2m greybox massing cube */,
            "wb_platform" => t("actor.wb_platform.desc") /* 4m x 4m elevated greybox platform */,
            "wb_ramp" => t("actor.wb_ramp.desc") /* Tilted 20-degree greybox ramp slab for traversal testing */,
            "wb_stairs" => t("actor.wb_stairs.desc") /* Neutral greybox parametric staircase for elevation metrics */,
            "wb_arch" => t("actor.wb_arch.desc") /* Neutral greybox archway / doorway framing block */,
            "wb_pillar" => t("actor.wb_pillar.desc") /* 0.6m x 4m cylindrical greybox support column */,
            "wb_cover" => t("actor.wb_cover.desc") /* 2.2m x 1.2m waist-high greybox combat cover block */,
            "wb_bridge" => t("actor.wb_bridge.desc") /* 8m x 2.5m greybox walkway bridge spanning gaps */,
            "wb_human_ref" => t("actor.wb_human_ref.desc") /* High-contrast 1.8m human scale reference capsule */,
            // Nature, Arch, Water & Cables
            "proc_tree_billow" => t("actor.proc_tree_billow.desc") /* Procedural L-system tree with fluffy billow canopy & wind sway */,
            "proc_tree_conifer" => t("actor.proc_tree_conifer.desc") /* Tiered conifer pine tree with drooping boughs */,
            "proc_tree_palm" => t("actor.proc_tree_palm.desc") /* Curved ringed palm trunk with arched feather fronds */,
            "proc_surface_vine" => t("actor.proc_surface_vine.desc") /* K.grow meandering creeping ivy tendrils with alternating leaves */,
            "proc_layered_rock" => t("actor.proc_layered_rock.desc") /* Stratified sedimentary rock formation with optional snow cap */,
            "proc_basalt_columns" => t("actor.proc_basalt_columns.desc") /* Hexagonal stepped volcanic basalt column cluster */,
            "proc_crystal_cluster" => t("actor.proc_crystal_cluster.desc") /* Radial faceted hexagonal quartz crystal cluster */,
            "proc_arch_stone" => t("actor.proc_arch_stone.desc") /* K.build masonry arch with piers, imposts, voussoirs & keystone sockets */,
            "proc_arch_stairs" => t("actor.proc_arch_stairs.desc") /* K.build parametric stepped staircase with nosing trim */,
            "proc_arch_pillar" => t("actor.proc_arch_pillar.desc") /* K.build classical plinth + tapered shaft + abacus capital */,
            "proc_arch_wall" => t("actor.proc_arch_wall.desc") /* K.build running-bond ashlar masonry wall with relief & coping cap */,
            "proc_bistro_lights" => t("actor.proc_bistro_lights.desc") /* K.xpbd hanging catenary festoon wire with warm glowing bulbs */,
            "proc_cafe_awning" => t("actor.proc_cafe_awning.desc") /* K.xpbd sloped striped café canopy with scalloped valance */,
            "proc_banner" => t("actor.proc_banner.desc") /* K.xpbd swallowtail hanging cloth banner with crossbar */,
            "water_ocean_fft" => t("actor.water_ocean_fft.desc") /* Infinite nested CDLOD ocean driven by 3-Cascade WebGPU JONSWAP FFT & Wave Particles */,
            "water_lake_clear" => t("actor.water_lake_clear.desc") /* Bounded water basin with anti-leak refraction, Beer-Lambert absorption, caustics & Hi-Z SSR */,
            "water_river_spline" => t("actor.water_river_spline.desc") /* Sloping variable-width Spline3D river ribbon with Dual-Phase FlowMap advection */,
            "water_waterfall_4stage" => t("actor.water_waterfall_4stage.desc") /* Parabolic refracting dual-layer waterfall with plunge-pool Wave Particles & rainbow shimmer */,
            // Lights & Sky
            "dir_light" => t("actor.dir_light.desc") /* Primary sun directional light with shadow casting */,
            "point_light" => t("actor.point_light.desc") /* Omnidirectional local point light */,
            "spot_light" => t("actor.spot_light.desc") /* Cone-focused spot light */,
            "rect_light" => t("actor.rect_light.desc") /* Rectangular LTC area light with barn doors & soft shadows */,
            "disk_light" => t("actor.disk_light.desc") /* Circular/elliptical softbox LTC area light */,
            "tube_light" => t("actor.tube_light.desc") /* Linear tube / neon capsule LTC area light */,
            "sky_light" => t("actor.sky_light.desc") /* Hemisphere ambient SkyLight & IBL */,
            // Volumes & Weather
            "vol_smoke" => t("actor.vol_smoke.desc") /* Smolder sparse volumetric smoke plume */,
            "vol_fire" => t("actor.vol_fire.desc") /* Blackbody emissive volumetric fireball */,
            "vol_cloud" => t("actor.vol_cloud.desc") /* Sparse brick volumetric cumulus cloud */,
            "vol_fluid" => t("actor.vol_fluid.desc") /* Real-time GPU 3D Eulerian smoke fluid simulation */,
            "vol_gaussian_cloud" => t("actor.vol_gaussian_cloud.desc") /* Native Volumetric Gaussian Splat cloud */,
            "vol_mpm_smoke" => t("actor.vol_mpm_smoke.desc") /* Buoyant MLS-MPM volumetric smoke particle emitter */,
            "chem_field" => t("actor.chem_field.desc") /* Persistent elemental chemistry field (fire/water/oil/frost/electricity) */,
            "unified_wind_field" => t("actor.unified_wind_field.desc") /* God-of-War 3D Eulerian Wind Field driving foliage, MPM cloth/snow, VFX, chemistry & audio */,
            "wind_motor_vortex" => t("actor.wind_motor_vortex.desc") /* Analytical Vortex Wind Motor swirling air, leaves, cloth & foliage */,
            "wind_motor_fan" => t("actor.wind_motor_fan.desc") /* Directional Wind Motor jetting localized wind gusts along its forward axis */,
            "wind_motor_thermal" => t("actor.wind_motor_thermal.desc") /* BotW-style rising Thermal Updraft column lifting leaves, embers & cloth */,
            "wind_field" => t("actor.wind_field.desc") /* Directional wind force field affecting MPM cloth & particles */,
            // Physics & Destructibles
            "water_buoyant_raft" => t("actor.water_buoyant_raft.desc") /* Multi-probe Archimedes buoyant wooden raft with Kelvin wake Wave Particle emission */,
            "elastic_sphere" => t("actor.elastic_sphere.desc") /* Bouncy elastic MLS-MPM sphere */,
            "rigid_crate" => t("actor.rigid_crate.desc") /* Dynamic rigid wooden crate */,
            "cloth_flag" => t("actor.cloth_flag.desc") /* Tearable MLS-MPM cloth sheet pinned along left edge */,
            "watchtower" => t("actor.watchtower.desc") /* Voxel-backed structural destructible watchtower */,
            "wooden_bridge" => t("actor.wooden_bridge.desc") /* Voxel-backed wooden bridge with structural collapse */,
            "oil_barrel" => t("actor.oil_barrel.desc") /* Destructible explosive oil barrel */,
            // Gameplay & AI
            "character" => t("actor.character.desc") /* Kinematic Character Controller capsule actor */,
            "trigger_volume" => t("actor.trigger_volume.desc") /* Luau-callback spatial TriggerVolumeComp sensor */,
            "nav_grid" => t("actor.nav_grid.desc") /* 2.5D layered dynamic pathfinding NavGridComp volume */,
            "elem_fire" => t("actor.elem_fire.desc") /* Active Fire element (Burn Lv.1, spreads to combustibles) */,
            "elem_solid_fire" => t("actor.elem_solid_fire.desc") /* Solidified eternal Fire source (never consumed or destroyed) */,
            "elem_water" => t("actor.elem_water.desc") /* Conductive Water pool (evaporates with Fire, conducts Lightning) */,
            "elem_earth" => t("actor.elem_earth.desc") /* Heavy Earth block (sows Grass, frosts with Ice, conducts Lightning) */,
            "elem_ice" => t("actor.elem_ice.desc") /* Crystalline Ice block (freezes Water, melts into Water with Fire) */,
            "elem_grass" => t("actor.elem_grass.desc") /* Light combustible Grass tuft (sways in Wind, flourishes with Water/Earth, burns with Fire) */,
            "elem_wind" => t("actor.elem_wind.desc") /* Directional Wind emitter (drives Light sway animation & Fire Diffuse leaps) */,
            "elem_lightning" => t("actor.elem_lightning.desc") /* Charged Lightning crystal (conducts Water/Earth, explodes with Fire) */,
            // Cinematics, VFX & Splines
            "camera" => t("actor.camera.desc") /* Primary gameplay camera entity */,
            "virtual_camera" => t("actor.virtual_camera.desc") /* Cinemachine-style VirtualCameraComp with SpringArm & priority blending */,
            "third_person_camera" => t("actor.third_person_camera.desc") /* Third-person mouse-orbit VirtualCameraComp with SpringArm anti-clipping */,
            "sequencer" => t("actor.sequencer.desc") /* Multi-track nested cutscene Level Sequencer actor */,
            "spline" => t("actor.spline.desc") /* Arc-length parameterized 3D Catmull-Rom / Bezier spline */,
            "vfx_emitter" => t("actor.vfx_emitter.desc") /* Data-driven .vfx.ron particle emitter */,
            // Audio
            "audio_source" => t("actor.audio_source.desc") /* 3D Godot/Wwise spatial AudioSourceComp emitter */,
            "audio_listener" => t("actor.audio_listener.desc") /* 3D AudioListenerComp (Godot AudioListener3D / Wwise AkListener) */,
            "audio_room" => t("actor.audio_room.desc") /* Acoustic Reverb Zone + optional Spatial Portal (AkRoom/AkPortal) */,
            "audio_bank" => t("actor.audio_bank.desc") /* Scene AudioBankComp (Godot BusLayout + Wwise SoundBanks) */,
            _ => self.tooltip,
        }
    }
}

/// Complete catalog of spawnable Studio Actors (all 28 legacy actors + Spline/VFX/VCam/Sequencer).
pub fn actor_catalog() -> &'static [ActorTemplate] {
    static CATALOG: &[ActorTemplate] = &[
        // ── Basic & Shapes (Static SDF Primitives + Text3D + Terrain + Sprite) ──
        ActorTemplate {
            id: "sdf_box",
            label: "SDF Box",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "Static analytic Rounded Box SDF solid",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Box_{}", n + 1),
                    parent,
                    transform: Transform { pos: [0.0, 0.5, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [0.5, 0.5, 0.5], radius: 0.04 },
                    op: CsgOp::Union,
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp { color: [188, 174, 152], ..Default::default() })
            },
        },
        ActorTemplate {
            id: "sdf_sphere",
            label: "SDF Sphere",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "Static analytic Sphere SDF solid",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Sphere_{}", n + 1),
                    parent,
                    transform: Transform { pos: [0.0, 0.6, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.6 },
                    op: CsgOp::Union,
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp { color: [130, 185, 225], ..Default::default() })
            },
        },
        ActorTemplate {
            id: "sdf_cylinder",
            label: "SDF Cylinder",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "Static analytic Cylinder SDF solid",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Cylinder_{}", n + 1),
                    parent,
                    transform: Transform { pos: [0.0, 0.7, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::Cylinder { radius: 0.45, half_height: 0.7 },
                    op: CsgOp::Union,
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp { color: [180, 145, 115], ..Default::default() })
            },
        },
        ActorTemplate {
            id: "sdf_torus",
            label: "SDF Torus",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "Static analytic Torus SDF solid",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Torus_{}", n + 1),
                    parent,
                    transform: Transform { pos: [0.0, 0.6, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::Torus { major_radius: 0.6, minor_radius: 0.2 },
                    op: CsgOp::Union,
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp { color: [224, 168, 86], ..Default::default() })
            },
        },
        ActorTemplate {
            id: "sdf_text3d",
            label: "3D Text (Extruded)",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "Extruded 3D SDF lettering with bevel & TTF/OTF font support",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Text3D_{}", n + 1),
                    parent,
                    transform: Transform { pos: [0.0, 0.8, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::TextExtrude {
                        text: "SPLAX".into(),
                        font_path: None,
                        size: 1.0,
                        depth: 0.24,
                        bevel: 0.03,
                        letter_spacing: 0.08,
                        align: TextAlign::Center,
                    },
                    op: CsgOp::Union,
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp { color: [242, 198, 82], ..Default::default() })
            },
        },
        ActorTemplate {
            id: "sdf_voxel_sphere",
            label: "Voxelized SDF Orb",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "SDF Sphere with Ink Studio VoxelSurface modifier (Cubes)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("VoxelOrb_{}", n + 1),
                    parent,
                    transform: Transform { pos: [0.0, 0.8, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.8 },
                    modifiers: vec![SdfModifier::VoxelSurface {
                        cell_size: 0.18,
                        bevel: 0.02,
                        style: VoxelSurfaceStyle::Cubes,
                    }],
                    op: CsgOp::Union,
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp { color: [108, 206, 152], ..Default::default() })
            },
        },
        ActorTemplate {
            id: "sdf_faceted_gem",
            label: "Faceted SDF Gem",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "SDF Octahedron/Sphere with FacetedSurface planar chiseled modifier",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("FacetedGem_{}", n + 1),
                    parent,
                    transform: Transform { pos: [0.0, 0.8, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.75 },
                    modifiers: vec![SdfModifier::FacetedSurface {
                        facet_size: 0.32,
                        angular_quant_deg: 24.0,
                        ridge_darken: 0.22,
                    }],
                    op: CsgOp::Union,
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp { color: [118, 178, 245], ..Default::default() })
            },
        },
        // ── Whitebox / Level Blockout Primitives (Neutral Greybox + Scale References) ──
        ActorTemplate {
            id: "wb_floor",
            label: "Whitebox Floor (10x10m)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Grid,
            tooltip: "10m x 10m neutral greybox floor slab for level blockout",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Floor_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "ground".into()],
                    transform: Transform { pos: [0.0, -0.2, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [5.0, 0.2, 5.0], radius: 0.02 },
                    op: CsgOp::Union,
                    res_override: Some(0.20),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [176, 181, 190],
                    roughness: 0.88,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_wall",
            label: "Whitebox Wall (6x3m)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Cube,
            tooltip: "6m wide x 3m tall greybox wall segment",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Wall_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "wall".into()],
                    transform: Transform { pos: [0.0, 1.5, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [3.0, 1.5, 0.2], radius: 0.02 },
                    op: CsgOp::Union,
                    res_override: Some(0.14),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [194, 198, 206],
                    roughness: 0.85,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_block",
            label: "Whitebox Block (2x2x2m)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Cube,
            tooltip: "2m x 2m x 2m greybox massing cube",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Block_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "block".into()],
                    transform: Transform { pos: [0.0, 1.0, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [1.0, 1.0, 1.0], radius: 0.03 },
                    op: CsgOp::Union,
                    res_override: Some(0.12),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [204, 208, 214],
                    roughness: 0.82,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_platform",
            label: "Whitebox Platform (4x4m)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Grid,
            tooltip: "4m x 4m elevated greybox platform",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Platform_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "platform".into()],
                    transform: Transform { pos: [0.0, 1.75, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [2.0, 0.25, 2.0], radius: 0.02 },
                    op: CsgOp::Union,
                    res_override: Some(0.14),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [164, 178, 198],
                    roughness: 0.84,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_ramp",
            label: "Whitebox Ramp (Slope)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Cube,
            tooltip: "Tilted 20-degree greybox ramp slab for traversal testing",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Ramp_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "ramp".into()],
                    transform: Transform {
                        pos: [0.0, 0.8, 0.0],
                        rot_deg: [20.0, 0.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [1.25, 0.16, 2.4], radius: 0.02 },
                    op: CsgOp::Union,
                    res_override: Some(0.12),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [152, 188, 176],
                    roughness: 0.82,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_stairs",
            label: "Whitebox Stairs",
            category: ActorCategory::Whitebox,
            icon: IconKind::Grid,
            tooltip: "Neutral greybox parametric staircase for elevation metrics",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Stairs_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "stairs".into()],
                    ..Default::default()
                }
                .with_comp("arch_build", &ArchBuildComp {
                    kind: ArchKind::Stairs,
                    width: 2.2,
                    height: 2.4,
                    depth: 3.2,
                    segments: 10,
                    primary_color: [186, 192, 200],
                    trim_color: [148, 156, 168],
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_arch",
            label: "Whitebox Doorway / Arch",
            category: ActorCategory::Whitebox,
            icon: IconKind::Cube,
            tooltip: "Neutral greybox archway / doorway framing block",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Arch_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "doorway".into()],
                    ..Default::default()
                }
                .with_comp("arch_build", &ArchBuildComp {
                    kind: ArchKind::Arch,
                    width: 3.2,
                    height: 3.4,
                    depth: 0.65,
                    primary_color: [192, 196, 204],
                    trim_color: [158, 164, 176],
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_pillar",
            label: "Whitebox Pillar (4m)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Cube,
            tooltip: "0.6m x 4m cylindrical greybox support column",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Pillar_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "pillar".into()],
                    transform: Transform { pos: [0.0, 2.0, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::Cylinder { radius: 0.35, half_height: 2.0 },
                    op: CsgOp::Union,
                    res_override: Some(0.10),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [188, 192, 200],
                    roughness: 0.84,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_cover",
            label: "Whitebox Cover (Waist-High)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Cube,
            tooltip: "2.2m x 1.2m waist-high greybox combat cover block",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Cover_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "cover".into()],
                    transform: Transform { pos: [0.0, 0.6, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [1.1, 0.6, 0.3], radius: 0.04 },
                    op: CsgOp::Union,
                    res_override: Some(0.09),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [212, 184, 132],
                    roughness: 0.82,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_bridge",
            label: "Whitebox Bridge (8m)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Grid,
            tooltip: "8m x 2.5m greybox walkway bridge spanning gaps",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_Bridge_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "bridge".into()],
                    transform: Transform { pos: [0.0, 1.5, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::RoundBox { half_extents: [4.0, 0.18, 1.25], radius: 0.02 },
                    op: CsgOp::Union,
                    res_override: Some(0.16),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [172, 182, 194],
                    roughness: 0.85,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "wb_human_ref",
            label: "Scale Reference Dummy (1.8m)",
            category: ActorCategory::Whitebox,
            icon: IconKind::Character,
            tooltip: "High-contrast 1.8m human scale reference capsule",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("WB_ScaleRef_1.8m_{}", n + 1),
                    parent,
                    tags: vec!["whitebox".into(), "reference".into(), "scale_ref".into()],
                    transform: Transform { pos: [0.0, 0.9, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("sdf", &ProceduralSdfComp {
                    shape: SdfShape::Capsule { radius: 0.24, half_height: 0.66 },
                    op: CsgOp::Union,
                    res_override: Some(0.08),
                    ..Default::default()
                })
                .with_comp("material", &PixelMaterialComp {
                    color: [236, 134, 52],
                    roughness: 0.65,
                    footprint: FootprintShape::HardDisc,
                    ..Default::default()
                })
            },
        },
        // ── Nature, Arch & Cables (Phase 3 Procedural Generators) ──
        ActorTemplate {
            id: "proc_tree_billow",
            label: "Stylized Tree (Billow)",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Terrain,
            tooltip: "Procedural L-system tree with fluffy billow canopy & wind sway",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Tree_{}", n + 1),
                    parent,
                    tags: vec!["vegetation".into(), "tree".into()],
                    ..Default::default()
                }
                .with_comp("vegetation", &VegetationComp {
                    kind: VegetationKind::Tree,
                    canopy_style: CanopyStyle::BillowCloud,
                    seed: (n as u32).wrapping_mul(17) + 42,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_tree_conifer",
            label: "Conifer Pine Tree",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Terrain,
            tooltip: "Tiered conifer pine tree with drooping boughs",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Pine_{}", n + 1),
                    parent,
                    tags: vec!["vegetation".into(), "pine".into()],
                    ..Default::default()
                }
                .with_comp("vegetation", &VegetationComp {
                    kind: VegetationKind::Tree,
                    canopy_style: CanopyStyle::ConiferTiers,
                    height: 4.2,
                    leaf_color: [42, 92, 54],
                    leaf_tip_color: [86, 148, 88],
                    seed: (n as u32).wrapping_mul(23) + 19,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_tree_palm",
            label: "Palm Tree",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Terrain,
            tooltip: "Curved ringed palm trunk with arched feather fronds",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Palm_{}", n + 1),
                    parent,
                    tags: vec!["vegetation".into(), "palm".into()],
                    ..Default::default()
                }
                .with_comp("vegetation", &VegetationComp {
                    kind: VegetationKind::Tree,
                    canopy_style: CanopyStyle::PalmFronds,
                    height: 4.0,
                    trunk_radius: 0.16,
                    canopy_radius: 1.5,
                    seed: (n as u32).wrapping_mul(31) + 7,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_surface_vine",
            label: "Climbing Surface Vine",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Terrain,
            tooltip: "K.grow meandering creeping ivy tendrils with alternating leaves",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Vine_{}", n + 1),
                    parent,
                    tags: vec!["vegetation".into(), "vine".into()],
                    ..Default::default()
                }
                .with_comp("vegetation", &VegetationComp {
                    kind: VegetationKind::SurfaceVine,
                    height: 3.0,
                    canopy_radius: 1.0,
                    seed: (n as u32).wrapping_mul(13) + 5,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_layered_rock",
            label: "Layered Rock",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "Stratified sedimentary rock formation with optional snow cap",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Rock_{}", n + 1),
                    parent,
                    tags: vec!["geo".into(), "rock".into()],
                    ..Default::default()
                }
                .with_comp("geo_form", &GeoFormComp {
                    kind: GeoFormKind::LayeredRock,
                    seed: (n as u32).wrapping_mul(29) + 108,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_basalt_columns",
            label: "Basalt Columns",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "Hexagonal stepped volcanic basalt column cluster",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Basalt_{}", n + 1),
                    parent,
                    tags: vec!["geo".into(), "basalt".into()],
                    ..Default::default()
                }
                .with_comp("geo_form", &GeoFormComp {
                    kind: GeoFormKind::BasaltColumns,
                    primary_color: [68, 72, 82],
                    secondary_color: [108, 114, 126],
                    size: [2.2, 2.0, 2.2],
                    seed: (n as u32).wrapping_mul(11) + 77,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_crystal_cluster",
            label: "Crystal Cluster",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "Radial faceted hexagonal quartz crystal cluster",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Crystal_{}", n + 1),
                    parent,
                    tags: vec!["geo".into(), "crystal".into()],
                    ..Default::default()
                }
                .with_comp("geo_form", &GeoFormComp {
                    kind: GeoFormKind::CrystalCluster,
                    primary_color: [86, 174, 232],
                    secondary_color: [194, 236, 255],
                    size: [1.4, 1.8, 1.4],
                    seed: (n as u32).wrapping_mul(19) + 55,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_arch_stone",
            label: "Modular Stone Arch",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "K.build masonry arch with piers, imposts, voussoirs & keystone sockets",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Arch_{}", n + 1),
                    parent,
                    tags: vec!["arch".into()],
                    ..Default::default()
                }
                .with_comp("arch_build", &ArchBuildComp {
                    kind: ArchKind::Arch,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_arch_stairs",
            label: "Modular Stone Stairs",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "K.build parametric stepped staircase with nosing trim",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Stairs_{}", n + 1),
                    parent,
                    tags: vec!["arch".into()],
                    ..Default::default()
                }
                .with_comp("arch_build", &ArchBuildComp {
                    kind: ArchKind::Stairs,
                    width: 2.0,
                    height: 1.8,
                    depth: 2.4,
                    segments: 8,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_arch_pillar",
            label: "Modular Pillar",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "K.build classical plinth + tapered shaft + abacus capital",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Pillar_{}", n + 1),
                    parent,
                    tags: vec!["arch".into()],
                    ..Default::default()
                }
                .with_comp("arch_build", &ArchBuildComp {
                    kind: ArchKind::Pillar,
                    width: 0.9,
                    height: 3.2,
                    depth: 0.9,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_arch_wall",
            label: "Masonry Wall",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "K.build running-bond ashlar masonry wall with relief & coping cap",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Wall_{}", n + 1),
                    parent,
                    tags: vec!["arch".into()],
                    ..Default::default()
                }
                .with_comp("arch_build", &ArchBuildComp {
                    kind: ArchKind::Wall,
                    width: 3.2,
                    height: 2.4,
                    depth: 0.45,
                    segments: 7,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_bistro_lights",
            label: "Bistro Light String",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Light,
            tooltip: "K.xpbd hanging catenary festoon wire with warm glowing bulbs",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("LightString_{}", n + 1),
                    parent,
                    tags: vec!["cable".into(), "lights".into()],
                    ..Default::default()
                }
                .with_comp("cable_cloth", &CableAndClothComp {
                    kind: CableClothKind::LightString,
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_cafe_awning",
            label: "Striped Café Awning",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "K.xpbd sloped striped café canopy with scalloped valance",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Awning_{}", n + 1),
                    parent,
                    tags: vec!["cloth".into(), "awning".into()],
                    transform: Transform { pos: [0.0, 2.2, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("cable_cloth", &CableAndClothComp {
                    kind: CableClothKind::Awning,
                    cloth_width: 2.6,
                    cloth_height: 1.4,
                    primary_color: [188, 42, 46],
                    accent_color: [244, 236, 222],
                    ..Default::default()
                })
            },
        },
        ActorTemplate {
            id: "proc_banner",
            label: "Hanging Banner",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Cube,
            tooltip: "K.xpbd swallowtail hanging cloth banner with crossbar",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Banner_{}", n + 1),
                    parent,
                    tags: vec!["cloth".into(), "banner".into()],
                    transform: Transform { pos: [0.0, 2.6, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("cable_cloth", &CableAndClothComp {
                    kind: CableClothKind::Banner,
                    cloth_width: 1.0,
                    cloth_height: 2.0,
                    primary_color: [56, 76, 148],
                    accent_color: [236, 194, 72],
                    ..Default::default()
                })
            },
        },
        // ── Basic & Shapes ──
        ActorTemplate {
            id: "empty",
            label: "Empty Actor",
            category: ActorCategory::Basic,
            icon: IconKind::Select,
            tooltip: "Empty transform node (child of currently selected entity if any)",
            build: |n, parent| EntityBlueprint {
                name: format!("Node_{}", n + 1),
                parent,
                ..Default::default()
            },
        },
        ActorTemplate {
            id: "terrain",
            label: "Terrain Heightfield",
            category: ActorCategory::Basic,
            icon: IconKind::Terrain,
            tooltip: "Chunked 2.5D sculptable heightfield terrain",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("Terrain_{}", n + 1),
                    tags: vec!["terrain".into(), "ground".into()],
                    ..Default::default()
                }
                .with_comp("terrain", &TerrainComp::default())
            },
        },
        ActorTemplate {
            id: "sprite_2d",
            label: "Pixel Sprite 2D",
            category: ActorCategory::Basic,
            icon: IconKind::Cube,
            tooltip: "2D Pixel Art Sprite Extrusion (Inflated 16x16 Sword)",
            build: |n, _| {
                let id_hint = (n + 20) as u16;
                EntityBlueprint {
                    name: format!("PixelSprite_{id_hint}"),
                    tags: vec!["sprite".into(), "pixel_art".into()],
                    transform: Transform {
                        pos: [0.0, 0.04, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sprite_extrude",
                    &SpriteExtrudeComp {
                        source_uri: None,
                        builtin_sprite: BuiltInSprite::Sword,
                        profile: SpriteExtrudeProfile::Inflated {
                            max_depth_layers: 6,
                            roundness: 0.85,
                        },
                        outline_group_id: id_hint,
                        ..Default::default()
                    },
                )
            },
        },
        // ── Lights & Sky ──
        ActorTemplate {
            id: "dir_light",
            label: "Directional Sun Light",
            category: ActorCategory::Lights,
            icon: IconKind::Light,
            tooltip: "Primary sun directional light with shadow casting",
            build: |_, _| {
                EntityBlueprint {
                    name: "DirectionalLight".into(),
                    tags: vec!["light".into()],
                    transform: Transform {
                        pos: [2.5, 3.5, 2.0],
                        rot_deg: [-42.0, 35.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("directional_light", &DirectionalLightComp::default())
            },
        },
        ActorTemplate {
            id: "point_light",
            label: "Point Light",
            category: ActorCategory::Lights,
            icon: IconKind::Light,
            tooltip: "Omnidirectional local point light",
            build: |_, _| {
                EntityBlueprint {
                    name: "PointLight".into(),
                    tags: vec!["light".into(), "point".into()],
                    transform: Transform {
                        pos: [0.0, 2.2, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("point_light", &PointLightComp::default())
            },
        },
        ActorTemplate {
            id: "spot_light",
            label: "Spot Light",
            category: ActorCategory::Lights,
            icon: IconKind::Light,
            tooltip: "Cone-focused spot light",
            build: |_, _| {
                EntityBlueprint {
                    name: "SpotLight".into(),
                    tags: vec!["light".into(), "spot".into()],
                    transform: Transform {
                        pos: [-1.8, 3.2, 1.8],
                        rot_deg: [-55.0, -35.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("spot_light", &SpotLightComp::default())
            },
        },
        ActorTemplate {
            id: "rect_light",
            label: "Rect Area Light",
            category: ActorCategory::Lights,
            icon: IconKind::Light,
            tooltip: "Rectangular LTC area light with barn doors & soft shadows",
            build: |_, _| {
                EntityBlueprint {
                    name: "RectLight".into(),
                    tags: vec!["light".into(), "rect".into(), "area".into()],
                    transform: Transform {
                        pos: [0.0, 2.8, 2.0],
                        rot_deg: [-35.0, 0.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("rect_light", &RectLightComp::default())
            },
        },
        ActorTemplate {
            id: "disk_light",
            label: "Disk Area Light",
            category: ActorCategory::Lights,
            icon: IconKind::Light,
            tooltip: "Circular/elliptical softbox LTC area light",
            build: |_, _| {
                EntityBlueprint {
                    name: "DiskLight".into(),
                    tags: vec!["light".into(), "disk".into(), "area".into()],
                    transform: Transform {
                        pos: [0.0, 2.8, 2.0],
                        rot_deg: [-35.0, 0.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp(
                    "rect_light",
                    &RectLightComp {
                        shape: AreaLightShape::Disk,
                        width: 1.4,
                        height: 1.4,
                        ..Default::default()
                    },
                )
            },
        },
        ActorTemplate {
            id: "tube_light",
            label: "Tube Area Light",
            category: ActorCategory::Lights,
            icon: IconKind::Light,
            tooltip: "Linear tube / neon capsule LTC area light",
            build: |_, _| {
                EntityBlueprint {
                    name: "TubeLight".into(),
                    tags: vec!["light".into(), "tube".into(), "area".into()],
                    transform: Transform {
                        pos: [0.0, 2.6, 0.0],
                        rot_deg: [0.0, 0.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp(
                    "rect_light",
                    &RectLightComp {
                        shape: AreaLightShape::Tube,
                        width: 2.2,
                        height: 0.16,
                        tube_radius: 0.08,
                        ..Default::default()
                    },
                )
            },
        },
        ActorTemplate {
            id: "sky_light",
            label: "Sky Light (SH IBL)",
            category: ActorCategory::Lights,
            icon: IconKind::Light,
            tooltip: "Hemisphere ambient SkyLight & IBL",
            build: |_, _| {
                EntityBlueprint {
                    name: "SkyLight".into(),
                    tags: vec!["light".into(), "sky".into()],
                    ..Default::default()
                }
                .with_comp("sky_light", &SkyLightComp::default())
            },
        },
        // ── Volumes & Weather ──
        ActorTemplate {
            id: "vol_smoke",
            label: "Smoke Plume Volume",
            category: ActorCategory::Volumes,
            icon: IconKind::Volume,
            tooltip: "Smolder sparse volumetric smoke plume",
            build: |_, _| {
                EntityBlueprint {
                    name: "SmokePlume".into(),
                    tags: vec!["volume".into(), "smoke".into()],
                    transform: Transform {
                        pos: [0.0, 1.4, 0.0],
                        rot_deg: [0.0; 3],
                        scale: [2.4, 2.8, 2.4],
                    },
                    ..Default::default()
                }
                .with_comp("volume", &VolumeComp::smoke_preset())
            },
        },
        ActorTemplate {
            id: "vol_fire",
            label: "Fireball Volume",
            category: ActorCategory::Volumes,
            icon: IconKind::Volume,
            tooltip: "Blackbody emissive volumetric fireball",
            build: |_, _| {
                EntityBlueprint {
                    name: "Fireball".into(),
                    tags: vec!["volume".into(), "fire".into()],
                    transform: Transform {
                        pos: [0.0, 1.2, 0.0],
                        rot_deg: [0.0; 3],
                        scale: [2.0, 2.2, 2.0],
                    },
                    ..Default::default()
                }
                .with_comp("volume", &VolumeComp::fire_preset())
            },
        },
        ActorTemplate {
            id: "vol_cloud",
            label: "Cumulus Cloud Volume",
            category: ActorCategory::Volumes,
            icon: IconKind::Volume,
            tooltip: "Sparse brick volumetric cumulus cloud",
            build: |_, _| {
                EntityBlueprint {
                    name: "CumulusCloud".into(),
                    tags: vec!["volume".into(), "cloud".into()],
                    transform: Transform {
                        pos: [0.0, 2.6, 0.0],
                        rot_deg: [0.0; 3],
                        scale: [3.2, 1.8, 2.4],
                    },
                    ..Default::default()
                }
                .with_comp("volume", &VolumeComp::cloud_preset())
            },
        },
        ActorTemplate {
            id: "vol_fluid",
            label: "Fluid Smoke Simulation",
            category: ActorCategory::Volumes,
            icon: IconKind::Volume,
            tooltip: "Real-time GPU 3D Eulerian smoke fluid simulation",
            build: |_, _| {
                EntityBlueprint {
                    name: "FluidSmokeSim".into(),
                    tags: vec!["volume".into(), "fluid".into()],
                    transform: Transform {
                        pos: [0.0, 1.6, 0.0],
                        rot_deg: [0.0; 3],
                        scale: [3.0, 3.0, 2.6],
                    },
                    ..Default::default()
                }
                .with_comp("volume", &VolumeComp::fluid_sim_preset())
            },
        },
        ActorTemplate {
            id: "vol_gaussian_cloud",
            label: "Gaussian Cloud (Track B)",
            category: ActorCategory::Volumes,
            icon: IconKind::Volume,
            tooltip: "Native Volumetric Gaussian Splat cloud",
            build: |_, _| {
                EntityBlueprint {
                    name: "GaussianCumulusCloud".into(),
                    tags: vec!["volume".into(), "gaussian_cloud".into()],
                    transform: Transform {
                        pos: [0.0, 2.8, 0.0],
                        rot_deg: [0.0; 3],
                        scale: [2.8, 1.5, 2.2],
                    },
                    ..Default::default()
                }
                .with_comp(
                    "splat_asset",
                    &SplatAssetRefComp {
                        asset: engine_render_config::render_settings::AssetId(0),
                        source_uri: Some("gaussian://cvol_fit:cumulus_cloud?count=280&seed=42".into()),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [246, 249, 255],
                        shading_model: engine_splat::ShadingModel::VolumetricMedia,
                        vol_density: 2.8,
                        vol_absorption: 0.75,
                        vol_phase_g_fwd: 0.72,
                        vol_phase_g_back: -0.22,
                        vol_phase_lobe_blend: 0.78,
                        vol_multi_scatter: 0.72,
                        vol_cast_shadow: true,
                        vol_receive_shadows: true,
                        ..Default::default()
                    },
                )
            },
        },
        ActorTemplate {
            id: "vol_mpm_smoke",
            label: "MPM Smoke Plume",
            category: ActorCategory::Volumes,
            icon: IconKind::Volume,
            tooltip: "Buoyant MLS-MPM volumetric smoke particle emitter",
            build: |_, _| {
                EntityBlueprint {
                    name: "MpmSmokePlume".into(),
                    tags: vec!["volume".into(), "mpm_smoke".into()],
                    transform: Transform {
                        pos: [0.0, 0.75, 0.0],
                        rot_deg: [0.0; 3],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp(
                    "particle_volume",
                    &ParticleVolumeComp {
                        half_extents: [0.55, 0.45, 0.55],
                        count: 240,
                        radius: 0.17,
                        seed: 1337,
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [216, 222, 232],
                        shading_model: engine_splat::ShadingModel::VolumetricMedia,
                        vol_density: 2.4,
                        vol_absorption: 1.05,
                        vol_phase_g_fwd: 0.58,
                        vol_phase_g_back: -0.18,
                        vol_phase_lobe_blend: 0.72,
                        vol_multi_scatter: 0.55,
                        vol_blackbody_temp_k: 2800.0,
                        vol_blackbody_intensity: 1.2,
                        vol_cast_shadow: true,
                        vol_receive_shadows: true,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "mpm_body",
                    &MpmBodyComp {
                        material: MpmMaterialKind::Smoke,
                        density: 0.65,
                        fill_interior: false,
                        initial_velocity: [0.0, 0.85, 0.0],
                        ..Default::default()
                    },
                )
            },
        },
        ActorTemplate {
            id: "chem_field",
            label: "Chemistry Environment Field",
            category: ActorCategory::Volumes,
            icon: IconKind::Chem,
            tooltip: "Persistent elemental chemistry field (fire/water/oil/frost/electricity)",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("ChemistryField_{}", n + 1),
                    tags: vec!["chemistry".into(), "environment".into()],
                    ..Default::default()
                }
                .with_comp("environment_field", &EnvironmentFieldComp::default())
            },
        },
        ActorTemplate {
            id: "unified_wind_field",
            label: "Unified 3D Wind Field",
            category: ActorCategory::Volumes,
            icon: IconKind::Volume,
            tooltip: "God-of-War 3D Eulerian Wind Field driving foliage, MPM cloth/snow, VFX, chemistry & audio",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("UnifiedWindField_{}", n + 1),
                    tags: vec!["wind".into(), "environment".into()],
                    ..Default::default()
                }
                .with_comp("wind_field", &WindFieldComp::default())
            },
        },
        ActorTemplate {
            id: "water_ocean_fft",
            label: "Water Ocean (Infinite CDLOD + FFT)",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Volume,
            tooltip: "Infinite nested CDLOD ocean driven by 3-Cascade WebGPU JONSWAP FFT & Wave Particles",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("Ocean_{}", n + 1),
                    tags: vec!["water".into(), "ocean".into()],
                    ..Default::default()
                }
                .with_comp("water_body", &WaterBodyComp::ocean(WaterMaterialPreset::DeepOcean))
            },
        },
        ActorTemplate {
            id: "water_lake_clear",
            label: "Water Lake (Clear Tropical)",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Volume,
            tooltip: "Bounded water basin with anti-leak refraction, Beer-Lambert absorption, caustics & Hi-Z SSR",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("Lake_{}", n + 1),
                    tags: vec!["water".into(), "lake".into()],
                    ..Default::default()
                }
                .with_comp("water_body", &WaterBodyComp::lake([24.0, 24.0], WaterMaterialPreset::ClearTropical))
            },
        },
        ActorTemplate {
            id: "water_river_spline",
            label: "Water River (Spline3D FlowMap)",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Volume,
            tooltip: "Sloping variable-width Spline3D river ribbon with Dual-Phase FlowMap advection",
            build: |n, parent| {
                let mut p0 = engine_curve::ControlPoint::at([-8.0, 2.0, -8.0]);
                p0.width = 3.2;
                let mut p1 = engine_curve::ControlPoint::at([0.0, 1.0, 0.0]);
                p1.width = 4.2;
                let mut p2 = engine_curve::ControlPoint::at([8.0, 0.0, 8.0]);
                p2.width = 5.0;
                let sp = engine_curve::Spline3D {
                    points: vec![p0, p1, p2],
                    ..Default::default()
                };
                EntityBlueprint {
                    name: format!("River_{}", n + 1),
                    parent,
                    tags: vec!["water".into(), "river".into()],
                    ..Default::default()
                }
                .with_comp("water_body", &WaterBodyComp::river(sp, 4.0, 2.2))
            },
        },
        ActorTemplate {
            id: "water_waterfall_4stage",
            label: "Waterfall (4-Stage Parabolic)",
            category: ActorCategory::ProceduralWorld,
            icon: IconKind::Vfx,
            tooltip: "Parabolic refracting dual-layer waterfall with plunge-pool Wave Particles & rainbow shimmer",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("Waterfall_{}", n + 1),
                    parent,
                    tags: vec!["water".into(), "waterfall".into()],
                    transform: Transform {
                        pos: [0.0, 6.0, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("water_body", &WaterBodyComp::waterfall(WaterfallParams::default()))
            },
        },
        ActorTemplate {
            id: "water_buoyant_raft",
            label: "Buoyant Wooden Raft",
            category: ActorCategory::PhysicsAndDestruct,
            icon: IconKind::Physics,
            tooltip: "Multi-probe Archimedes buoyant wooden raft with Kelvin wake Wave Particle emission",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("BuoyantRaft_{}", n + 1),
                    parent,
                    tags: vec!["water".into(), "buoyancy".into()],
                    transform: Transform {
                        pos: [0.0, 0.25, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox {
                            half_extents: [1.1, 0.16, 1.5],
                            radius: 0.06,
                        },
                        op: CsgOp::Union,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [148, 102, 62],
                        ..Default::default()
                    },
                )
                .with_comp("buoyancy", &BuoyancyComp::default())
            },
        },
        ActorTemplate {
            id: "wind_motor_vortex",
            label: "Wind Motor (Vortex Tornado)",
            category: ActorCategory::Volumes,
            icon: IconKind::Vfx,
            tooltip: "Analytical Vortex Wind Motor swirling air, leaves, cloth & foliage",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("WindVortex_{}", n + 1),
                    tags: vec!["wind".into(), "motor".into()],
                    transform: Transform {
                        pos: [0.0, 1.5, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("wind_motor", &WindMotorComp::vortex_tornado(16.0, 3.0, 6.0))
            },
        },
        ActorTemplate {
            id: "wind_motor_fan",
            label: "Wind Motor (Directional Fan)",
            category: ActorCategory::Volumes,
            icon: IconKind::Physics,
            tooltip: "Directional Wind Motor jetting localized wind gusts along its forward axis",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("WindFan_{}", n + 1),
                    tags: vec!["wind".into(), "motor".into()],
                    transform: Transform {
                        pos: [0.0, 1.2, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "wind_motor",
                    &WindMotorComp::directional_fan([1.0, 0.0, 0.0], 14.0, 4.0),
                )
            },
        },
        ActorTemplate {
            id: "wind_motor_thermal",
            label: "Wind Motor (Thermal Updraft)",
            category: ActorCategory::Volumes,
            icon: IconKind::Chem,
            tooltip: "BotW-style rising Thermal Updraft column lifting leaves, embers & cloth",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("ThermalUpdraft_{}", n + 1),
                    tags: vec!["wind".into(), "motor".into()],
                    transform: Transform {
                        pos: [0.0, 2.0, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("wind_motor", &WindMotorComp::thermal_column(2.2, 6.5, 13.0))
            },
        },
        ActorTemplate {
            id: "wind_field",
            label: "Wind Force Field",
            category: ActorCategory::Volumes,
            icon: IconKind::Physics,
            tooltip: "Directional wind force field affecting MPM cloth & particles",
            build: |_, _| {
                EntityBlueprint {
                    name: "WindField".into(),
                    tags: vec!["field".into()],
                    ..Default::default()
                }
                .with_comp(
                    "force_field",
                    &ForceFieldComp {
                        kind: ForceFieldKind::Wind,
                        strength: 8.0,
                        radius: 12.0,
                        direction: [1.0, 0.1, 0.2],
                        enabled: true,
                    },
                )
            },
        },
        // ── Physics & Destructibles ──
        ActorTemplate {
            id: "elastic_sphere",
            label: "Elastic Sphere (MPM)",
            category: ActorCategory::PhysicsAndDestruct,
            icon: IconKind::Physics,
            tooltip: "Bouncy elastic MLS-MPM sphere",
            build: |n, _| {
                let id_hint = (n + 10) as u16;
                EntityBlueprint {
                    name: format!("ElasticSphere_{id_hint}"),
                    tags: vec!["sdf".into(), "mpm".into()],
                    transform: Transform {
                        pos: [0.0, 2.6, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Sphere { radius: 0.42 },
                        op: CsgOp::Union,
                        modifiers: Vec::new(),
                        res_override: None,
                        splat_scale: 0.88,
                        anisotropy: 0.25,
                        jitter: 0.25,
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [255, 110, 150],
                        ramp_id: 5,
                        footprint: FootprintShape::HardDisc,
                        opacity: 0.98,
                        color_noise: 0.08,
                        outline_group_id: id_hint,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "mpm_body",
                    &MpmBodyComp {
                        material: MpmMaterialKind::Elastic,
                        ..Default::default()
                    },
                )
            },
        },
        ActorTemplate {
            id: "rigid_crate",
            label: "Rigid Crate (MPM)",
            category: ActorCategory::PhysicsAndDestruct,
            icon: IconKind::Cube,
            tooltip: "Dynamic rigid wooden crate",
            build: |n, _| {
                let id_hint = (n + 10) as u16;
                EntityBlueprint {
                    name: format!("RigidCrate_{id_hint}"),
                    tags: vec!["sdf".into(), "rigid".into()],
                    transform: Transform {
                        pos: [0.4, 2.8, 0.2],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox {
                            half_extents: [0.35, 0.35, 0.35],
                            radius: 0.04,
                        },
                        op: CsgOp::Union,
                        modifiers: Vec::new(),
                        res_override: None,
                        splat_scale: 0.88,
                        anisotropy: 0.22,
                        jitter: 0.2,
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [184, 111, 80],
                        ramp_id: 4,
                        footprint: FootprintShape::Square,
                        opacity: 0.98,
                        color_noise: 0.08,
                        outline_group_id: id_hint,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "mpm_body",
                    &MpmBodyComp {
                        material: MpmMaterialKind::DynamicRigid,
                        ..Default::default()
                    },
                )
            },
        },
        ActorTemplate {
            id: "cloth_flag",
            label: "Cloth Banner",
            category: ActorCategory::PhysicsAndDestruct,
            icon: IconKind::Physics,
            tooltip: "Tearable MLS-MPM cloth sheet pinned along left edge",
            build: |_, _| {
                EntityBlueprint {
                    name: "ClothBanner".into(),
                    tags: vec!["cloth".into()],
                    transform: Transform {
                        pos: [0.0, 2.4, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "cloth",
                    &ClothSheetComp {
                        cols: 14,
                        rows: 10,
                        spacing: 0.10,
                        pin_mode: ClothPinMode::LeftEdge,
                        stretch_stiffness: 0.88,
                        bend_stiffness: 0.25,
                        tear_stretch_ratio: 2.4,
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [228, 59, 68],
                        ramp_id: 7,
                        footprint: FootprintShape::Square,
                        opacity: 0.98,
                        outline_group_id: 30,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "mpm_body",
                    &MpmBodyComp {
                        material: MpmMaterialKind::Cloth,
                        fill_interior: false,
                        ..Default::default()
                    },
                )
            },
        },
        ActorTemplate {
            id: "watchtower",
            label: "Destructible Watchtower",
            category: ActorCategory::PhysicsAndDestruct,
            icon: IconKind::Destruct,
            tooltip: "Voxel-backed structural destructible watchtower",
            build: |n, _| {
                let id_hint = (n + 20) as u16;
                let mut vox = DestructibleVoxelComp::new(
                    VoxelRecipe::Watchtower {
                        width: 10,
                        height: 16,
                        depth: 10,
                    },
                    0.20,
                );
                vox.outline_group_id = id_hint;
                EntityBlueprint {
                    name: format!("Watchtower_{id_hint}"),
                    tags: vec!["destructible".into(), "watchtower".into()],
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &vox)
            },
        },
        ActorTemplate {
            id: "wooden_bridge",
            label: "Destructible Wooden Bridge",
            category: ActorCategory::PhysicsAndDestruct,
            icon: IconKind::Destruct,
            tooltip: "Voxel-backed wooden bridge with structural collapse",
            build: |n, _| {
                let id_hint = (n + 20) as u16;
                let mut vox = DestructibleVoxelComp::new(
                    VoxelRecipe::WoodenBridge {
                        length: 18,
                        width: 4,
                        thickness: 2,
                        pillar_height: 4,
                    },
                    0.20,
                );
                vox.outline_group_id = id_hint;
                EntityBlueprint {
                    name: format!("WoodenBridge_{id_hint}"),
                    tags: vec!["destructible".into(), "bridge".into()],
                    transform: Transform {
                        pos: [0.0, 0.0, 2.2],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &vox)
            },
        },
        ActorTemplate {
            id: "oil_barrel",
            label: "Explosive Oil Barrel",
            category: ActorCategory::PhysicsAndDestruct,
            icon: IconKind::Destruct,
            tooltip: "Destructible explosive oil barrel",
            build: |n, _| {
                let id_hint = (n + 20) as u16;
                let mut vox = DestructibleVoxelComp::new(
                    VoxelRecipe::OilBarrel {
                        radius_vox: 2,
                        height: 6,
                    },
                    0.18,
                );
                vox.outline_group_id = id_hint;
                EntityBlueprint {
                    name: format!("OilBarrel_{id_hint}"),
                    tags: vec!["destructible".into(), "explosive".into()],
                    transform: Transform {
                        pos: [1.5, 0.0, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &vox)
            },
        },
        // ── Gameplay & AI ──
        ActorTemplate {
            id: "character",
            label: "Character Controller (KCC)",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Character,
            tooltip: "Kinematic Character Controller capsule actor",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("Character_{}", n + 1),
                    tags: vec!["player".into(), "character".into()],
                    transform: Transform {
                        pos: [0.0, 0.2, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("character_controller", &CharacterControllerComp::default())
            },
        },
        ActorTemplate {
            id: "trigger_volume",
            label: "Trigger Volume",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Select,
            tooltip: "Luau-callback spatial TriggerVolumeComp sensor",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("TriggerZone_{}", n + 1),
                    tags: vec!["trigger".into()],
                    transform: Transform {
                        pos: [0.0, 0.5, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("trigger_volume", &TriggerVolumeComp::default())
            },
        },
        ActorTemplate {
            id: "nav_grid",
            label: "Navigation Grid 2.5D",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Grid,
            tooltip: "2.5D layered dynamic pathfinding NavGridComp volume",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("NavGrid_{}", n + 1),
                    tags: vec!["nav".into(), "navgrid".into()],
                    ..Default::default()
                }
                .with_comp("nav_grid", &NavGridComp::default())
            },
        },
        // ── Cinematics, VFX & Splines ──
        ActorTemplate {
            id: "camera",
            label: "Game Camera",
            category: ActorCategory::CinematicsAndVfx,
            icon: IconKind::Camera,
            tooltip: "Primary gameplay camera entity",
            build: |_, _| {
                EntityBlueprint {
                    name: "GameCamera".into(),
                    tags: vec!["camera".into()],
                    transform: Transform {
                        pos: [5.5, 4.5, 5.5],
                        rot_deg: [-32.0, 45.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("camera", &CameraComp::default())
            },
        },
        ActorTemplate {
            id: "virtual_camera",
            label: "Virtual Camera Rig",
            category: ActorCategory::CinematicsAndVfx,
            icon: IconKind::Camera,
            tooltip: "Cinemachine-style VirtualCameraComp with SpringArm & priority blending",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("VCam_{}", n + 1),
                    tags: vec!["camera".into(), "vcam".into()],
                    transform: Transform {
                        pos: [0.0, 3.0, 6.0],
                        rot_deg: [-20.0, 0.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("virtual_camera", &VirtualCameraComp::default())
            },
        },
        ActorTemplate {
            id: "third_person_camera",
            label: "Third-Person Camera Rig",
            category: ActorCategory::CinematicsAndVfx,
            icon: IconKind::Camera,
            tooltip: "Third-person mouse-orbit VirtualCameraComp with SpringArm anti-clipping",
            build: |n, _| {
                let mut vcam = VirtualCameraComp::default();
                vcam.priority = 20;
                vcam.lens.fov_y_deg = 45.0;
                vcam.body = CameraBodyMode::third_person_genshin(1);
                vcam.spring_arm = Some(SpringArmConfig {
                    enabled: true,
                    probe_radius: 0.25,
                    min_dist: 1.35,
                    pull_in_speed: 18.0,
                    return_speed: 4.5,
                });
                EntityBlueprint {
                    name: format!("ThirdPersonCamera_{}", n + 1),
                    tags: vec!["camera".into(), "vcam".into(), "third_person".into()],
                    transform: Transform {
                        pos: [0.0, 2.8, -5.5],
                        rot_deg: [-15.0, 0.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("virtual_camera", &vcam)
            },
        },
        ActorTemplate {
            id: "sequencer",
            label: "Level Sequencer",
            category: ActorCategory::CinematicsAndVfx,
            icon: IconKind::Sequence,
            tooltip: "Multi-track nested cutscene Level Sequencer actor",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("LevelSequencer_{}", n + 1),
                    tags: vec!["cinematics".into(), "sequencer".into()],
                    ..Default::default()
                }
                .with_comp("sequencer", &SequencerComp::default())
            },
        },
        ActorTemplate {
            id: "spline",
            label: "3D Parametric Spline",
            category: ActorCategory::CinematicsAndVfx,
            icon: IconKind::Spline,
            tooltip: "Arc-length parameterized 3D Catmull-Rom / Bezier spline",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("Spline_{}", n + 1),
                    tags: vec!["spline".into()],
                    ..Default::default()
                }
                .with_comp("spline", &SplineComp::default())
            },
        },
        ActorTemplate {
            id: "vfx_emitter",
            label: "VFX Recipe Emitter",
            category: ActorCategory::CinematicsAndVfx,
            icon: IconKind::Vfx,
            tooltip: "Data-driven .vfx.ron particle emitter",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("VfxEmitter_{}", n + 1),
                    tags: vec!["vfx".into()],
                    transform: Transform {
                        pos: [0.0, 1.0, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("vfx_emitter", &VfxEmitterComp::default())
            },
        },
        // ── Audio ──
        ActorTemplate {
            id: "audio_source",
            label: "Audio Source 3D",
            category: ActorCategory::Audio,
            icon: IconKind::Audio,
            tooltip: "3D Godot/Wwise spatial AudioSourceComp emitter",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("AudioSource_{}", n + 1),
                    tags: vec!["audio".into(), "source".into()],
                    transform: Transform {
                        pos: [0.0, 1.0, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("audio_source", &AudioSourceComp::default())
            },
        },
        ActorTemplate {
            id: "audio_listener",
            label: "Audio Listener 3D",
            category: ActorCategory::Audio,
            icon: IconKind::Audio,
            tooltip: "3D AudioListenerComp (Godot AudioListener3D / Wwise AkListener)",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("AudioListener_{}", n + 1),
                    tags: vec!["audio".into(), "listener".into()],
                    transform: Transform {
                        pos: [0.0, 1.6, 3.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("audio_listener", &AudioListenerComp::default())
            },
        },
        ActorTemplate {
            id: "audio_room",
            label: "Audio Reverb Room",
            category: ActorCategory::Audio,
            icon: IconKind::Audio,
            tooltip: "Acoustic Reverb Zone + optional Spatial Portal (AkRoom/AkPortal)",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("AudioRoom_{}", n + 1),
                    tags: vec!["audio".into(), "room".into()],
                    transform: Transform {
                        pos: [0.0, 1.5, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("audio_room", &AudioRoomComp::default())
            },
        },
        ActorTemplate {
            id: "elem_fire",
            label: "Elemental Flame (Fire)",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Vfx,
            tooltip: "Active Fire element (Burn Lv.1, spreads to combustibles)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("ElemFire_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "fire".into()],
                    transform: Transform { pos: [0.0, 0.45, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Cone { radius: 0.36, height: 0.78 },
                        res_override: Some(0.08),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: ElementType::Fire.color_rgb(),
                        tint_override: true,
                        emissive_color: ElementType::Fire.color_f32(),
                        emissive_intensity: 1.05,
                        footprint: FootprintShape::Star,
                        ..Default::default()
                    },
                )
                .with_comp("elemental", &ElementalComp::preset(ElementType::Fire))
            },
        },
        ActorTemplate {
            id: "elem_solid_fire",
            label: "Solidified Brazier (Fire)",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Vfx,
            tooltip: "Solidified eternal Fire source (never consumed or destroyed)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("SolidBrazier_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "fire".into(), "solidified".into()],
                    transform: Transform { pos: [0.0, 0.55, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Sphere { radius: 0.42 },
                        res_override: Some(0.08),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [255, 134, 48],
                        tint_override: true,
                        emissive_color: [1.0, 0.48, 0.14],
                        emissive_intensity: 1.25,
                        footprint: FootprintShape::Star,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "elemental",
                    &ElementalComp::preset(ElementType::Fire).with_solidified(true),
                )
            },
        },
        ActorTemplate {
            id: "elem_water",
            label: "Elemental Water Pool",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Terrain,
            tooltip: "Conductive Water pool (evaporates with Fire, conducts Lightning)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("ElemWater_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "water".into()],
                    transform: Transform { pos: [0.0, 0.12, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Cylinder { radius: 0.95, half_height: 0.12 },
                        res_override: Some(0.09),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: ElementType::Water.color_rgb(),
                        opacity: 0.85,
                        roughness: 0.16,
                        tint_override: true,
                        emissive_color: ElementType::Water.color_f32(),
                        emissive_intensity: 0.12,
                        footprint: FootprintShape::SoftGaussian,
                        ..Default::default()
                    },
                )
                .with_comp("elemental", &ElementalComp::preset(ElementType::Water))
            },
        },
        ActorTemplate {
            id: "elem_earth",
            label: "Elemental Earth Block",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Cube,
            tooltip: "Heavy Earth block (sows Grass, frosts with Ice, conducts Lightning)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("ElemEarth_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "earth".into()],
                    transform: Transform { pos: [0.0, 0.4, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox { half_extents: [0.85, 0.4, 0.85], radius: 0.08 },
                        res_override: Some(0.09),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: ElementType::Earth.color_rgb(),
                        tint_override: true,
                        roughness: 0.88,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "elemental",
                    &ElementalComp::preset(ElementType::Earth).with_solidified(true),
                )
            },
        },
        ActorTemplate {
            id: "elem_ice",
            label: "Elemental Ice Block",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Cube,
            tooltip: "Crystalline Ice block (freezes Water, melts into Water with Fire)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("ElemIce_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "ice".into()],
                    transform: Transform { pos: [0.0, 0.5, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox { half_extents: [0.55, 0.5, 0.55], radius: 0.06 },
                        res_override: Some(0.085),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: ElementType::Ice.color_rgb(),
                        roughness: 0.14,
                        tint_override: true,
                        emissive_color: ElementType::Ice.color_f32(),
                        emissive_intensity: 0.24,
                        footprint: FootprintShape::Diamond,
                        ..Default::default()
                    },
                )
                .with_comp("elemental", &ElementalComp::preset(ElementType::Ice))
            },
        },
        ActorTemplate {
            id: "elem_grass",
            label: "Elemental Grass Tuft (Light)",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Terrain,
            tooltip: "Light combustible Grass tuft (sways in Wind, flourishes with Water/Earth, burns with Fire)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("ElemGrass_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "grass".into()],
                    transform: Transform { pos: [0.0, 0.42, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Cone { radius: 0.45, height: 0.85 },
                        res_override: Some(0.08),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: ElementType::Grass.color_rgb(),
                        tint_override: true,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "elemental",
                    &ElementalComp::preset(ElementType::Grass).with_weight(WeightClass::Light),
                )
            },
        },
        ActorTemplate {
            id: "elem_wind",
            label: "Elemental Wind Source",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Volume,
            tooltip: "Directional Wind emitter (drives Light sway animation & Fire Diffuse leaps)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("ElemWind_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "wind".into()],
                    transform: Transform { pos: [0.0, 0.8, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Torus { major_radius: 0.48, minor_radius: 0.12 },
                        res_override: Some(0.085),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: ElementType::Wind.color_rgb(),
                        opacity: 0.78,
                        tint_override: true,
                        emissive_color: ElementType::Wind.color_f32(),
                        emissive_intensity: 0.35,
                        footprint: FootprintShape::SoftGaussian,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "elemental",
                    &ElementalComp::preset(ElementType::Wind)
                        .with_solidified(true)
                        .with_wind([1.0, 0.0, 0.0], 2.2, 8.0),
                )
            },
        },
        ActorTemplate {
            id: "elem_lightning",
            label: "Elemental Lightning Crystal",
            category: ActorCategory::GameplayAndAi,
            icon: IconKind::Vfx,
            tooltip: "Charged Lightning crystal (conducts Water/Earth, explodes with Fire)",
            build: |n, parent| {
                EntityBlueprint {
                    name: format!("ElemLightning_{}", n + 1),
                    parent,
                    tags: vec!["element".into(), "lightning".into()],
                    transform: Transform { pos: [0.0, 0.6, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Pyramid { half_width: 0.38, height: 1.15 },
                        res_override: Some(0.08),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: ElementType::Lightning.color_rgb(),
                        tint_override: true,
                        emissive_color: ElementType::Lightning.color_f32(),
                        emissive_intensity: 1.15,
                        footprint: FootprintShape::Star,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "elemental",
                    &ElementalComp::preset(ElementType::Lightning).with_solidified(true),
                )
            },
        },
        ActorTemplate {
            id: "audio_bank",
            label: "Audio Bank & Bus",
            category: ActorCategory::Audio,
            icon: IconKind::Audio,
            tooltip: "Scene AudioBankComp (Godot BusLayout + Wwise SoundBanks)",
            build: |n, _| {
                EntityBlueprint {
                    name: format!("AudioBank_{}", n + 1),
                    tags: vec!["audio".into(), "bank".into()],
                    ..Default::default()
                }
                .with_comp("audio_bank", &AudioBankComp::default())
            },
        },
    ];
    CATALOG
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn actor_catalog_templates_are_unique_and_build_cleanly() {
        let cat = actor_catalog();
        assert!(cat.len() >= 30);
        let mut ids = HashSet::new();
        for t in cat {
            assert!(ids.insert(t.id), "duplicate actor template id '{}'", t.id);
            let bp = (t.build)(1, None);
            assert!(!bp.name.trim().is_empty());
        }
    }
}
