use engine_anim::{AnimPlayerComp, BoneSocketComp, SkeletonComp};
use engine_audio::{AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp};
use engine_chemistry::EnvironmentFieldComp;
use engine_cinematics::{CameraBrainComp, SequencerComp, VirtualCameraComp};
use engine_curve::{SplineComp, SplineFollowerComp, SplineSweepComp};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::*;
use engine_ecs::world::{EntityBlueprint as CoreEntityBlueprint, GameWorld};
use engine_gameplay::{CharacterControllerComp, NavAgentComp, NavGridComp, TriggerVolumeComp};
use engine_gas::AbilitySystemComp;
use engine_input::PlayerInputComp;
use engine_pcg::PcgWorldComp;
use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
use engine_splat::paint::SplatPaintLayerComp;
use engine_splat::proc_generators::{ArchBuildComp, GeoFormComp, VegetationComp};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_terrain::TerrainComp;
use engine_ui::UiCanvasComp;
use engine_vfx::{RibbonTrailComp, SurfaceMaterialComp, VfxEmitterComp};
use engine_volume::VolumeComp;
use engine_water::{BuoyancyComp, WaterBodyComp};
use engine_wind::{WindFieldComp, WindResponderComp};

/// Ergonomic typed builder strictly inside `engine-samples` that compiles sample entity literals
/// into L1 open `engine_ecs::EntityBlueprint` (`components: BTreeMap<String, serde_json::Value>`).
#[derive(Clone, Debug)]
pub struct SampleBlueprint {
    pub id: Option<EntityId>,
    pub name: String,
    pub active: bool,
    pub tags: Vec<String>,
    pub transform: Transform,
    pub parent: Option<EntityId>,
    pub splat_asset: Option<SplatAssetRefComp>,
    pub sdf: Option<ProceduralSdfComp>,
    pub csg_group: Option<CsgGroupComp>,
    pub particle_volume: Option<ParticleVolumeComp>,
    pub cloth: Option<ClothSheetComp>,
    pub material: Option<PixelMaterialComp>,
    pub anim: Option<ProceduralAnimComp>,
    pub mpm_body: Option<MpmBodyComp>,
    pub force_field: Option<ForceFieldComp>,
    pub directional_light: Option<DirectionalLightComp>,
    pub point_light: Option<PointLightComp>,
    pub spot_light: Option<SpotLightComp>,
    pub rect_light: Option<RectLightComp>,
    pub sky_light: Option<SkyLightComp>,
    pub camera: Option<CameraComp>,
    pub ability_system: Option<AbilitySystemComp>,
    pub script: Option<ScriptComp>,
    pub custom_data: Option<CustomDataComp>,
    pub prefab_ref: Option<PrefabRefComp>,
    pub collider_layer: Option<ColliderLayerComp>,
    pub skeleton: Option<SkeletonComp>,
    pub anim_player: Option<AnimPlayerComp>,
    pub bone_socket: Option<BoneSocketComp>,
    pub terrain: Option<TerrainComp>,
    pub pcg_world: Option<PcgWorldComp>,
    pub environment_field: Option<EnvironmentFieldComp>,
    pub destructible_voxel: Option<DestructibleVoxelComp>,
    pub splat_paint_layer: Option<SplatPaintLayerComp>,
    pub sprite_extrude: Option<SpriteExtrudeComp>,
    pub character_controller: Option<CharacterControllerComp>,
    pub trigger_volume: Option<TriggerVolumeComp>,
    pub nav_grid: Option<NavGridComp>,
    pub nav_agent: Option<NavAgentComp>,
    pub audio_listener: Option<AudioListenerComp>,
    pub audio_source: Option<AudioSourceComp>,
    pub audio_room: Option<AudioRoomComp>,
    pub audio_bank: Option<AudioBankComp>,
    pub volume: Option<VolumeComp>,
    pub ui_canvas: Option<UiCanvasComp>,
    pub player_input: Option<PlayerInputComp>,
    pub spline: Option<SplineComp>,
    pub spline_follower: Option<SplineFollowerComp>,
    pub spline_sweep: Option<SplineSweepComp>,
    pub vfx_emitter: Option<VfxEmitterComp>,
    pub ribbon_trail: Option<RibbonTrailComp>,
    pub surface_material: Option<SurfaceMaterialComp>,
    pub virtual_camera: Option<VirtualCameraComp>,
    pub camera_brain: Option<CameraBrainComp>,
    pub sequencer: Option<SequencerComp>,
    pub water_body: Option<WaterBodyComp>,
    pub buoyancy: Option<BuoyancyComp>,
    pub vegetation: Option<VegetationComp>,
    pub geo_form: Option<GeoFormComp>,
    pub arch_build: Option<ArchBuildComp>,
    pub wind_field: Option<WindFieldComp>,
    pub wind_responder: Option<WindResponderComp>,
    pub dynamic_splat: Option<DynamicSplatComp>,
}

impl Default for SampleBlueprint {
    fn default() -> Self {
        Self {
            id: None,
            name: "Entity".to_string(),
            active: true,
            tags: Vec::new(),
            transform: Transform::default(),
            parent: None,
            splat_asset: None,
            sdf: None,
            csg_group: None,
            particle_volume: None,
            cloth: None,
            material: None,
            anim: None,
            mpm_body: None,
            force_field: None,
            directional_light: None,
            point_light: None,
            spot_light: None,
            rect_light: None,
            sky_light: None,
            camera: None,
            ability_system: None,
            script: None,
            custom_data: None,
            prefab_ref: None,
            collider_layer: None,
            skeleton: None,
            anim_player: None,
            bone_socket: None,
            terrain: None,
            pcg_world: None,
            environment_field: None,
            destructible_voxel: None,
            splat_paint_layer: None,
            sprite_extrude: None,
            character_controller: None,
            trigger_volume: None,
            nav_grid: None,
            nav_agent: None,
            audio_listener: None,
            audio_source: None,
            audio_room: None,
            audio_bank: None,
            volume: None,
            ui_canvas: None,
            player_input: None,
            spline: None,
            spline_follower: None,
            spline_sweep: None,
            vfx_emitter: None,
            ribbon_trail: None,
            surface_material: None,
            virtual_camera: None,
            camera_brain: None,
            sequencer: None,
            water_body: None,
            buoyancy: None,
            vegetation: None,
            geo_form: None,
            arch_build: None,
            wind_field: None,
            wind_responder: None,
            dynamic_splat: None,
        }
    }
}

impl From<SampleBlueprint> for CoreEntityBlueprint {
    fn from(s: SampleBlueprint) -> Self {
        let mut bp = CoreEntityBlueprint {
            id: s.id,
            name: s.name,
            active: s.active,
            tags: s.tags,
            transform: s.transform,
            parent: s.parent,
            components: Default::default(),
        };
        macro_rules! opt {
            ($field:ident, $key:literal) => {
                if let Some(ref v) = s.$field {
                    bp.set_comp($key, v);
                }
            };
        }
        opt!(splat_asset, "splat_asset");
        opt!(sdf, "sdf");
        opt!(csg_group, "csg_group");
        opt!(particle_volume, "particle_volume");
        opt!(cloth, "cloth");
        opt!(material, "material");
        opt!(anim, "anim");
        opt!(mpm_body, "mpm_body");
        opt!(force_field, "force_field");
        opt!(directional_light, "directional_light");
        opt!(point_light, "point_light");
        opt!(spot_light, "spot_light");
        opt!(rect_light, "rect_light");
        opt!(sky_light, "sky_light");
        opt!(camera, "camera");
        opt!(ability_system, "ability_system");
        opt!(script, "script");
        opt!(custom_data, "custom_data");
        opt!(prefab_ref, "prefab_ref");
        opt!(collider_layer, "collider_layer");
        opt!(skeleton, "skeleton");
        opt!(anim_player, "anim_player");
        opt!(bone_socket, "bone_socket");
        opt!(terrain, "terrain");
        opt!(pcg_world, "pcg_world");
        opt!(environment_field, "environment_field");
        opt!(destructible_voxel, "destructible_voxel");
        opt!(splat_paint_layer, "splat_paint_layer");
        opt!(sprite_extrude, "sprite_extrude");
        opt!(character_controller, "character_controller");
        opt!(trigger_volume, "trigger_volume");
        opt!(nav_grid, "nav_grid");
        opt!(nav_agent, "nav_agent");
        opt!(audio_listener, "audio_listener");
        opt!(audio_source, "audio_source");
        opt!(audio_room, "audio_room");
        opt!(audio_bank, "audio_bank");
        opt!(volume, "volume");
        opt!(ui_canvas, "ui_canvas");
        opt!(player_input, "player_input");
        opt!(spline, "spline");
        opt!(spline_follower, "spline_follower");
        opt!(spline_sweep, "spline_sweep");
        opt!(vfx_emitter, "vfx_emitter");
        opt!(ribbon_trail, "ribbon_trail");
        opt!(surface_material, "surface_material");
        opt!(virtual_camera, "virtual_camera");
        opt!(camera_brain, "camera_brain");
        opt!(sequencer, "sequencer");
        opt!(water_body, "water_body");
        opt!(buoyancy, "buoyancy");
        opt!(vegetation, "vegetation");
        opt!(geo_form, "geo_form");
        opt!(arch_build, "arch_build");
        opt!(wind_field, "wind_field");
        opt!(wind_responder, "wind_responder");
        opt!(dynamic_splat, "dynamic_splat");
        bp
    }
}

pub fn spawn_sample(world: &mut GameWorld, bp: SampleBlueprint) -> EntityId {
    world.spawn_blueprint(bp.into())
}
