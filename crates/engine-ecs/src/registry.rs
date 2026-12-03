use crate::components::*;
use crate::world::{EntityBlueprint, EntityPatch};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Canonical enum of every attachable ECS component type registered in CodeClaw Engine.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComponentKind {
    SplatAssetRef,
    ProceduralSdf,
    CsgGroup,
    ParticleVolume,
    ClothSheet,
    PixelMaterial,
    ProceduralAnim,
    MpmBody,
    ForceField,
    DirectionalLight,
    PointLight,
    SpotLight,
    RectLight,
    SkyLight,
    Camera,
    AbilitySystem,
    Script,
    Skeleton,
    AnimPlayer,
    BoneSocket,
    Terrain,
    PcgWorld,
    EnvironmentField,
    DestructibleVoxel,
    SplatPaintLayer,
    SpriteExtrude,
    CharacterController,
    TriggerVolume,
    NavGrid,
    NavAgent,
    AudioListener,
    AudioSource,
    AudioRoom,
    AudioBank,
}

/// Static metadata describing a registered ECS component for Inspector, CLI schema, and Serialization.
#[derive(Copy, Clone, Debug)]
pub struct ComponentMeta {
    pub kind: ComponentKind,
    pub type_id: &'static str,
    pub display_name: &'static str,
    pub icon: &'static str,
    /// True if editing this component requires re-assembling geometry/physics assets (false = zero-rebake).
    pub triggers_asset_rebuild: bool,
}

/// Tagged dynamic component payload enabling extensible scene serialization and uniform reflection.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ComponentData {
    SplatAssetRef(SplatAssetRefComp),
    ProceduralSdf(ProceduralSdfComp),
    CsgGroup(CsgGroupComp),
    ParticleVolume(ParticleVolumeComp),
    ClothSheet(ClothSheetComp),
    PixelMaterial(PixelMaterialComp),
    ProceduralAnim(ProceduralAnimComp),
    MpmBody(MpmBodyComp),
    ForceField(ForceFieldComp),
    DirectionalLight(DirectionalLightComp),
    PointLight(PointLightComp),
    SpotLight(SpotLightComp),
    RectLight(RectLightComp),
    SkyLight(SkyLightComp),
    Camera(CameraComp),
    AbilitySystem(AbilitySystemComp),
    Script(ScriptComp),
    Skeleton(SkeletonComp),
    AnimPlayer(AnimPlayerComp),
    BoneSocket(BoneSocketComp),
    Terrain(TerrainComp),
    PcgWorld(PcgWorldComp),
    EnvironmentField(EnvironmentFieldComp),
    DestructibleVoxel(DestructibleVoxelComp),
    SplatPaintLayer(SplatPaintLayerComp),
    SpriteExtrude(SpriteExtrudeComp),
    CharacterController(CharacterControllerComp),
    TriggerVolume(TriggerVolumeComp),
    NavGrid(NavGridComp),
    NavAgent(NavAgentComp),
    AudioListener(AudioListenerComp),
    AudioSource(AudioSourceComp),
    AudioRoom(AudioRoomComp),
    AudioBank(AudioBankComp),
}

impl ComponentData {
    pub fn kind(&self) -> ComponentKind {
        match self {
            ComponentData::SplatAssetRef(_) => ComponentKind::SplatAssetRef,
            ComponentData::ProceduralSdf(_) => ComponentKind::ProceduralSdf,
            ComponentData::CsgGroup(_) => ComponentKind::CsgGroup,
            ComponentData::ParticleVolume(_) => ComponentKind::ParticleVolume,
            ComponentData::ClothSheet(_) => ComponentKind::ClothSheet,
            ComponentData::PixelMaterial(_) => ComponentKind::PixelMaterial,
            ComponentData::ProceduralAnim(_) => ComponentKind::ProceduralAnim,
            ComponentData::MpmBody(_) => ComponentKind::MpmBody,
            ComponentData::ForceField(_) => ComponentKind::ForceField,
            ComponentData::DirectionalLight(_) => ComponentKind::DirectionalLight,
            ComponentData::PointLight(_) => ComponentKind::PointLight,
            ComponentData::SpotLight(_) => ComponentKind::SpotLight,
            ComponentData::RectLight(_) => ComponentKind::RectLight,
            ComponentData::SkyLight(_) => ComponentKind::SkyLight,
            ComponentData::Camera(_) => ComponentKind::Camera,
            ComponentData::AbilitySystem(_) => ComponentKind::AbilitySystem,
            ComponentData::Script(_) => ComponentKind::Script,
            ComponentData::Skeleton(_) => ComponentKind::Skeleton,
            ComponentData::AnimPlayer(_) => ComponentKind::AnimPlayer,
            ComponentData::BoneSocket(_) => ComponentKind::BoneSocket,
            ComponentData::Terrain(_) => ComponentKind::Terrain,
            ComponentData::PcgWorld(_) => ComponentKind::PcgWorld,
            ComponentData::EnvironmentField(_) => ComponentKind::EnvironmentField,
            ComponentData::DestructibleVoxel(_) => ComponentKind::DestructibleVoxel,
            ComponentData::SplatPaintLayer(_) => ComponentKind::SplatPaintLayer,
            ComponentData::SpriteExtrude(_) => ComponentKind::SpriteExtrude,
            ComponentData::CharacterController(_) => ComponentKind::CharacterController,
            ComponentData::TriggerVolume(_) => ComponentKind::TriggerVolume,
            ComponentData::NavGrid(_) => ComponentKind::NavGrid,
            ComponentData::NavAgent(_) => ComponentKind::NavAgent,
            ComponentData::AudioListener(_) => ComponentKind::AudioListener,
            ComponentData::AudioSource(_) => ComponentKind::AudioSource,
            ComponentData::AudioRoom(_) => ComponentKind::AudioRoom,
            ComponentData::AudioBank(_) => ComponentKind::AudioBank,
        }
    }

    pub fn default_for(kind: ComponentKind) -> Self {
        match kind {
            ComponentKind::SplatAssetRef => ComponentData::SplatAssetRef(SplatAssetRefComp::default()),
            ComponentKind::ProceduralSdf => ComponentData::ProceduralSdf(ProceduralSdfComp::default()),
            ComponentKind::CsgGroup => ComponentData::CsgGroup(CsgGroupComp::default()),
            ComponentKind::ParticleVolume => ComponentData::ParticleVolume(ParticleVolumeComp::default()),
            ComponentKind::ClothSheet => ComponentData::ClothSheet(ClothSheetComp::default()),
            ComponentKind::PixelMaterial => ComponentData::PixelMaterial(PixelMaterialComp::default()),
            ComponentKind::ProceduralAnim => ComponentData::ProceduralAnim(ProceduralAnimComp::default()),
            ComponentKind::MpmBody => ComponentData::MpmBody(MpmBodyComp::default()),
            ComponentKind::ForceField => ComponentData::ForceField(ForceFieldComp {
                kind: ForceFieldKind::Wind,
                strength: 6.0,
                radius: 4.0,
                direction: [1.0, 0.0, 0.0],
                enabled: true,
            }),
            ComponentKind::DirectionalLight => {
                ComponentData::DirectionalLight(DirectionalLightComp::default())
            }
            ComponentKind::PointLight => ComponentData::PointLight(PointLightComp::default()),
            ComponentKind::SpotLight => ComponentData::SpotLight(SpotLightComp::default()),
            ComponentKind::RectLight => ComponentData::RectLight(RectLightComp::default()),
            ComponentKind::SkyLight => ComponentData::SkyLight(SkyLightComp::default()),
            ComponentKind::Camera => ComponentData::Camera(CameraComp::default()),
            ComponentKind::AbilitySystem => {
                ComponentData::AbilitySystem(AbilitySystemComp::combat_starter(100.0, 100.0, 20.0))
            }
            ComponentKind::Script => ComponentData::Script(ScriptComp::default()),
            ComponentKind::Skeleton => ComponentData::Skeleton(SkeletonComp::default()),
            ComponentKind::AnimPlayer => ComponentData::AnimPlayer(AnimPlayerComp::default()),
            ComponentKind::BoneSocket => ComponentData::BoneSocket(BoneSocketComp::default()),
            ComponentKind::Terrain => ComponentData::Terrain(TerrainComp::default()),
            ComponentKind::PcgWorld => ComponentData::PcgWorld(PcgWorldComp::default()),
            ComponentKind::EnvironmentField => {
                ComponentData::EnvironmentField(EnvironmentFieldComp::default())
            }
            ComponentKind::DestructibleVoxel => {
                ComponentData::DestructibleVoxel(DestructibleVoxelComp::default())
            }
            ComponentKind::SplatPaintLayer => {
                ComponentData::SplatPaintLayer(SplatPaintLayerComp::default())
            }
            ComponentKind::SpriteExtrude => {
                ComponentData::SpriteExtrude(SpriteExtrudeComp::default())
            }
            ComponentKind::CharacterController => {
                ComponentData::CharacterController(CharacterControllerComp::default())
            }
            ComponentKind::TriggerVolume => {
                ComponentData::TriggerVolume(TriggerVolumeComp::default())
            }
            ComponentKind::NavGrid => ComponentData::NavGrid(NavGridComp::default()),
            ComponentKind::NavAgent => ComponentData::NavAgent(NavAgentComp::default()),
            ComponentKind::AudioListener => {
                ComponentData::AudioListener(AudioListenerComp::default())
            }
            ComponentKind::AudioSource => ComponentData::AudioSource(AudioSourceComp::default()),
            ComponentKind::AudioRoom => ComponentData::AudioRoom(AudioRoomComp::default()),
            ComponentKind::AudioBank => ComponentData::AudioBank(AudioBankComp::default()),
        }
    }
}

/// Central static component registry providing single-source-of-truth reflection across ECS, CLI, and Editor.
/// `type_id` matches the canonical `ComponentData` serde `"type"` tag verbatim.
pub const COMPONENT_REGISTRY: &[ComponentMeta] = &[
    ComponentMeta {
        kind: ComponentKind::SplatAssetRef,
        type_id: "splat_asset_ref",
        display_name: "Splat Asset",
        icon: "📦",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::ProceduralSdf,
        type_id: "procedural_sdf",
        display_name: "Procedural SDF",
        icon: "◆",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::CsgGroup,
        type_id: "csg_group",
        display_name: "CSG Group",
        icon: "🧩",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::ParticleVolume,
        type_id: "particle_volume",
        display_name: "Particle Volume",
        icon: "✦",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::ClothSheet,
        type_id: "cloth_sheet",
        display_name: "Cloth Sheet",
        icon: "⚑",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::PixelMaterial,
        type_id: "pixel_material",
        display_name: "Pixel Material",
        icon: "🎨",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::ProceduralAnim,
        type_id: "procedural_anim",
        display_name: "Procedural Anim",
        icon: "✨",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::MpmBody,
        type_id: "mpm_body",
        display_name: "MPM Physics Body",
        icon: "⚛",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::ForceField,
        type_id: "force_field",
        display_name: "Force Field",
        icon: "〰",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::DirectionalLight,
        type_id: "directional_light",
        display_name: "Directional Light",
        icon: "☀",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::PointLight,
        type_id: "point_light",
        display_name: "Point Light",
        icon: "💡",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::SpotLight,
        type_id: "spot_light",
        display_name: "Spot Light",
        icon: "🔦",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::RectLight,
        type_id: "rect_light",
        display_name: "Rect Light",
        icon: "▭",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::SkyLight,
        type_id: "sky_light",
        display_name: "Sky Light",
        icon: "☁",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::Camera,
        type_id: "camera",
        display_name: "Camera",
        icon: "📷",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::AbilitySystem,
        type_id: "ability_system",
        display_name: "Ability System (GAS)",
        icon: "⚡",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::Script,
        type_id: "script",
        display_name: "Luau Script",
        icon: "📜",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::Skeleton,
        type_id: "skeleton",
        display_name: "Skeleton Rig",
        icon: "🦴",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::AnimPlayer,
        type_id: "anim_player",
        display_name: "Animation Player",
        icon: "🎬",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::BoneSocket,
        type_id: "bone_socket",
        display_name: "Bone Socket",
        icon: "📌",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::Terrain,
        type_id: "terrain",
        display_name: "Terrain",
        icon: "🏔",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::PcgWorld,
        type_id: "pcg_world",
        display_name: "PCG World Compiler",
        icon: "🌍",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::EnvironmentField,
        type_id: "environment_field",
        display_name: "Environment Chemistry",
        icon: "🔥",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::DestructibleVoxel,
        type_id: "destructible_voxel",
        display_name: "Destructible Voxels",
        icon: "🧱",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::SplatPaintLayer,
        type_id: "splat_paint_layer",
        display_name: "Splat Paint Layer",
        icon: "🖌",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::SpriteExtrude,
        type_id: "sprite_extrude",
        display_name: "2D Sprite Extrude",
        icon: "🗡",
        triggers_asset_rebuild: true,
    },
    ComponentMeta {
        kind: ComponentKind::CharacterController,
        type_id: "character_controller",
        display_name: "Character Controller",
        icon: "🏃",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::TriggerVolume,
        type_id: "trigger_volume",
        display_name: "Trigger Volume",
        icon: "⚡",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::NavGrid,
        type_id: "nav_grid",
        display_name: "2.5D NavGrid",
        icon: "🧭",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::NavAgent,
        type_id: "nav_agent",
        display_name: "Nav Agent",
        icon: "🤖",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::AudioListener,
        type_id: "audio_listener",
        display_name: "Audio Listener",
        icon: "👂",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::AudioSource,
        type_id: "audio_source",
        display_name: "Audio Source",
        icon: "🔊",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::AudioRoom,
        type_id: "audio_room",
        display_name: "Audio Room / Portal",
        icon: "🏛",
        triggers_asset_rebuild: false,
    },
    ComponentMeta {
        kind: ComponentKind::AudioBank,
        type_id: "audio_bank",
        display_name: "Audio Bank & Mixer",
        icon: "🎚",
        triggers_asset_rebuild: false,
    },
];

pub fn component_meta(kind: ComponentKind) -> &'static ComponentMeta {
    COMPONENT_REGISTRY
        .iter()
        .find(|m| m.kind == kind)
        .expect("every ComponentKind must be registered in COMPONENT_REGISTRY")
}

impl EntityBlueprint {
    /// Export all attached components as a clean tagged `Vec<ComponentData>`.
    pub fn to_components(&self) -> Vec<ComponentData> {
        let mut out = Vec::new();
        if let Some(ref c) = self.splat_asset {
            out.push(ComponentData::SplatAssetRef(c.clone()));
        }
        if let Some(ref c) = self.sdf {
            out.push(ComponentData::ProceduralSdf(c.clone()));
        }
        if let Some(ref c) = self.csg_group {
            out.push(ComponentData::CsgGroup(c.clone()));
        }
        if let Some(ref c) = self.particle_volume {
            out.push(ComponentData::ParticleVolume(c.clone()));
        }
        if let Some(ref c) = self.cloth {
            out.push(ComponentData::ClothSheet(c.clone()));
        }
        if let Some(ref c) = self.material {
            out.push(ComponentData::PixelMaterial(c.clone()));
        }
        if let Some(c) = self.anim {
            out.push(ComponentData::ProceduralAnim(c));
        }
        if let Some(ref c) = self.mpm_body {
            out.push(ComponentData::MpmBody(c.clone()));
        }
        if let Some(ref c) = self.force_field {
            out.push(ComponentData::ForceField(c.clone()));
        }
        if let Some(ref c) = self.directional_light {
            out.push(ComponentData::DirectionalLight(c.clone()));
        }
        if let Some(ref c) = self.point_light {
            out.push(ComponentData::PointLight(c.clone()));
        }
        if let Some(ref c) = self.spot_light {
            out.push(ComponentData::SpotLight(c.clone()));
        }
        if let Some(ref c) = self.rect_light {
            out.push(ComponentData::RectLight(c.clone()));
        }
        if let Some(ref c) = self.sky_light {
            out.push(ComponentData::SkyLight(c.clone()));
        }
        if let Some(ref c) = self.camera {
            out.push(ComponentData::Camera(c.clone()));
        }
        if let Some(ref c) = self.ability_system {
            out.push(ComponentData::AbilitySystem(c.clone()));
        }
        if let Some(ref c) = self.script {
            out.push(ComponentData::Script(c.clone()));
        }
        if let Some(ref c) = self.skeleton {
            out.push(ComponentData::Skeleton(c.clone()));
        }
        if let Some(ref c) = self.anim_player {
            out.push(ComponentData::AnimPlayer(c.clone()));
        }
        if let Some(ref c) = self.bone_socket {
            out.push(ComponentData::BoneSocket(c.clone()));
        }
        if let Some(ref c) = self.terrain {
            out.push(ComponentData::Terrain(c.clone()));
        }
        if let Some(ref c) = self.pcg_world {
            out.push(ComponentData::PcgWorld(c.clone()));
        }
        if let Some(ref c) = self.environment_field {
            out.push(ComponentData::EnvironmentField(c.clone()));
        }
        if let Some(ref c) = self.destructible_voxel {
            out.push(ComponentData::DestructibleVoxel(c.clone()));
        }
        if let Some(ref c) = self.splat_paint_layer {
            out.push(ComponentData::SplatPaintLayer(c.clone()));
        }
        if let Some(ref c) = self.sprite_extrude {
            out.push(ComponentData::SpriteExtrude(c.clone()));
        }
        if let Some(ref c) = self.character_controller {
            out.push(ComponentData::CharacterController(c.clone()));
        }
        if let Some(ref c) = self.trigger_volume {
            out.push(ComponentData::TriggerVolume(c.clone()));
        }
        if let Some(ref c) = self.nav_grid {
            out.push(ComponentData::NavGrid(c.clone()));
        }
        if let Some(ref c) = self.nav_agent {
            out.push(ComponentData::NavAgent(c.clone()));
        }
        if let Some(ref c) = self.audio_listener {
            out.push(ComponentData::AudioListener(c.clone()));
        }
        if let Some(ref c) = self.audio_source {
            out.push(ComponentData::AudioSource(c.clone()));
        }
        if let Some(ref c) = self.audio_room {
            out.push(ComponentData::AudioRoom(c.clone()));
        }
        if let Some(ref c) = self.audio_bank {
            out.push(ComponentData::AudioBank(c.clone()));
        }
        out
    }

    /// Apply a list of tagged `ComponentData` items onto this blueprint (used for dynamic scene loading).
    pub fn apply_components(&mut self, comps: impl IntoIterator<Item = ComponentData>) {
        for c in comps {
            match c {
                ComponentData::SplatAssetRef(v) => self.splat_asset = Some(v),
                ComponentData::ProceduralSdf(v) => self.sdf = Some(v),
                ComponentData::CsgGroup(v) => self.csg_group = Some(v),
                ComponentData::ParticleVolume(v) => self.particle_volume = Some(v),
                ComponentData::ClothSheet(v) => self.cloth = Some(v),
                ComponentData::PixelMaterial(v) => self.material = Some(v),
                ComponentData::ProceduralAnim(v) => self.anim = Some(v),
                ComponentData::MpmBody(v) => self.mpm_body = Some(v),
                ComponentData::ForceField(v) => self.force_field = Some(v),
                ComponentData::DirectionalLight(v) => self.directional_light = Some(v),
                ComponentData::PointLight(v) => self.point_light = Some(v),
                ComponentData::SpotLight(v) => self.spot_light = Some(v),
                ComponentData::RectLight(v) => self.rect_light = Some(v),
                ComponentData::SkyLight(v) => self.sky_light = Some(v),
                ComponentData::Camera(v) => self.camera = Some(v),
                ComponentData::AbilitySystem(v) => self.ability_system = Some(v),
                ComponentData::Script(v) => self.script = Some(v),
                ComponentData::Skeleton(v) => self.skeleton = Some(v),
                ComponentData::AnimPlayer(v) => self.anim_player = Some(v),
                ComponentData::BoneSocket(v) => self.bone_socket = Some(v),
                ComponentData::Terrain(v) => self.terrain = Some(v),
                ComponentData::PcgWorld(v) => self.pcg_world = Some(v),
                ComponentData::EnvironmentField(v) => self.environment_field = Some(v),
                ComponentData::DestructibleVoxel(v) => self.destructible_voxel = Some(v),
                ComponentData::SplatPaintLayer(v) => self.splat_paint_layer = Some(v),
                ComponentData::SpriteExtrude(v) => self.sprite_extrude = Some(v),
                ComponentData::CharacterController(v) => self.character_controller = Some(v),
                ComponentData::TriggerVolume(v) => self.trigger_volume = Some(v),
                ComponentData::NavGrid(v) => self.nav_grid = Some(v),
                ComponentData::NavAgent(v) => self.nav_agent = Some(v),
                ComponentData::AudioListener(v) => self.audio_listener = Some(v),
                ComponentData::AudioSource(v) => self.audio_source = Some(v),
                ComponentData::AudioRoom(v) => self.audio_room = Some(v),
                ComponentData::AudioBank(v) => self.audio_bank = Some(v),
            }
        }
    }
}

impl EntityPatch {
    /// Construct an `EntityPatch` that sets one component dynamically via `ComponentData`.
    pub fn set_component(data: ComponentData) -> Self {
        let mut p = Self::default();
        match data {
            ComponentData::SplatAssetRef(v) => p.splat_asset = Some(Some(v)),
            ComponentData::ProceduralSdf(v) => p.sdf = Some(Some(v)),
            ComponentData::CsgGroup(v) => p.csg_group = Some(Some(v)),
            ComponentData::ParticleVolume(v) => p.particle_volume = Some(Some(v)),
            ComponentData::ClothSheet(v) => p.cloth = Some(Some(v)),
            ComponentData::PixelMaterial(v) => p.material = Some(Some(v)),
            ComponentData::ProceduralAnim(v) => p.anim = Some(Some(v)),
            ComponentData::MpmBody(v) => p.mpm_body = Some(Some(v)),
            ComponentData::ForceField(v) => p.force_field = Some(Some(v)),
            ComponentData::DirectionalLight(v) => p.directional_light = Some(Some(v)),
            ComponentData::PointLight(v) => p.point_light = Some(Some(v)),
            ComponentData::SpotLight(v) => p.spot_light = Some(Some(v)),
            ComponentData::RectLight(v) => p.rect_light = Some(Some(v)),
            ComponentData::SkyLight(v) => p.sky_light = Some(Some(v)),
            ComponentData::Camera(v) => p.camera = Some(Some(v)),
            ComponentData::AbilitySystem(v) => p.ability_system = Some(Some(v)),
            ComponentData::Script(v) => p.script = Some(Some(v)),
            ComponentData::Skeleton(v) => p.skeleton = Some(Some(v)),
            ComponentData::AnimPlayer(v) => p.anim_player = Some(Some(v)),
            ComponentData::BoneSocket(v) => p.bone_socket = Some(Some(v)),
            ComponentData::Terrain(v) => p.terrain = Some(Some(v)),
            ComponentData::PcgWorld(v) => p.pcg_world = Some(Some(v)),
            ComponentData::EnvironmentField(v) => p.environment_field = Some(Some(v)),
            ComponentData::DestructibleVoxel(v) => p.destructible_voxel = Some(Some(v)),
            ComponentData::SplatPaintLayer(v) => p.splat_paint_layer = Some(Some(v)),
            ComponentData::SpriteExtrude(v) => p.sprite_extrude = Some(Some(v)),
            ComponentData::CharacterController(v) => p.character_controller = Some(Some(v)),
            ComponentData::TriggerVolume(v) => p.trigger_volume = Some(Some(v)),
            ComponentData::NavGrid(v) => p.nav_grid = Some(Some(v)),
            ComponentData::NavAgent(v) => p.nav_agent = Some(Some(v)),
            ComponentData::AudioListener(v) => p.audio_listener = Some(Some(v)),
            ComponentData::AudioSource(v) => p.audio_source = Some(Some(v)),
            ComponentData::AudioRoom(v) => p.audio_room = Some(Some(v)),
            ComponentData::AudioBank(v) => p.audio_bank = Some(Some(v)),
        }
        p
    }

    /// Construct an `EntityPatch` that removes one component dynamically via `ComponentKind`.
    pub fn remove_component(kind: ComponentKind) -> Self {
        let mut p = Self::default();
        match kind {
            ComponentKind::SplatAssetRef => p.splat_asset = Some(None),
            ComponentKind::ProceduralSdf => p.sdf = Some(None),
            ComponentKind::CsgGroup => p.csg_group = Some(None),
            ComponentKind::ParticleVolume => p.particle_volume = Some(None),
            ComponentKind::ClothSheet => p.cloth = Some(None),
            ComponentKind::PixelMaterial => p.material = Some(None),
            ComponentKind::ProceduralAnim => p.anim = Some(None),
            ComponentKind::MpmBody => p.mpm_body = Some(None),
            ComponentKind::ForceField => p.force_field = Some(None),
            ComponentKind::DirectionalLight => p.directional_light = Some(None),
            ComponentKind::PointLight => p.point_light = Some(None),
            ComponentKind::SpotLight => p.spot_light = Some(None),
            ComponentKind::RectLight => p.rect_light = Some(None),
            ComponentKind::SkyLight => p.sky_light = Some(None),
            ComponentKind::Camera => p.camera = Some(None),
            ComponentKind::AbilitySystem => p.ability_system = Some(None),
            ComponentKind::Script => p.script = Some(None),
            ComponentKind::Skeleton => p.skeleton = Some(None),
            ComponentKind::AnimPlayer => p.anim_player = Some(None),
            ComponentKind::BoneSocket => p.bone_socket = Some(None),
            ComponentKind::Terrain => p.terrain = Some(None),
            ComponentKind::PcgWorld => p.pcg_world = Some(None),
            ComponentKind::EnvironmentField => p.environment_field = Some(None),
            ComponentKind::DestructibleVoxel => p.destructible_voxel = Some(None),
            ComponentKind::SplatPaintLayer => p.splat_paint_layer = Some(None),
            ComponentKind::SpriteExtrude => p.sprite_extrude = Some(None),
            ComponentKind::CharacterController => p.character_controller = Some(None),
            ComponentKind::TriggerVolume => p.trigger_volume = Some(None),
            ComponentKind::NavGrid => p.nav_grid = Some(None),
            ComponentKind::NavAgent => p.nav_agent = Some(None),
            ComponentKind::AudioListener => p.audio_listener = Some(None),
            ComponentKind::AudioSource => p.audio_source = Some(None),
            ComponentKind::AudioRoom => p.audio_room = Some(None),
            ComponentKind::AudioBank => p.audio_bank = Some(None),
        }
        p
    }
}
