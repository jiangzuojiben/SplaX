use engine_core::render_ext::VideoSourceKind;
use engine_core::render_settings::{AnimMode, AssetId};
use glam::{EulerRot, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Stable persistent entity identifier surviving Edit<->Play snapshots, serialization, and CLI/RPC calls.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct EntityId(pub u64);

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Name(pub String);

/// Local activation state of a scene node (like Unity `GameObject.activeSelf`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Active(pub bool);

impl Default for Active {
    fn default() -> Self {
        Self(true)
    }
}

/// Hierarchy-cascaded activation state (`self.active && parent.effective_active`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EffectiveActive(pub bool);

impl Default for EffectiveActive {
    fn default() -> Self {
        Self(true)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct Tags(pub Vec<String>);

impl Tags {
    pub fn has(&self, tag: &str) -> bool {
        self.0.iter().any(|t| t.eq_ignore_ascii_case(tag))
    }
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Transform {
    pub pos: [f32; 3],
    pub rot_deg: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl Transform {
    pub fn to_mat4(&self) -> Mat4 {
        let q = Quat::from_euler(
            EulerRot::YXZ,
            self.rot_deg[1].to_radians(),
            self.rot_deg[0].to_radians(),
            self.rot_deg[2].to_radians(),
        );
        Mat4::from_scale_rotation_translation(Vec3::from(self.scale), q, Vec3::from(self.pos))
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct GlobalTransform(pub Mat4);

#[derive(Copy, Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Parent(pub EntityId);

#[derive(Clone, Debug, Default)]
pub struct Children(pub Vec<EntityId>);

// ─────────────────────────── Closed-Source Game Extensibility Components ───────────────────────────

/// Open user-defined data bag allowing closed-source game developers & Luau scripts to attach
/// arbitrary structured state (inventory, quest flags, AI blackboard, dialogue IDs) to any entity
/// without modifying or recompiling Rust engine binaries.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CustomDataComp {
    #[serde(default)]
    pub values: BTreeMap<String, serde_json::Value>,
}

/// Prefab instantiation reference (`res://prefabs/enemy.prefab.ron`) with per-instance field overrides.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PrefabRefComp {
    pub source_uri: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub overrides: BTreeMap<String, serde_json::Value>,
}

fn default_layer_bits() -> u32 {
    0x0000_0001
}
fn default_mask_bits() -> u32 {
    0xFFFF_FFFF
}
fn default_true() -> bool {
    true
}

/// Explicit collision & nav-solid layer configuration (replaces ad-hoc `"non_solid"` / `"trigger_marker"` string tags).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ColliderLayerComp {
    #[serde(default = "default_layer_bits")]
    pub layer_bits: u32,
    #[serde(default = "default_mask_bits")]
    pub mask_bits: u32,
    #[serde(default = "default_true")]
    pub solid: bool,
    #[serde(default)]
    pub trigger_only: bool,
    #[serde(default = "default_true")]
    pub affects_nav: bool,
}

impl Default for ColliderLayerComp {
    fn default() -> Self {
        Self {
            layer_bits: default_layer_bits(),
            mask_bits: default_mask_bits(),
            solid: true,
            trigger_only: false,
            affects_nav: true,
        }
    }
}

// ─────────────────────────── Core Geometry / Asset / Scene POD Components ───────────────────────────

fn default_stylize_pixel() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SplatAssetRefComp {
    #[serde(default)]
    pub asset: AssetId,
    #[serde(default)]
    pub source_uri: Option<String>,
    #[serde(default)]
    pub import_res: Option<f32>,
    #[serde(default)]
    pub max_splats: Option<u32>,
    #[serde(default = "default_stylize_pixel")]
    pub stylize_pixel: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord_system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_texture_dim: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_detail: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bake_double_sided: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_outline_groups: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize_extent: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up_axis: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anisotropic_fit: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix_winding: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recompute_normals: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignore_normal_map: Option<bool>,
    /// Optional explicit override to exclude this asset from GI bounds & Surfel GI injection
    /// (e.g. celestial/skybox/horizon backdrop meshes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude_from_gi: Option<bool>,
    /// Optional explicit override to exclude this asset from opaque/RT shadow casting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude_from_shadows: Option<bool>,
}

impl Default for SplatAssetRefComp {
    fn default() -> Self {
        Self {
            asset: AssetId::default(),
            source_uri: None,
            import_res: None,
            max_splats: None,
            stylize_pixel: true,
            coord_system: None,
            max_texture_dim: None,
            adaptive_detail: None,
            bake_double_sided: None,
            material_outline_groups: None,
            unit_scale: None,
            normalize_extent: None,
            pivot_mode: None,
            up_axis: None,
            anisotropic_fit: None,
            fix_winding: None,
            recompute_normals: None,
            ignore_normal_map: None,
            exclude_from_gi: None,
            exclude_from_shadows: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct CsgGroupComp {
    #[serde(default)]
    pub resolution: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ParticleVolumeComp {
    pub half_extents: [f32; 3],
    pub count: usize,
    pub radius: f32,
    #[serde(default)]
    pub seed: u32,
}

impl Default for ParticleVolumeComp {
    fn default() -> Self {
        Self {
            half_extents: [0.5, 0.35, 0.5],
            count: 250,
            radius: 0.08,
            seed: 42,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum ClothPinMode {
    None,
    #[default]
    TopEdge,
    TopCorners,
    LeftEdge,
}

fn default_stiff() -> f32 {
    0.85
}
fn default_bend() -> f32 {
    0.25
}
fn default_tear() -> f32 {
    2.5
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ClothSheetComp {
    pub cols: u32,
    pub rows: u32,
    pub spacing: f32,
    #[serde(default)]
    pub pin_mode: ClothPinMode,
    #[serde(default = "default_stiff")]
    pub stretch_stiffness: f32,
    #[serde(default = "default_bend")]
    pub bend_stiffness: f32,
    #[serde(default = "default_tear")]
    pub tear_stretch_ratio: f32,
}

impl Default for ClothSheetComp {
    fn default() -> Self {
        Self {
            cols: 12,
            rows: 10,
            spacing: 0.11,
            pin_mode: ClothPinMode::TopEdge,
            stretch_stiffness: default_stiff(),
            bend_stiffness: default_bend(),
            tear_stretch_ratio: default_tear(),
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProceduralAnimComp {
    #[serde(default)]
    pub mode: AnimMode,
    #[serde(default)]
    pub speed: f32,
    #[serde(default)]
    pub range: f32,
}

// ─────────────────────────── Physics POD Components ───────────────────────────

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum MpmMaterialKind {
    #[default]
    Elastic = 0,
    Fluid = 1,
    Sand = 2,
    Snow = 3,
    DynamicRigid = 4,
    KinematicRigid = 5,
    Cloth = 6,
    Smoke = 7,
}

fn default_youngs() -> f32 {
    1200.0
}
fn default_poissons() -> f32 {
    0.28
}
fn default_density() -> f32 {
    1.0
}
fn default_yield_c() -> f32 {
    0.025
}
fn default_yield_s() -> f32 {
    0.0075
}
fn default_friction() -> f32 {
    35.0
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MpmBodyComp {
    pub material: MpmMaterialKind,
    #[serde(default = "default_youngs")]
    pub youngs_modulus: f32,
    #[serde(default = "default_poissons")]
    pub poissons_ratio: f32,
    #[serde(default = "default_density")]
    pub density: f32,
    #[serde(default = "default_yield_c")]
    pub yield_compress: f32,
    #[serde(default = "default_yield_s")]
    pub yield_stretch: f32,
    #[serde(default = "default_friction")]
    pub friction_angle_deg: f32,
    #[serde(default = "default_true")]
    pub fill_interior: bool,
    #[serde(default)]
    pub initial_velocity: [f32; 3],
    #[serde(default)]
    pub initial_angular_velocity: [f32; 3],
    #[serde(default)]
    pub kinematic_vel: [f32; 3],
    #[serde(default)]
    pub kinematic_osc_amp: [f32; 3],
    #[serde(default)]
    pub kinematic_osc_freq: f32,
}

impl Default for MpmBodyComp {
    fn default() -> Self {
        Self {
            material: MpmMaterialKind::Elastic,
            youngs_modulus: default_youngs(),
            poissons_ratio: default_poissons(),
            density: default_density(),
            yield_compress: default_yield_c(),
            yield_stretch: default_yield_s(),
            friction_angle_deg: default_friction(),
            fill_interior: true,
            initial_velocity: [0.0; 3],
            initial_angular_velocity: [0.0; 3],
            kinematic_vel: [0.0; 3],
            kinematic_osc_amp: [0.0; 3],
            kinematic_osc_freq: 0.0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum ForceFieldKind {
    #[default]
    Wind,
    Vortex,
    RadialExplosion,
    GravityZone,
}

fn default_dir() -> [f32; 3] {
    [1.0, 0.0, 0.0]
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ForceFieldComp {
    pub kind: ForceFieldKind,
    pub strength: f32,
    pub radius: f32,
    #[serde(default = "default_dir")]
    pub direction: [f32; 3],
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for ForceFieldComp {
    fn default() -> Self {
        Self {
            kind: ForceFieldKind::Wind,
            strength: 8.0,
            radius: 10.0,
            direction: default_dir(),
            enabled: true,
        }
    }
}

// ─────────────────────────── Lighting & Camera Components ───────────────────────────

fn default_light_color() -> [f32; 3] {
    [1.0, 0.96, 0.88]
}
fn default_light_intensity() -> f32 {
    0.88
}
fn default_light_ambient() -> f32 {
    0.34
}
fn default_shadow_bias() -> f32 {
    0.0025
}
fn default_normal_bias() -> f32 {
    0.045
}
fn default_cascades() -> u8 {
    2
}
fn default_cookie_scale() -> [f32; 2] {
    [0.08, 0.08]
}
fn default_cookie_strength() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DirectionalLightComp {
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_light_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_ambient")]
    pub ambient: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default = "default_shadow_bias")]
    pub shadow_bias: f32,
    #[serde(default = "default_normal_bias")]
    pub normal_bias: f32,
    #[serde(default = "default_cascades")]
    pub cascade_count: u8,
    #[serde(default)]
    pub cookie_uri: String,
    #[serde(default = "default_cookie_scale")]
    pub cookie_scale: [f32; 2],
    #[serde(default)]
    pub cookie_scroll: [f32; 2],
    #[serde(default)]
    pub cookie_rotation_deg: f32,
    #[serde(default = "default_cookie_strength")]
    pub cookie_strength: f32,
    #[serde(default)]
    pub pcss_light_size: Option<f32>,
}

impl Default for DirectionalLightComp {
    fn default() -> Self {
        Self {
            color: default_light_color(),
            intensity: default_light_intensity(),
            ambient: default_light_ambient(),
            enabled: true,
            cast_shadows: true,
            shadow_bias: default_shadow_bias(),
            normal_bias: default_normal_bias(),
            cascade_count: default_cascades(),
            cookie_uri: String::new(),
            cookie_scale: default_cookie_scale(),
            cookie_scroll: [0.0, 0.0],
            cookie_rotation_deg: 0.0,
            cookie_strength: default_cookie_strength(),
            pcss_light_size: None,
        }
    }
}

fn default_point_intensity() -> f32 {
    4.0
}
fn default_light_radius() -> f32 {
    6.0
}
fn default_source_radius() -> f32 {
    0.15
}
fn default_falloff_exp() -> f32 {
    2.0
}
fn default_spot_inner() -> f32 {
    18.0
}
fn default_spot_outer() -> f32 {
    36.0
}
fn default_rect_dim() -> f32 {
    1.2
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PointLightComp {
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_point_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default = "default_source_radius")]
    pub source_radius: f32,
    #[serde(default = "default_falloff_exp")]
    pub falloff_exponent: f32,
    #[serde(default = "default_true")]
    pub use_inverse_squared: bool,
    #[serde(default)]
    pub cast_shadows: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for PointLightComp {
    fn default() -> Self {
        Self {
            color: [1.0, 0.85, 0.65],
            intensity: default_point_intensity(),
            radius: default_light_radius(),
            source_radius: default_source_radius(),
            falloff_exponent: default_falloff_exp(),
            use_inverse_squared: true,
            cast_shadows: false,
            enabled: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SpotLightComp {
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_point_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default = "default_source_radius")]
    pub source_radius: f32,
    #[serde(default = "default_spot_inner")]
    pub inner_cone_deg: f32,
    #[serde(default = "default_spot_outer")]
    pub outer_cone_deg: f32,
    #[serde(default = "default_falloff_exp")]
    pub falloff_exponent: f32,
    #[serde(default = "default_true")]
    pub use_inverse_squared: bool,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    /// Optional Gobo / Cookie texture URI (`dyn://<slot>` or VFS image/video path).
    #[serde(default)]
    pub cookie_uri: String,
    /// Gobo projection rotation in degrees around the spot emission axis.
    #[serde(default)]
    pub cookie_rotation_deg: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for SpotLightComp {
    fn default() -> Self {
        Self {
            color: [1.0, 0.94, 0.82],
            intensity: 6.0,
            radius: 10.0,
            source_radius: default_source_radius(),
            inner_cone_deg: default_spot_inner(),
            outer_cone_deg: default_spot_outer(),
            falloff_exponent: default_falloff_exp(),
            use_inverse_squared: true,
            cast_shadows: true,
            cookie_uri: String::new(),
            cookie_rotation_deg: 0.0,
            enabled: true,
        }
    }
}

pub use engine_core::lighting::{AreaLightShadowMode, AreaLightShape};

fn default_tube_radius() -> f32 {
    0.08
}
fn default_barn_door_angle() -> f32 {
    88.0
}
fn default_area_voxel_shadow() -> f32 {
    0.85
}
fn default_area_uv_scale() -> [f32; 2] {
    [1.0, 1.0]
}
fn default_camera_vis_scale() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RectLightComp {
    #[serde(default)]
    pub shape: AreaLightShape,
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_point_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default = "default_rect_dim")]
    pub width: f32,
    #[serde(default = "default_rect_dim")]
    pub height: f32,
    #[serde(default = "default_tube_radius")]
    pub tube_radius: f32,
    #[serde(default = "default_barn_door_angle")]
    pub barn_door_angle_deg: f32,
    #[serde(default)]
    pub barn_door_length: f32,
    #[serde(default)]
    pub two_sided: bool,
    #[serde(default)]
    pub cast_shadows: bool,
    #[serde(default)]
    pub shadow_mode: AreaLightShadowMode,
    #[serde(default = "default_area_voxel_shadow")]
    pub voxel_shadow_strength: f32,
    /// Optional 2D texture/video/RTT URI (`dyn://<slot>`, `.png`/`.jpg`/`.webp`/`.mp4`).
    /// When empty on an entity that also has `VideoSourceComp`, auto-binds `dyn://{target_slot}`!
    #[serde(default)]
    pub texture_uri: String,
    #[serde(default = "default_area_uv_scale")]
    pub texture_uv_scale: [f32; 2],
    #[serde(default)]
    pub visible_to_camera: bool,
    #[serde(default = "default_camera_vis_scale")]
    pub camera_visibility_scale: f32,
    #[serde(default)]
    pub softbox_vignette: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for RectLightComp {
    fn default() -> Self {
        Self {
            shape: AreaLightShape::Rect,
            color: [0.92, 0.96, 1.0],
            intensity: default_point_intensity(),
            radius: 8.0,
            width: default_rect_dim(),
            height: default_rect_dim(),
            tube_radius: default_tube_radius(),
            barn_door_angle_deg: default_barn_door_angle(),
            barn_door_length: 0.0,
            two_sided: false,
            cast_shadows: false,
            shadow_mode: AreaLightShadowMode::Auto,
            voxel_shadow_strength: default_area_voxel_shadow(),
            texture_uri: String::new(),
            texture_uv_scale: default_area_uv_scale(),
            visible_to_camera: false,
            camera_visibility_scale: default_camera_vis_scale(),
            softbox_vignette: 0.0,
            enabled: true,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkyLightMode {
    #[default]
    ThreeStopGradient,
    ProceduralAtmosphere,
}

fn default_zenith() -> [f32; 3] {
    [0.24, 0.44, 0.82]
}
fn default_horizon() -> [f32; 3] {
    [0.62, 0.74, 0.92]
}
fn default_ground() -> [f32; 3] {
    [0.18, 0.16, 0.22]
}
fn default_one() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SkyLightComp {
    #[serde(default)]
    pub mode: SkyLightMode,
    #[serde(default = "default_zenith")]
    pub zenith_color: [f32; 3],
    #[serde(default = "default_horizon")]
    pub horizon_color: [f32; 3],
    #[serde(default = "default_ground")]
    pub ground_color: [f32; 3],
    #[serde(default = "default_one")]
    pub intensity: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for SkyLightComp {
    fn default() -> Self {
        Self {
            mode: SkyLightMode::ThreeStopGradient,
            zenith_color: default_zenith(),
            horizon_color: default_horizon(),
            ground_color: default_ground(),
            intensity: 1.0,
            enabled: true,
        }
    }
}

fn default_fov_y_deg() -> f32 {
    38.0
}
fn default_ortho_half_h() -> f32 {
    2.6
}
fn default_cam_near() -> f32 {
    0.1
}
fn default_cam_far() -> f32 {
    200.0
}
fn default_focus_dist() -> f32 {
    9.0
}

fn default_rtt_size() -> [u32; 2] {
    [256, 256]
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CameraComp {
    #[serde(default)]
    pub projection: engine_core::camera::ProjectionMode,
    #[serde(default = "default_fov_y_deg")]
    pub fov_y_deg: f32,
    #[serde(default = "default_ortho_half_h")]
    pub ortho_half_height: f32,
    #[serde(default = "default_cam_near")]
    pub near: f32,
    #[serde(default = "default_cam_far")]
    pub far: f32,
    #[serde(default = "default_focus_dist")]
    pub focus_distance: f32,
    #[serde(default)]
    pub is_primary: bool,
    /// Optional `DynamicTexturePool` slot name for offscreen Render-to-Texture (mirrors, CCTV, portals).
    #[serde(default)]
    pub render_target: Option<String>,
    /// Resolution `[width, height]` when `render_target` is `Some(_)`.
    #[serde(default = "default_rtt_size")]
    pub render_target_size: [u32; 2],
}

impl Default for CameraComp {
    fn default() -> Self {
        Self {
            projection: engine_core::camera::ProjectionMode::Orthographic,
            fov_y_deg: default_fov_y_deg(),
            ortho_half_height: default_ortho_half_h(),
            near: default_cam_near(),
            far: default_cam_far(),
            focus_distance: default_focus_dist(),
            is_primary: true,
            render_target: None,
            render_target_size: default_rtt_size(),
        }
    }
}

// ─────────────────────────── M2 / M3 Extensibility Components (L1 Pure Data) ───────────────────────────

/// Video / animated frame pump writing frames into a named `DynamicTexturePool` slot (`dyn://<target_slot>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VideoSourceComp {
    #[serde(default)]
    pub target_slot: String,
    #[serde(default)]
    pub source: VideoSourceKind,
    #[serde(default = "default_true")]
    pub playing: bool,
    #[serde(default)]
    pub playback_time: f32,
    #[serde(default = "default_one")]
    pub speed: f32,
}

impl Default for VideoSourceComp {
    fn default() -> Self {
        Self {
            target_slot: "video_main".to_string(),
            source: VideoSourceKind::default(),
            playing: true,
            playback_time: 0.0,
            speed: 1.0,
        }
    }
}

/// Attaches a project-level declarative `.rgraph.ron` + `.wgsl` RenderGraph extension to the scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CustomRenderPassComp {
    #[serde(default)]
    pub graph_uri: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub params: BTreeMap<String, Vec<f32>>,
}

impl Default for CustomRenderPassComp {
    fn default() -> Self {
        Self {
            graph_uri: String::new(),
            enabled: true,
            params: BTreeMap::new(),
        }
    }
}

/// Reserves a dynamic writable GPU splat slice for incremental Luau / C-ABI plugin updates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DynamicSplatComp {
    #[serde(default = "default_dyn_splat_cap")]
    pub capacity: u32,
    #[serde(default)]
    pub initial_uri: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_dyn_splat_cap() -> u32 {
    4096
}

impl Default for DynamicSplatComp {
    fn default() -> Self {
        Self {
            capacity: default_dyn_splat_cap(),
            initial_uri: None,
            enabled: true,
        }
    }
}

// ─────────────────────────── Logic Layer Script Component ───────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScriptValue {
    Bool(bool),
    Number(f64),
    String(String),
    Vec3([f32; 3]),
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ScriptComp {
    pub script_path: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, ScriptValue>,
}

impl Default for ScriptComp {
    fn default() -> Self {
        Self {
            script_path: "behaviors/default_actor".to_string(),
            enabled: true,
            params: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_rect_light_json_deserializes_with_defaults() {
        let legacy_json = r#"{
            "color": [1.0, 0.9, 0.8],
            "intensity": 6.5,
            "radius": 10.0,
            "width": 2.0,
            "height": 1.0,
            "cast_shadows": true,
            "enabled": true
        }"#;
        let rl: RectLightComp = serde_json::from_str(legacy_json).expect("legacy RectLightComp JSON must parse");
        assert_eq!(rl.shape, AreaLightShape::Rect);
        assert!(!rl.two_sided);
        assert_eq!(rl.shadow_mode, AreaLightShadowMode::Auto);
        assert!(rl.cast_shadows);
        assert!((rl.width - 2.0).abs() < 1e-5);
        assert!((rl.height - 1.0).abs() < 1e-5);
        assert!((rl.barn_door_angle_deg - 88.0).abs() < 1e-5);
        assert!(rl.texture_uri.is_empty());
        assert_eq!(rl.texture_uv_scale, [1.0, 1.0]);
        assert!(!rl.visible_to_camera);
        assert!((rl.camera_visibility_scale - 1.0).abs() < 1e-5);
        assert!((rl.softbox_vignette - 0.0).abs() < 1e-5);
    }

    #[test]
    fn legacy_spot_light_json_deserializes_with_gobo_defaults() {
        let legacy_json = r#"{
            "color": [1.0, 0.8, 0.6],
            "intensity": 12.0,
            "radius": 15.0,
            "inner_cone_deg": 20.0,
            "outer_cone_deg": 40.0,
            "cast_shadows": true,
            "enabled": true
        }"#;
        let sl: SpotLightComp = serde_json::from_str(legacy_json).expect("legacy SpotLightComp JSON must parse");
        assert!(sl.cookie_uri.is_empty());
        assert!((sl.cookie_rotation_deg - 0.0).abs() < 1e-5);
        assert!(sl.cast_shadows);
        assert!((sl.outer_cone_deg - 40.0).abs() < 1e-5);
    }
}
