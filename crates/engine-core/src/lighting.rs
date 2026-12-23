use glam::Vec3;
use serde::{Deserialize, Serialize};

pub const MAX_LOCAL_LIGHTS: usize = 1024;
pub const MAX_AREA_LIGHTS: usize = 128;
pub const MAX_LOCAL_SHADOW_TILES: usize = 16;
pub const MAX_LOCAL_SHADOW_SLOTS: usize = 96;

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LocalLightKind {
    Point = 0,
    Spot = 1,
    Rect = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AreaLightShape {
    #[default]
    Rect = 0,
    Disk = 1,
    Tube = 2,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AreaLightShadowMode {
    #[default]
    Auto = 0,
    AtlasPcss = 1,
    VoxelCone = 2,
    None = 3,
}

fn default_uv_scale() -> [f32; 2] {
    [1.0, 1.0]
}
fn default_cam_vis_scale() -> f32 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneAreaLight {
    pub shape: AreaLightShape,
    pub position: [f32; 3],
    /// Normalized light emission direction (world-space local `-Z`).
    pub normal: [f32; 3],
    /// Normalized emitter tangent axis (world-space local `+X`).
    pub right: [f32; 3],
    /// Normalized emitter bitangent axis (world-space local `+Y`).
    pub up: [f32; 3],
    pub color_srgb: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    /// Rect width / Disk X diameter / Tube segment length.
    pub width: f32,
    /// Rect height / Disk Y diameter.
    pub height: f32,
    /// Tube/Capsule cross-section radius (meters).
    pub tube_radius: f32,
    /// Barn door opening half-angle in degrees (88 = fully open).
    pub barn_door_angle_deg: f32,
    /// Barn door flap length in meters (0 = disabled).
    pub barn_door_length: f32,
    pub two_sided: bool,
    pub cast_shadows: bool,
    pub shadow_mode: AreaLightShadowMode,
    pub voxel_shadow_strength: f32,
    /// Optional 2D texture/video/RTT URI (`dyn://<slot>`, VFS `.png`/`.jpg`/`.webp`/`.mp4`).
    #[serde(default)]
    pub texture_uri: String,
    /// UV scale applied to emitter texture (negative flips axis).
    #[serde(default = "default_uv_scale")]
    pub texture_uv_scale: [f32; 2],
    /// Render the emitting Rect/Disk/Tube panel visibly into `scene_hdr` (zero SSR double-count).
    #[serde(default)]
    pub visible_to_camera: bool,
    /// Independent brightness multiplier for direct camera view of the emitting surface.
    #[serde(default = "default_cam_vis_scale")]
    pub camera_visibility_scale: f32,
    /// Softbox edge darkening / scrim vignette strength (`0.0 = uniform`, `1.0 = heavy softbox falloff`).
    #[serde(default)]
    pub softbox_vignette: f32,
    /// Persistent entity/light identifier for stable GI light tracking (0 = unassigned).
    #[serde(default)]
    pub stable_id: u64,
}

impl Default for SceneAreaLight {
    fn default() -> Self {
        Self {
            shape: AreaLightShape::Rect,
            position: [0.0, 2.5, 0.0],
            normal: [0.0, -1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color_srgb: [0.92, 0.96, 1.0],
            intensity: 4.0,
            radius: 8.0,
            width: 1.2,
            height: 1.2,
            tube_radius: 0.08,
            barn_door_angle_deg: 88.0,
            barn_door_length: 0.0,
            two_sided: false,
            cast_shadows: false,
            shadow_mode: AreaLightShadowMode::Auto,
            voxel_shadow_strength: 0.85,
            texture_uri: String::new(),
            texture_uv_scale: [1.0, 1.0],
            visible_to_camera: false,
            camera_visibility_scale: 1.0,
            softbox_vignette: 0.0,
            stable_id: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneLocalLight {
    pub kind: LocalLightKind,
    pub position: [f32; 3],
    /// Normalized light emission direction (world-space local `-Z` for Spot/Rect).
    pub direction: [f32; 3],
    pub color_srgb: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub source_radius: f32,
    pub inner_cone_deg: f32,
    pub outer_cone_deg: f32,
    pub falloff_exponent: f32,
    pub use_inverse_squared: bool,
    pub rect_width: f32,
    pub rect_height: f32,
    pub cast_shadows: bool,
    /// Optional SpotLight Gobo / Cookie texture URI (`dyn://<slot>` or VFS image/video).
    #[serde(default)]
    pub cookie_uri: String,
    /// SpotLight Gobo projection roll angle in degrees.
    #[serde(default)]
    pub cookie_rotation_deg: f32,
    /// Persistent entity/light identifier for stable GI light tracking (0 = unassigned).
    #[serde(default)]
    pub stable_id: u64,
}

impl Default for SceneLocalLight {
    fn default() -> Self {
        Self {
            kind: LocalLightKind::Point,
            position: [0.0, 2.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            color_srgb: [1.0, 0.96, 0.9],
            intensity: 4.0,
            radius: 6.0,
            source_radius: 0.05,
            inner_cone_deg: 20.0,
            outer_cone_deg: 42.0,
            falloff_exponent: 2.0,
            use_inverse_squared: true,
            rect_width: 1.0,
            rect_height: 1.0,
            cast_shadows: false,
            cookie_uri: String::new(),
            cookie_rotation_deg: 0.0,
            stable_id: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneSkyLight {
    pub zenith_srgb: [f32; 3],
    pub horizon_srgb: [f32; 3],
    pub ground_srgb: [f32; 3],
    pub intensity: f32,
    pub procedural_atmosphere: bool,
    pub enabled: bool,
}

impl Default for SceneSkyLight {
    fn default() -> Self {
        Self {
            zenith_srgb: [0.24, 0.44, 0.82],
            horizon_srgb: [0.62, 0.74, 0.92],
            ground_srgb: [0.18, 0.16, 0.22],
            intensity: 1.0,
            procedural_atmosphere: false,
            enabled: true,
        }
    }
}

/// Complete per-frame lighting input collected from `GameWorld` + `RenderSettings` and passed to `SplatRenderer`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneLightingInput {
    pub local_lights: Vec<SceneLocalLight>,
    #[serde(default)]
    pub area_lights: Vec<SceneAreaLight>,
    pub sky: SceneSkyLight,
    pub scene_bounds_min: [f32; 3],
    pub scene_bounds_max: [f32; 3],
    pub sun_cast_shadows: bool,
    pub sun_shadow_bias: f32,
    pub sun_normal_bias: f32,
    pub sun_cascade_count: u8,
    #[serde(default)]
    pub pcss_light_size: Option<f32>,
    #[serde(default)]
    pub dir_cookie_uri: String,
    #[serde(default)]
    pub dir_cookie_scale: [f32; 2],
    #[serde(default)]
    pub dir_cookie_scroll: [f32; 2],
    #[serde(default)]
    pub dir_cookie_rotation_deg: f32,
    #[serde(default)]
    pub dir_cookie_strength: f32,
    #[serde(default)]
    pub sim_time: f32,
}

impl Default for SceneLightingInput {
    fn default() -> Self {
        Self {
            local_lights: Vec::new(),
            area_lights: Vec::new(),
            sky: SceneSkyLight::default(),
            scene_bounds_min: [-6.0, -2.0, -6.0],
            scene_bounds_max: [6.0, 6.0, 6.0],
            sun_cast_shadows: true,
            sun_shadow_bias: 0.0025,
            sun_normal_bias: 0.045,
            sun_cascade_count: 2,
            pcss_light_size: None,
            dir_cookie_uri: String::new(),
            dir_cookie_scale: [0.08, 0.08],
            dir_cookie_scroll: [0.0, 0.0],
            dir_cookie_rotation_deg: 0.0,
            dir_cookie_strength: 1.0,
            sim_time: 0.0,
        }
    }
}

#[inline]
pub fn srgb_f32_to_linear_clamped(c: f32) -> f32 {
    let s = c.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Evaluate analytical 3-stop / Rayleigh-Mie sky radiance along unit direction `dir`.
pub fn eval_sky_radiance(sky: &SceneSkyLight, dir: Vec3, sun_dir: Vec3, sun_lin: Vec3) -> Vec3 {
    if !sky.enabled || sky.intensity <= 0.0 {
        return Vec3::ZERO;
    }
    let zenith = Vec3::new(
        srgb_f32_to_linear_clamped(sky.zenith_srgb[0]),
        srgb_f32_to_linear_clamped(sky.zenith_srgb[1]),
        srgb_f32_to_linear_clamped(sky.zenith_srgb[2]),
    );
    let horizon = Vec3::new(
        srgb_f32_to_linear_clamped(sky.horizon_srgb[0]),
        srgb_f32_to_linear_clamped(sky.horizon_srgb[1]),
        srgb_f32_to_linear_clamped(sky.horizon_srgb[2]),
    );
    let ground = Vec3::new(
        srgb_f32_to_linear_clamped(sky.ground_srgb[0]),
        srgb_f32_to_linear_clamped(sky.ground_srgb[1]),
        srgb_f32_to_linear_clamped(sky.ground_srgb[2]),
    );

    let y = dir.y;
    let mut rad = if y >= 0.0 {
        let t = y.powf(0.55);
        horizon.lerp(zenith, t)
    } else {
        let t = (-y).powf(0.65);
        horizon.lerp(ground, t)
    };

    if sky.procedural_atmosphere {
        // Subtle Mie sun halo & Rayleigh horizon scattering
        let cos_sun = dir.dot(sun_dir).clamp(-1.0, 1.0);
        let mie = ((cos_sun * 0.5 + 0.5).powi(10) * 0.35 + (cos_sun.max(0.0)).powi(32) * 0.85)
            * (y.max(-0.1) + 0.1).clamp(0.0, 1.0);
        let rayleigh_glow = (1.0 - y.abs()).powi(4) * 0.18;
        rad += sun_lin * mie + horizon * rayleigh_glow;
    }

    rad * sky.intensity
}

/// Integrate `SceneSkyLight` into UE 5.9 Sloan pre-convolved L2 Spherical Harmonics (`7 x vec4`).
/// Matches `SHCommon.ush` (`GetSkySHDiffuse`):
/// - `sh[0..3]` = `Ar, Ag, Ab` (L1 + constant folded into `vec4(n, 1.0)`)
/// - `sh[3..6]` = `Br, Bg, Bb` (L2 quadratic `n.xyzz * n.yzzx`)
/// - `sh[6]`    = `C` (`vec4(C_r, C_g, C_b, 0.0)` multiplied by `n.x^2 - n.y^2`)
/// Returns normalized irradiance / PI (so a uniform sky of radiance `(1,1,1)` evaluates to `(1,1,1)`!).
pub fn compute_sky_l2_sh(sky: &SceneSkyLight, sun_dir: Vec3, sun_lin: Vec3) -> [[f32; 4]; 7] {
    // 9 real SH basis bands per RGB channel
    let mut sh_r = [0.0f32; 9];
    let mut sh_g = [0.0f32; 9];
    let mut sh_b = [0.0f32; 9];

    const N: usize = 256;
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let weight = 4.0 * std::f32::consts::PI / (N as f32);

    // Real SH normalization constants
    let c0 = 0.28209479f32; // 1 / (2 * sqrt(pi))
    let c1 = 0.48860251f32; // sqrt(3 / (4 * pi))
    let c2 = 1.09254843f32; // sqrt(15 / (4 * pi))
    let c3 = 0.31539157f32; // sqrt(5 / (16 * pi))
    let c4 = 0.54627422f32; // sqrt(15 / (16 * pi))

    for i in 0..N {
        let y = 1.0 - ((i as f32 + 0.5) / (N as f32)) * 2.0;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * (i as f32);
        let x = theta.cos() * r;
        let z = theta.sin() * r;
        let d = Vec3::new(x, y, z);

        let rad = eval_sky_radiance(sky, d, sun_dir, sun_lin) * weight;
        let basis = [
            c0,
            c1 * y,
            c1 * z,
            c1 * x,
            c2 * x * y,
            c2 * y * z,
            c3 * (3.0 * z * z - 1.0),
            c2 * x * z,
            c4 * (x * x - y * y),
        ];
        for b in 0..9 {
            sh_r[b] += rad.x * basis[b];
            sh_g[b] += rad.y * basis[b];
            sh_b[b] += rad.z * basis[b];
        }
    }

    // Cosine lobe convolution divided by PI: A0/PI = 1.0, A1/PI = 2/3, A2/PI = 1/4
    let a0 = 1.0f32;
    let a1 = 2.0f32 / 3.0;
    let a2 = 0.25f32;

    let pack_a = |sh: &[f32; 9]| -> [f32; 4] {
        [
            a1 * c1 * sh[3],                  // x
            a1 * c1 * sh[1],                  // y
            a1 * c1 * sh[2],                  // z
            a0 * c0 * sh[0] - a2 * c3 * sh[6], // constant
        ]
    };
    let pack_b = |sh: &[f32; 9]| -> [f32; 4] {
        [
            a2 * c2 * sh[4],         // xy
            a2 * c2 * sh[5],         // yz
            a2 * 3.0 * c3 * sh[6],   // zz
            a2 * c2 * sh[7],         // xz
        ]
    };

    [
        pack_a(&sh_r),
        pack_a(&sh_g),
        pack_a(&sh_b),
        pack_b(&sh_r),
        pack_b(&sh_g),
        pack_b(&sh_b),
        [
            a2 * c4 * sh_r[8],
            a2 * c4 * sh_g[8],
            a2 * c4 * sh_b[8],
            0.0,
        ],
    ]
}

/// CPU mirror of `eval_sky_sh_diffuse` for unit testing.
pub fn eval_sky_sh_diffuse_cpu(sh: &[[f32; 4]; 7], n: Vec3) -> Vec3 {
    let n = n.normalize_or_zero();
    let v_a = [n.x, n.y, n.z, 1.0];
    let v_b = [n.x * n.y, n.y * n.z, n.z * n.z, n.x * n.z];
    let c_fac = n.x * n.x - n.y * n.y;
    let dot4 = |a: [f32; 4], b: [f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];

    Vec3::new(
        (dot4(sh[0], v_a) + dot4(sh[3], v_b) + sh[6][0] * c_fac).max(0.0),
        (dot4(sh[1], v_a) + dot4(sh[4], v_b) + sh[6][1] * c_fac).max(0.0),
        (dot4(sh[2], v_a) + dot4(sh[5], v_b) + sh[6][2] * c_fac).max(0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_white_sky_sh_integrates_to_one() {
        let sky = SceneSkyLight {
            zenith_srgb: [1.0, 1.0, 1.0],
            horizon_srgb: [1.0, 1.0, 1.0],
            ground_srgb: [1.0, 1.0, 1.0],
            intensity: 1.0,
            procedural_atmosphere: false,
            enabled: true,
        };
        let sh = compute_sky_l2_sh(&sky, Vec3::Y, Vec3::ONE);
        for n in [Vec3::Y, Vec3::NEG_Y, Vec3::X, Vec3::new(0.4, 0.8, -0.4).normalize()] {
            let irr = eval_sky_sh_diffuse_cpu(&sh, n);
            assert!(
                (irr - Vec3::ONE).length() < 0.02,
                "Expected ~(1,1,1) for uniform white sky along {n:?}, got {irr:?}"
            );
        }
    }
}
