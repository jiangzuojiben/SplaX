//! Open ECS components for VFX emitters (`vfx_emitter`) and physical surface tagging (`surface_material`).

use crate::recipe::VfxRecipeAsset;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Entity-attached VFX emitter (`type_id = "vfx_emitter"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VfxEmitterComp {
    /// Portable VFS URI (`res://vfx/fire_ember.vfx.ron`) or built-in preset name (`metal_sparks`, `fire_ember`).
    #[serde(default = "default_recipe")]
    pub recipe_uri: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_recipe: Option<VfxRecipeAsset>,
    #[serde(default = "default_true")]
    pub auto_play: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub local_offset: [f32; 3],
    #[serde(skip)]
    #[schemars(skip)]
    pub runtime_handle: Option<u64>,
}

fn default_recipe() -> String {
    "fire_ember".into()
}
fn default_true() -> bool {
    true
}
fn default_scale() -> f32 {
    1.0
}

impl Default for VfxEmitterComp {
    fn default() -> Self {
        Self {
            recipe_uri: default_recipe(),
            inline_recipe: None,
            auto_play: true,
            enabled: true,
            scale: 1.0,
            local_offset: [0.0; 3],
            runtime_handle: None,
        }
    }
}

impl VfxEmitterComp {
    pub fn sanitize(&mut self) {
        self.scale = if self.scale.is_finite() {
            self.scale.clamp(0.05, 50.0)
        } else {
            1.0
        };
        for v in &mut self.local_offset {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime_handle = None;
    }
}

/// Optional physical surface material tag (`type_id = "surface_material"`) for colliders, triggers, and weapons.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SurfaceMaterialComp {
    #[serde(default = "default_surface")]
    pub material: String,
}

fn default_surface() -> String {
    "stone".into()
}

impl Default for SurfaceMaterialComp {
    fn default() -> Self {
        Self {
            material: default_surface(),
        }
    }
}
