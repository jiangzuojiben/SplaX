use engine_gas::GameplayTag;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Canonical GAS gameplay tag strings emitted by the environment chemistry field.
pub const TAG_STATE_BURNING: &str = "State.Burning";
pub const TAG_STATE_WET: &str = "State.Wet";
pub const TAG_STATE_FROZEN: &str = "State.Frozen";
pub const TAG_STATE_ELECTRIFIED: &str = "State.Electrified";

/// Discrete elemental reaction / phase-transition events emitted during a chemistry step.
/// Downstream runtime systems consume these to spawn Pixel-GS VFX, GAS cues, audio, or
/// trigger flammable voxel ignition.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum ChemistryEventKind {
    Ignited,
    OilFlash,
    SteamBurst,
    Extinguished,
    Frozen,
    IceMelted,
    ElectricArc,
    ThermalUpdraft,
    Charred,
    Regrown,
}

/// World-space chemistry reaction event with position, footprint radius, and normalized intensity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChemistryEvent {
    pub kind: ChemistryEventKind,
    pub pos_xz: [f32; 2],
    pub radius: f32,
    pub intensity: f32,
}

impl ChemistryEvent {
    pub fn new(kind: ChemistryEventKind, pos_xz: [f32; 2], radius: f32, intensity: f32) -> Self {
        Self {
            kind,
            pos_xz: [
                if pos_xz[0].is_finite() { pos_xz[0] } else { 0.0 },
                if pos_xz[1].is_finite() { pos_xz[1] } else { 0.0 },
            ],
            radius: if radius.is_finite() {
                radius.max(0.0)
            } else {
                0.0
            },
            intensity: if intensity.is_finite() {
                intensity.clamp(0.0, 1.0)
            } else {
                0.0
            },
        }
    }
}

/// Instantaneous elemental exposure sampled at an entity's world XZ position.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChemStatusHint {
    pub burning: f32,
    pub wet: f32,
    pub frozen: f32,
    pub electrified: f32,
    pub updraft_y: f32,
    pub temperature_c: f32,
}

impl Default for ChemStatusHint {
    fn default() -> Self {
        Self {
            burning: 0.0,
            wet: 0.0,
            frozen: 0.0,
            electrified: 0.0,
            updraft_y: 0.0,
            temperature_c: 20.0,
        }
    }
}

impl ChemStatusHint {
    /// Collect canonical GAS status tag strings currently active for this elemental exposure.
    pub fn active_status_tags(&self) -> Vec<String> {
        let mut tags = Vec::new();
        if self.burning >= 0.15 {
            tags.push(TAG_STATE_BURNING.to_string());
        }
        if self.wet >= 0.35 && self.frozen < 0.35 {
            tags.push(TAG_STATE_WET.to_string());
        }
        if self.frozen >= 0.35 {
            tags.push(TAG_STATE_FROZEN.to_string());
        }
        if self.electrified >= 0.15 {
            tags.push(TAG_STATE_ELECTRIFIED.to_string());
        }
        tags
    }

    /// Collect typed `engine_gas::GameplayTag` values for direct GAS integration.
    pub fn gameplay_tags(&self) -> Vec<GameplayTag> {
        self.active_status_tags()
            .into_iter()
            .map(GameplayTag::new)
            .collect()
    }
}
