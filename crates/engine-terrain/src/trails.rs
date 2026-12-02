use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Channel selector for Ink Studio-inspired interactive `TerrainTrails`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrailChannel {
    /// Footprints / tire tracks / slam imprints (darkens color & depresses surface slightly).
    #[default]
    Print,
    /// Foliage / grass displacement (pushes grass splats radially away from contact).
    Press,
    /// Concentric expanding water ripple rings (oscillates water splat height & brightens crests).
    Ripple,
}

impl TrailChannel {
    pub fn as_u32(self) -> u32 {
        match self {
            TrailChannel::Print => 0,
            TrailChannel::Press => 1,
            TrailChannel::Ripple => 2,
        }
    }
}

/// Configuration for interactive GPU `TerrainTrails` attached to a `TerrainComp`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainTrailConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Maximum active trail contacts streamed to `terrain_trails.wgsl` (capped to 64).
    #[serde(default = "default_max_contacts")]
    pub max_contacts: u32,
    /// Lifetime (seconds) before a trail contact fully decays.
    #[serde(default = "default_decay_sec")]
    pub decay_seconds: f32,
    /// Expansion speed (world units/sec) for `TrailChannel::Ripple` rings.
    #[serde(default = "default_ripple_speed")]
    pub ripple_speed: f32,
    /// Maximum vertical depression for `Print` footprints (world units).
    #[serde(default = "default_print_depth")]
    pub print_depth: f32,
    /// Radial push distance for `Press` grass displacement (world units).
    #[serde(default = "default_press_strength")]
    pub press_displacement: f32,
}

fn default_true() -> bool {
    true
}
fn default_max_contacts() -> u32 {
    64
}
fn default_decay_sec() -> f32 {
    6.0
}
fn default_ripple_speed() -> f32 {
    1.6
}
fn default_print_depth() -> f32 {
    0.045
}
fn default_press_strength() -> f32 {
    0.16
}

impl Default for TerrainTrailConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_contacts: default_max_contacts(),
            decay_seconds: default_decay_sec(),
            ripple_speed: default_ripple_speed(),
            print_depth: default_print_depth(),
            press_displacement: default_press_strength(),
        }
    }
}

/// Single timed contact point stamped onto a terrain surface during Play mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainTrailContact {
    pub pos_xz: [f32; 2],
    #[serde(default = "default_contact_radius")]
    pub radius: f32,
    #[serde(default = "default_contact_strength")]
    pub strength: f32,
    #[serde(default)]
    pub channel: TrailChannel,
    /// Elapsed age in seconds (advanced during Play ticks; stripped on Stop rollback).
    #[serde(default)]
    pub age: f32,
    /// Optional per-contact lifetime override; `<= 0` inherits `TerrainTrailConfig.decay_seconds`.
    #[serde(default)]
    pub duration: f32,
}

fn default_contact_radius() -> f32 {
    0.35
}
fn default_contact_strength() -> f32 {
    1.0
}

impl TerrainTrailContact {
    pub fn sanitized(&self, default_duration: f32) -> Option<Self> {
        if !self.pos_xz[0].is_finite() || !self.pos_xz[1].is_finite() {
            return None;
        }
        let radius = if self.radius.is_finite() {
            self.radius.clamp(0.05, 8.0)
        } else {
            0.35
        };
        let strength = if self.strength.is_finite() {
            self.strength.clamp(0.0, 4.0)
        } else {
            1.0
        };
        let age = if self.age.is_finite() {
            self.age.max(0.0)
        } else {
            0.0
        };
        let dur_fallback = if default_duration.is_finite() {
            default_duration.clamp(0.1, 120.0)
        } else {
            6.0
        };
        let duration = if self.duration.is_finite() && self.duration > 0.05 {
            self.duration.clamp(0.05, 120.0)
        } else {
            dur_fallback
        };
        if age >= duration {
            return None;
        }
        Some(Self {
            pos_xz: self.pos_xz,
            radius,
            strength,
            channel: self.channel,
            age,
            duration,
        })
    }
}
