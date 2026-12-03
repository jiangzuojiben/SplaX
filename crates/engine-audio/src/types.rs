use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default engine audio mix rate (48 kHz standard for games & Wwise).
pub const DEFAULT_MIX_RATE: u32 = 48_000;
/// Maximum simultaneous voices mixed by the native Godot-style `AudioServer`.
pub const MAX_NATIVE_VOICES: usize = 64;
/// Upper bound on decoded audio samples per asset (5 minutes @ 48 kHz stereo) to prevent OOM on malformed files.
pub const MAX_DECODED_FRAMES: usize = 48_000 * 60 * 5;
/// Maximum number of recent telemetry events retained for Studio / CLI inspection.
pub const MAX_TELEMETRY_EVENTS: usize = 64;
/// Minimum floor dB representing silence.
pub const SILENCE_DB: f32 = -80.0;

#[inline]
pub fn safe_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Convert decibels to linear amplitude (`<= -80 dB` maps cleanly to `0.0`).
#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    let db = safe_f32(db, 0.0);
    if db <= SILENCE_DB {
        0.0
    } else {
        10.0_f32.powf(db.clamp(SILENCE_DB, 24.0) / 20.0)
    }
}

/// Convert linear amplitude to decibels (clamped to `[SILENCE_DB, 24.0]`).
#[inline]
pub fn linear_to_db(lin: f32) -> f32 {
    let lin = safe_f32(lin, 0.0).abs();
    if lin <= 1e-4 {
        SILENCE_DB
    } else {
        (20.0 * lin.log10()).clamp(SILENCE_DB, 24.0)
    }
}

/// Canonical stereo audio sample pair (mirroring Godot `servers/audio/audio_server.h::AudioFrame`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AudioFrame {
    pub left: f32,
    pub right: f32,
}

impl AudioFrame {
    pub const ZERO: Self = Self {
        left: 0.0,
        right: 0.0,
    };

    #[inline]
    pub const fn new(left: f32, right: f32) -> Self {
        Self { left, right }
    }

    #[inline]
    pub fn scale(self, gain: f32) -> Self {
        Self {
            left: self.left * gain,
            right: self.right * gain,
        }
    }

    #[inline]
    pub fn add_assign(&mut self, other: Self) {
        self.left += other.left;
        self.right += other.right;
    }

    #[inline]
    pub fn sanitize(self) -> Self {
        Self {
            left: if self.left.is_finite() {
                self.left.clamp(-8.0, 8.0)
            } else {
                0.0
            },
            right: if self.right.is_finite() {
                self.right.clamp(-8.0, 8.0)
            } else {
                0.0
            },
        }
    }

    #[inline]
    pub fn peak_abs(self) -> (f32, f32) {
        (self.left.abs(), self.right.abs())
    }
}

/// Monotonic handle identifying a live playing sound instance (mirrors Wwise `AkPlayingID`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct PlayingId(pub u32);

/// Decoded interleaved-free stereo PCM buffer cached by `AudioServer` at engine mix rate.
#[derive(Clone, Debug)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub frames: Vec<AudioFrame>,
    pub looping_hint: bool,
}

impl AudioBuffer {
    pub fn duration_seconds(&self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames.len() as f32 / self.sample_rate as f32
        }
    }
}

/// User-selected backend preference stored in `AudioBankComp` or CLI/Studio config.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioBackendKind {
    /// Prefer native Wwise dynamic bridge if `codeclaw_wwise` shared library is available;
    /// otherwise seamlessly fall back to Godot-style `Native` AudioServer with Wwise semantic emulation.
    #[default]
    Auto,
    /// Godot-style pure Rust `AudioServer` (`cpal` + `symphonia` + DSP + Wwise semantic emulation).
    Native,
    /// Audiokinetic Wwise SDK via dynamic C-ABI bridge (`libloading`). Falls back gracefully if missing.
    Wwise,
    /// Silent deterministic null backend (used in headless CI or explicit mute).
    Null,
}

/// Actual runtime backend currently driving audio output.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ActiveBackendKind {
    #[default]
    Native,
    NativeWwiseEmulation,
    WwiseNativeSdk,
    Null,
}

impl ActiveBackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Native => "Native (Godot AudioServer)",
            Self::NativeWwiseEmulation => "Native + Wwise Emulation",
            Self::WwiseNativeSdk => "Wwise Native SDK (C-ABI)",
            Self::Null => "Null (Silent)",
        }
    }
}

/// Built-in zero-asset procedural HD-2D / pixel-art synthesizer presets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SynthPreset {
    #[default]
    FootstepStone,
    FootstepWood,
    FootstepWater,
    FootstepIce,
    SwordSlash,
    FireballExplosion,
    FrostChime,
    LightningZap,
    HealShrineChord,
    GateRumble,
    AmbientWindLoop,
    AmbientFountainLoop,
    CampfireCrackleLoop,
    BellToll,
}

impl SynthPreset {
    pub const ALL: [Self; 14] = [
        Self::FootstepStone,
        Self::FootstepWood,
        Self::FootstepWater,
        Self::FootstepIce,
        Self::SwordSlash,
        Self::FireballExplosion,
        Self::FrostChime,
        Self::LightningZap,
        Self::HealShrineChord,
        Self::GateRumble,
        Self::AmbientWindLoop,
        Self::AmbientFountainLoop,
        Self::CampfireCrackleLoop,
        Self::BellToll,
    ];

    pub fn is_looping_default(self) -> bool {
        matches!(
            self,
            Self::AmbientWindLoop | Self::AmbientFountainLoop | Self::CampfireCrackleLoop
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FootstepStone => "Footstep (Stone)",
            Self::FootstepWood => "Footstep (Wood)",
            Self::FootstepWater => "Footstep (Water)",
            Self::FootstepIce => "Footstep (Ice)",
            Self::SwordSlash => "Sword Slash",
            Self::FireballExplosion => "Fireball / Explosion",
            Self::FrostChime => "Frost Chime",
            Self::LightningZap => "Lightning Zap",
            Self::HealShrineChord => "Heal Shrine Chord",
            Self::GateRumble => "Stone Gate Rumble",
            Self::AmbientWindLoop => "Ambient Wind (Loop)",
            Self::AmbientFountainLoop => "Ambient Fountain (Loop)",
            Self::CampfireCrackleLoop => "Campfire Crackle (Loop)",
            Self::BellToll => "Cathedral Bell Toll",
        }
    }
}

/// Polymorphic audio stream source (mirrors Godot `AudioStream` / `AudioStreamRandomizer`).
/// Externally tagged enum for strict RON 0.8 + JSON compatibility.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum AudioStreamSource {
    /// Decoded via `symphonia` (`.wav`, `.ogg`, `.mp3`, `.flac`, `.m4a`).
    File { uri: String },
    /// Zero-asset built-in HD-2D / pixel-art procedural sound generator.
    Procedural { preset: SynthPreset },
    /// Godot `AudioStreamRandomizer` equivalent: picks a variant with pitch & volume jitter.
    Randomizer {
        variants: Vec<AudioStreamSource>,
        #[serde(default = "default_pitch_jitter")]
        pitch_jitter: f32,
        #[serde(default = "default_volume_jitter")]
        volume_jitter_db: f32,
    },
}

fn default_pitch_jitter() -> f32 {
    0.08
}
fn default_volume_jitter() -> f32 {
    1.5
}

impl Default for AudioStreamSource {
    fn default() -> Self {
        Self::Procedural {
            preset: SynthPreset::BellToll,
        }
    }
}

/// 3D distance rolloff law (matching Godot `AudioStreamPlayer3D::AttenuationModel`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AttenuationModel {
    #[default]
    InverseDistance,
    InverseSquare,
    Logarithmic,
    Linear,
    Disabled,
}

impl AttenuationModel {
    pub fn compute_gain(
        self,
        distance: f32,
        min_distance: f32,
        max_distance: f32,
        rolloff: f32,
    ) -> f32 {
        let d = safe_f32(distance, 0.0).max(0.0);
        let min_d = safe_f32(min_distance, 1.0).clamp(0.05, 1_000.0);
        let max_d = safe_f32(max_distance, 30.0).max(min_d + 0.1);
        let rolloff = safe_f32(rolloff, 1.0).clamp(0.0, 8.0);
        if matches!(self, Self::Disabled) {
            return 1.0;
        }
        if d >= max_d {
            return 0.0;
        }
        if d <= min_d {
            return 1.0;
        }
        let raw = match self {
            Self::InverseDistance => min_d / (min_d + rolloff * (d - min_d)),
            Self::InverseSquare => {
                let denom = min_d + rolloff * (d - min_d);
                (min_d / denom).powi(2)
            }
            Self::Logarithmic => {
                let ratio = (d / min_d).max(1.0);
                let db = -20.0 * rolloff * ratio.log10();
                db_to_linear(db)
            }
            Self::Linear => 1.0 - ((d - min_d) / (max_d - min_d)).clamp(0.0, 1.0),
            Self::Disabled => 1.0,
        };
        // Smooth edge taper over last 10% before max_distance to eliminate pop at culling boundary
        let edge_start = min_d + (max_d - min_d) * 0.90;
        let edge = if d > edge_start {
            1.0 - ((d - edge_start) / (max_d - edge_start)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        (raw * edge).clamp(0.0, 1.0)
    }
}

/// 3D spatial pose & velocity in CodeClaw's Right-Handed Y-Up world space.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioTransform3D {
    pub pos: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub velocity: [f32; 3],
}

impl Default for AudioTransform3D {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
        }
    }
}

impl AudioTransform3D {
    /// Sanitize vectors and guarantee an orthonormal forward/up pair.
    pub fn sanitized(self) -> Self {
        let pos = Vec3::new(
            safe_f32(self.pos[0], 0.0),
            safe_f32(self.pos[1], 0.0),
            safe_f32(self.pos[2], 0.0),
        );
        let fwd_raw = Vec3::new(
            safe_f32(self.forward[0], 0.0),
            safe_f32(self.forward[1], 0.0),
            safe_f32(self.forward[2], -1.0),
        );
        let fwd = if fwd_raw.length_squared() > 1e-6 {
            fwd_raw.normalize()
        } else {
            Vec3::NEG_Z
        };
        let up_raw = Vec3::new(
            safe_f32(self.up[0], 0.0),
            safe_f32(self.up[1], 1.0),
            safe_f32(self.up[2], 0.0),
        );
        let up_candidate = if up_raw.length_squared() > 1e-6 {
            up_raw.normalize()
        } else {
            Vec3::Y
        };
        // Gram-Schmidt orthogonalize `up` against `fwd`
        let right_raw = fwd.cross(up_candidate);
        let right = if right_raw.length_squared() > 1e-6 {
            right_raw.normalize()
        } else {
            // `fwd` parallel to `up` -> pick safe fallback axis
            let alt = if fwd.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            fwd.cross(alt).normalize()
        };
        let up = right.cross(fwd).normalize();
        let vel = Vec3::new(
            safe_f32(self.velocity[0], 0.0).clamp(-300.0, 300.0),
            safe_f32(self.velocity[1], 0.0).clamp(-300.0, 300.0),
            safe_f32(self.velocity[2], 0.0).clamp(-300.0, 300.0),
        );
        Self {
            pos: pos.to_array(),
            forward: fwd.to_array(),
            up: up.to_array(),
            velocity: vel.to_array(),
        }
    }

    /// Convert from CodeClaw Right-Handed Y-Up (`+X right, +Y up, -Z forward`) to
    /// Audiokinetic Wwise Left-Handed Y-Up (`+X right, +Y up, +Z forward`).
    pub fn to_wwise_lh(self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let s = self.sanitized();
        (
            [s.pos[0], s.pos[1], -s.pos[2]],
            [s.forward[0], s.forward[1], -s.forward[2]],
            [s.up[0], s.up[1], -s.up[2]],
        )
    }
}

/// One live telemetry entry in the Studio Wwise / Audio Monitor log.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AudioEventLogEntry {
    pub seq: u64,
    pub kind: String,
    pub name: String,
    pub entity_id: Option<u64>,
    pub detail: String,
}

/// Live per-bus VU metering & control telemetry for Studio Mixer & CLI.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AudioBusTelemetry {
    pub name: String,
    pub send: Option<String>,
    pub volume_db: f32,
    pub mute: bool,
    pub solo: bool,
    pub bypass_fx: bool,
    pub effect_count: usize,
    pub peak_db_l: f32,
    pub peak_db_r: f32,
    pub rms_db: f32,
}

/// Live active voice status snapshot.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AudioVoiceTelemetry {
    pub playing_id: u32,
    pub entity_id: Option<u64>,
    pub label: String,
    pub bus: String,
    pub is_3d: bool,
    pub looping: bool,
    pub obstruction: f32,
    pub occlusion: f32,
    pub gain_linear: f32,
}

/// Full engine audio telemetry snapshot returned by `AudioInspect` / `engine.audio_inspect`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct AudioTelemetrySnapshot {
    pub backend_preference: AudioBackendKind,
    pub active_backend: ActiveBackendKind,
    pub driver_name: String,
    pub mix_rate: u32,
    pub wwise_bridge_loaded: bool,
    pub wwise_bridge_path: Option<String>,
    pub wwise_profiler_active: bool,
    pub active_voice_count: usize,
    pub registered_game_objects: usize,
    pub active_rooms: usize,
    pub loaded_banks: Vec<String>,
    pub global_states: BTreeMap<String, String>,
    pub global_rtpcs: BTreeMap<String, f32>,
    pub buses: Vec<AudioBusTelemetry>,
    pub voices: Vec<AudioVoiceTelemetry>,
    pub recent_events: Vec<AudioEventLogEntry>,
}
