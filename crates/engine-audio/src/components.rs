use crate::bus::AudioBusLayout;
use crate::server::NativeEventMapping;
use crate::types::{
    AttenuationModel, AudioBackendKind, AudioStreamSource, PlayingId, SynthPreset, safe_f32,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_true() -> bool {
    true
}
fn default_sfx_bus() -> String {
    "SFX".to_string()
}
fn default_one() -> f32 {
    1.0
}
fn default_min_dist() -> f32 {
    1.5
}
fn default_max_dist() -> f32 {
    28.0
}
fn default_cone() -> f32 {
    360.0
}
fn default_cone_outer_db() -> f32 {
    -6.0
}
fn default_doppler() -> f32 {
    0.35
}
fn default_polyphony() -> u8 {
    4
}
fn default_room_half_extents() -> [f32; 3] {
    [4.0, 2.5, 4.0]
}
fn default_portal_extents() -> [f32; 3] {
    [1.2, 1.5, 0.4]
}
fn default_wet_mix() -> f32 {
    0.45
}
fn default_room_size() -> f32 {
    0.72
}
fn default_damping() -> f32 {
    0.40
}
fn default_wall_occlusion() -> f32 {
    0.55
}
fn default_init_bank() -> String {
    "Init.bnk".to_string()
}
fn default_wwise_port() -> u16 {
    24024
}

// ─────────────────────────── ECS #31: AudioListenerComp ───────────────────────────

/// Transient Play-mode state for `AudioListenerComp`.
#[derive(Clone, Debug, Default)]
pub struct AudioListenerRuntime {
    pub last_world_pos: Option<[f32; 3]>,
    pub velocity: [f32; 3],
    pub active_room_entity: Option<u64>,
    pub registered_in_wwise: bool,
}

/// ECS Component #31: 3D Audio Listener (mirrors Godot `AudioListener3D` + Wwise `AkListener`).
/// When no active `AudioListenerComp` exists in the scene, `EngineRuntime` falls back to the primary `CameraComp`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AudioListenerComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub is_primary: bool,
    /// Listener volume gain in dB (applied globally when active).
    #[serde(default)]
    pub gain_db: f32,
    /// Enable Doppler velocity tracking from frame-to-frame transform deltas.
    #[serde(default = "default_true")]
    pub doppler_tracking: bool,
    #[serde(skip)]
    pub runtime: AudioListenerRuntime,
}

impl Default for AudioListenerComp {
    fn default() -> Self {
        Self {
            enabled: true,
            is_primary: true,
            gain_db: 0.0,
            doppler_tracking: true,
            runtime: AudioListenerRuntime::default(),
        }
    }
}

impl AudioListenerComp {
    pub fn sanitize(&mut self) {
        self.gain_db = safe_f32(self.gain_db, 0.0).clamp(-80.0, 12.0);
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = AudioListenerRuntime::default();
    }
}

// ─────────────────────────── ECS #32: AudioSourceComp ───────────────────────────

/// Transient Play-mode telemetry for `AudioSourceComp`.
#[derive(Clone, Debug, Default)]
pub struct AudioSourceRuntime {
    pub playing_id: Option<PlayingId>,
    pub is_playing: bool,
    pub started_on_play: bool,
    pub last_world_pos: Option<[f32; 3]>,
    pub velocity: [f32; 3],
    pub current_obstruction: f32,
    pub current_occlusion: f32,
    pub current_room_entity: Option<u64>,
    pub registered_in_wwise: bool,
}

/// ECS Component #32: Unified 2D/3D Audio Emitter (Godot `AudioStreamPlayer3D` + Wwise `AkGameObj`/`AkEvent`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AudioSourceComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// True = 3D spatialized emitter; False = non-spatial 2D sound (UI / Music).
    #[serde(default = "default_true")]
    pub is_3d: bool,
    /// Godot-style native audio stream (File via `symphonia`, Procedural synth, or Randomizer).
    #[serde(default)]
    pub stream: AudioStreamSource,
    /// Target Godot-style mixer bus (`"SFX"`, `"Music"`, `"Ambient"`, `"UI"`, `"Voice"`, `"Master"`).
    #[serde(default = "default_sfx_bus")]
    pub bus: String,
    #[serde(default)]
    pub volume_db: f32,
    #[serde(default = "default_one")]
    pub pitch_scale: f32,
    #[serde(default)]
    pub looping: bool,
    #[serde(default)]
    pub play_on_start: bool,
    #[serde(default = "default_polyphony")]
    pub max_polyphony: u8,
    // 3D Spatialization (Godot AudioStreamPlayer3D)
    #[serde(default)]
    pub attenuation: AttenuationModel,
    #[serde(default = "default_min_dist")]
    pub min_distance: f32,
    #[serde(default = "default_max_dist")]
    pub max_distance: f32,
    #[serde(default = "default_one")]
    pub rolloff: f32,
    #[serde(default = "default_cone")]
    pub cone_inner_deg: f32,
    #[serde(default = "default_cone")]
    pub cone_outer_deg: f32,
    #[serde(default = "default_cone_outer_db")]
    pub cone_outer_gain_db: f32,
    #[serde(default = "default_doppler")]
    pub doppler_factor: f32,
    /// Enable 3-Source acoustic obstruction raycasts (Terrain + SDF/CSG + DestructibleVoxel).
    #[serde(default = "default_true")]
    pub enable_obstruction: bool,
    // First-class Audiokinetic Wwise middleware properties
    /// Optional Wwise Event posted on play (e.g. `"Play_Fountain_Loop"`, `"Play_Bell_Toll"`).
    #[serde(default)]
    pub wwise_event: Option<String>,
    /// Optional Wwise Stop Event posted on stop/disable.
    #[serde(default)]
    pub wwise_stop_event: Option<String>,
    /// Optional Wwise Auxiliary Send Bus override (e.g. `"Reverb_Cathedral"`).
    #[serde(default)]
    pub wwise_aux_bus: Option<String>,
    /// Initial per-object Wwise Switches (`group -> state`, e.g. `"Surface" -> "Stone"`).
    #[serde(default)]
    pub wwise_switches: BTreeMap<String, String>,
    /// Initial per-object Wwise RTPC values (`param -> value`).
    #[serde(default)]
    pub wwise_rtpcs: BTreeMap<String, f32>,
    /// Register with `AK::SpatialAudio` for room/portal/reflection tracking.
    #[serde(default = "default_true")]
    pub enable_spatial_audio: bool,
    #[serde(skip)]
    pub runtime: AudioSourceRuntime,
}

impl Default for AudioSourceComp {
    fn default() -> Self {
        Self {
            enabled: true,
            is_3d: true,
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::BellToll,
            },
            bus: default_sfx_bus(),
            volume_db: 0.0,
            pitch_scale: 1.0,
            looping: false,
            play_on_start: false,
            max_polyphony: default_polyphony(),
            attenuation: AttenuationModel::InverseDistance,
            min_distance: default_min_dist(),
            max_distance: default_max_dist(),
            rolloff: 1.0,
            cone_inner_deg: 360.0,
            cone_outer_deg: 360.0,
            cone_outer_gain_db: -6.0,
            doppler_factor: default_doppler(),
            enable_obstruction: true,
            wwise_event: None,
            wwise_stop_event: None,
            wwise_aux_bus: None,
            wwise_switches: BTreeMap::new(),
            wwise_rtpcs: BTreeMap::new(),
            enable_spatial_audio: true,
            runtime: AudioSourceRuntime::default(),
        }
    }
}

impl AudioSourceComp {
    pub fn sanitize(&mut self) {
        if self.bus.trim().is_empty() {
            self.bus = default_sfx_bus();
        }
        self.volume_db = safe_f32(self.volume_db, 0.0).clamp(-80.0, 12.0);
        self.pitch_scale = safe_f32(self.pitch_scale, 1.0).clamp(0.1, 4.0);
        self.max_polyphony = self.max_polyphony.clamp(1, 32);
        self.min_distance = safe_f32(self.min_distance, 1.5).clamp(0.05, 500.0);
        self.max_distance = safe_f32(self.max_distance, 28.0).clamp(self.min_distance + 0.1, 2_000.0);
        self.rolloff = safe_f32(self.rolloff, 1.0).clamp(0.0, 8.0);
        self.cone_inner_deg = safe_f32(self.cone_inner_deg, 360.0).clamp(0.0, 360.0);
        self.cone_outer_deg = safe_f32(self.cone_outer_deg, 360.0).clamp(self.cone_inner_deg, 360.0);
        self.cone_outer_gain_db = safe_f32(self.cone_outer_gain_db, -6.0).clamp(-80.0, 0.0);
        self.doppler_factor = safe_f32(self.doppler_factor, 0.35).clamp(0.0, 2.0);
        for v in self.wwise_rtpcs.values_mut() {
            *v = safe_f32(*v, 0.0).clamp(-10_000.0, 10_000.0);
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = AudioSourceRuntime::default();
    }
}

// ─────────────────────────── ECS #33: AudioRoomComp ───────────────────────────

/// Acoustic room shape (externally tagged for RON 0.8 + JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum AudioRoomShape {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
}

impl Default for AudioRoomShape {
    fn default() -> Self {
        Self::Box {
            half_extents: default_room_half_extents(),
        }
    }
}

/// Curated acoustic room reverb presets (aligned with Godot Reverb & Wwise Room AuxBuses).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioReverbPreset {
    #[default]
    StoneHall,
    Cathedral,
    Cave,
    Courtyard,
    SmallRoom,
    Custom,
}

impl AudioReverbPreset {
    pub fn default_params(self) -> (f32, f32, f32) {
        // (room_size, damping, wet_mix)
        match self {
            Self::StoneHall => (0.76, 0.38, 0.45),
            Self::Cathedral => (0.92, 0.25, 0.65),
            Self::Cave => (0.88, 0.52, 0.58),
            Self::Courtyard => (0.42, 0.62, 0.18),
            Self::SmallRoom => (0.35, 0.68, 0.22),
            Self::Custom => (0.65, 0.45, 0.35),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AudioRoomRuntime {
    pub occupant_count: usize,
    pub effective_portal_opening: f32,
    pub synced_to_wwise: bool,
}

/// ECS Component #33: Acoustic Reverb Zone + Optional Spatial Portal
/// (mirrors Godot `Area3D` Reverb Bus Override AND Wwise `AkRoom` + `AkPortal`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AudioRoomComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub shape: AudioRoomShape,
    #[serde(default)]
    pub reverb_preset: AudioReverbPreset,
    #[serde(default = "default_room_size")]
    pub room_size: f32,
    #[serde(default = "default_damping")]
    pub damping: f32,
    #[serde(default = "default_wet_mix")]
    pub wet_mix: f32,
    /// Higher priority wins when nested acoustic rooms overlap.
    #[serde(default)]
    pub priority: i32,
    /// Wall acoustic occlusion factor `[0, 1]` when listener & emitter are in different rooms with closed portal.
    #[serde(default = "default_wall_occlusion")]
    pub wall_occlusion: f32,
    /// Wwise Auxiliary Bus name mapped to this room (e.g. `"Reverb_Cathedral"`).
    #[serde(default)]
    pub wwise_aux_bus: String,
    // Optional Spatial Portal connecting this Room to outside / adjacent Room
    #[serde(default)]
    pub portal_enabled: bool,
    /// Portal opening center in local room space.
    #[serde(default)]
    pub portal_local_offset: [f32; 3],
    /// Portal opening half-extents (Wwise `AkPortalParams::Extent`).
    #[serde(default = "default_portal_extents")]
    pub portal_half_extents: [f32; 3],
    /// Manual portal opening `[0.0 = closed, 1.0 = fully open]`.
    #[serde(default = "default_one")]
    pub portal_opening: f32,
    /// Optional scene entity name (e.g. `"CrystalGate"`): while active -> portal closed (0.0); when deactivated -> portal opens (1.0)!
    #[serde(default)]
    pub portal_linked_door_name: Option<String>,
    #[serde(skip)]
    pub runtime: AudioRoomRuntime,
}

impl Default for AudioRoomComp {
    fn default() -> Self {
        Self {
            enabled: true,
            shape: AudioRoomShape::default(),
            reverb_preset: AudioReverbPreset::StoneHall,
            room_size: default_room_size(),
            damping: default_damping(),
            wet_mix: default_wet_mix(),
            priority: 0,
            wall_occlusion: default_wall_occlusion(),
            wwise_aux_bus: "Reverb_StoneHall".to_string(),
            portal_enabled: false,
            portal_local_offset: [0.0, 0.0, 0.0],
            portal_half_extents: default_portal_extents(),
            portal_opening: 1.0,
            portal_linked_door_name: None,
            runtime: AudioRoomRuntime::default(),
        }
    }
}

impl AudioRoomComp {
    pub fn sanitize(&mut self) {
        match &mut self.shape {
            AudioRoomShape::Box { half_extents } => {
                for c in half_extents.iter_mut() {
                    *c = safe_f32(*c, 3.0).clamp(0.2, 500.0);
                }
            }
            AudioRoomShape::Sphere { radius } => {
                *radius = safe_f32(*radius, 4.0).clamp(0.2, 500.0);
            }
        }
        self.room_size = safe_f32(self.room_size, 0.72).clamp(0.05, 0.98);
        self.damping = safe_f32(self.damping, 0.40).clamp(0.0, 0.98);
        self.wet_mix = safe_f32(self.wet_mix, 0.45).clamp(0.0, 1.0);
        self.wall_occlusion = safe_f32(self.wall_occlusion, 0.55).clamp(0.0, 1.0);
        self.portal_opening = safe_f32(self.portal_opening, 1.0).clamp(0.0, 1.0);
        for c in self.portal_local_offset.iter_mut() {
            *c = safe_f32(*c, 0.0).clamp(-500.0, 500.0);
        }
        for c in self.portal_half_extents.iter_mut() {
            *c = safe_f32(*c, 1.0).clamp(0.1, 100.0);
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = AudioRoomRuntime::default();
    }

    /// Test whether a point in room-local space lies inside this acoustic room volume.
    pub fn contains_local(&self, local: glam::Vec3) -> bool {
        if !local.is_finite() {
            return false;
        }
        match self.shape {
            AudioRoomShape::Box { half_extents } => {
                local.x.abs() <= half_extents[0]
                    && local.y.abs() <= half_extents[1]
                    && local.z.abs() <= half_extents[2]
            }
            AudioRoomShape::Sphere { radius } => local.length_squared() <= radius * radius,
        }
    }
}

// ─────────────────────────── ECS #34: AudioBankComp ───────────────────────────

#[derive(Clone, Debug, Default)]
pub struct AudioBankRuntime {
    pub loaded_banks: Vec<String>,
    pub manifest_event_count: usize,
    pub synced_on_play: bool,
}

/// ECS Component #34: Scene Audio Manager — Godot `AudioBusLayout` + Wwise SoundBank / EventMap Manifest.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AudioBankComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub backend_preference: AudioBackendKind,
    /// Directory containing generated Wwise `.bnk` files & `SoundBanksInfo.json`.
    #[serde(default)]
    pub soundbanks_root: String,
    /// Optional explicit path to `SoundBanksInfo.json` (or `Wwise_IDs.h`) for Studio/CLI autocomplete.
    #[serde(default)]
    pub manifest_path: Option<String>,
    #[serde(default = "default_init_bank")]
    pub init_bank: String,
    /// SoundBanks automatically loaded when entering Play mode (e.g. `["Main.bnk", "Ambience.bnk"]`).
    #[serde(default)]
    pub preload_banks: Vec<String>,
    /// Enable Wwise Authoring Profiler (`AK::Comm`) when running on native Wwise SDK.
    #[serde(default = "default_true")]
    pub profiler_enabled: bool,
    #[serde(default = "default_wwise_port")]
    pub profiler_port: u16,
    /// Godot-style multi-bus DAG mixer layout & DSP effect chains.
    #[serde(default)]
    pub bus_layout: AudioBusLayout,
    /// Native Wwise Event -> `AudioStreamSource` emulation table (used automatically when Wwise SDK DLL is absent).
    #[serde(default)]
    pub event_map: Vec<NativeEventMapping>,
    #[serde(skip)]
    pub runtime: AudioBankRuntime,
}

impl Default for AudioBankComp {
    fn default() -> Self {
        Self {
            enabled: true,
            backend_preference: AudioBackendKind::Auto,
            soundbanks_root: "audio/GeneratedSoundBanks/Windows".to_string(),
            manifest_path: None,
            init_bank: default_init_bank(),
            preload_banks: vec!["Main.bnk".to_string()],
            profiler_enabled: true,
            profiler_port: default_wwise_port(),
            bus_layout: AudioBusLayout::default(),
            event_map: default_gameplay_event_map(),
            runtime: AudioBankRuntime::default(),
        }
    }
}

impl AudioBankComp {
    pub fn sanitize(&mut self) {
        self.bus_layout.sanitize();
        if self.init_bank.trim().is_empty() {
            self.init_bank = default_init_bank();
        }
        self.preload_banks.retain(|b| !b.trim().is_empty());
        self.preload_banks.truncate(64);
        self.event_map.truncate(256);
        for rule in &mut self.event_map {
            rule.volume_db = safe_f32(rule.volume_db, 0.0).clamp(-80.0, 12.0);
            rule.pitch_scale = safe_f32(rule.pitch_scale, 1.0).clamp(0.1, 4.0);
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = AudioBankRuntime::default();
    }
}

/// Curated built-in Wwise Event -> Native Procedural/Randomizer mapping so standard events
/// (`Play_Footstep`, `Play_Fireball`, `Play_HealShrine`, `Play_GateOpen`, `Play_Bell_Toll`, etc.)
/// work identically out-of-the-box on both Native Emulation and real Wwise SoundBanks!
pub fn default_gameplay_event_map() -> Vec<NativeEventMapping> {
    let mut footstep_switches = BTreeMap::new();
    footstep_switches.insert(
        "Stone".to_string(),
        AudioStreamSource::Procedural {
            preset: SynthPreset::FootstepStone,
        },
    );
    footstep_switches.insert(
        "Wood".to_string(),
        AudioStreamSource::Procedural {
            preset: SynthPreset::FootstepWood,
        },
    );
    footstep_switches.insert(
        "Water".to_string(),
        AudioStreamSource::Procedural {
            preset: SynthPreset::FootstepWater,
        },
    );
    footstep_switches.insert(
        "Ice".to_string(),
        AudioStreamSource::Procedural {
            preset: SynthPreset::FootstepIce,
        },
    );

    vec![
        NativeEventMapping {
            event_name: "Play_Footstep".to_string(),
            stream: AudioStreamSource::Randomizer {
                variants: vec![AudioStreamSource::Procedural {
                    preset: SynthPreset::FootstepStone,
                }],
                pitch_jitter: 0.12,
                volume_jitter_db: 1.5,
            },
            bus: "SFX".to_string(),
            volume_db: -4.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: Some("Surface".to_string()),
            switch_overrides: footstep_switches,
        },
        NativeEventMapping {
            event_name: "Play_SwordSlash".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::SwordSlash,
            },
            bus: "SFX".to_string(),
            volume_db: -2.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_Fireball".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::FireballExplosion,
            },
            bus: "SFX".to_string(),
            volume_db: 0.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_FrostNova".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::FrostChime,
            },
            bus: "SFX".to_string(),
            volume_db: -2.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_Lightning".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::LightningZap,
            },
            bus: "SFX".to_string(),
            volume_db: -1.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_HealShrine".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::HealShrineChord,
            },
            bus: "SFX".to_string(),
            volume_db: -2.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_GateOpen".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::GateRumble,
            },
            bus: "SFX".to_string(),
            volume_db: -1.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_Bell_Toll".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::BellToll,
            },
            bus: "SFX".to_string(),
            volume_db: 0.0,
            pitch_scale: 1.0,
            looping: false,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_Fountain_Loop".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::AmbientFountainLoop,
            },
            bus: "Ambient".to_string(),
            volume_db: -5.0,
            pitch_scale: 1.0,
            looping: true,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_Campfire_Loop".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::CampfireCrackleLoop,
            },
            bus: "Ambient".to_string(),
            volume_db: -4.0,
            pitch_scale: 1.0,
            looping: true,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
        NativeEventMapping {
            event_name: "Play_Wind_Loop".to_string(),
            stream: AudioStreamSource::Procedural {
                preset: SynthPreset::AmbientWindLoop,
            },
            bus: "Ambient".to_string(),
            volume_db: -8.0,
            pitch_scale: 1.0,
            looping: true,
            switch_group: None,
            switch_overrides: BTreeMap::new(),
        },
    ]
}
