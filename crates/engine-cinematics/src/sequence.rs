//! Data-driven Multi-Track Nested Level Sequencer (`.seq.ron`).
//! Separates pure-function State tracks `f(t)` (reversible lossless scrub)
//! from forward-crossing Impulse tracks `(prev_t, curr_t]` (silent on backward scrub).

use engine_curve::{Curve1D, Easing};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MAX_SUBSEQ_DEPTH: usize = 8;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SequenceLoopMode {
    #[default]
    Once,
    Loop,
    PingPong,
}

/// Portable binding resolving a track to an entity in any scene or prefab.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum TrackBinding {
    EntityName(String),
    EntityId(u64),
    Tag(String),
    SelfEntity,
}

impl Default for TrackBinding {
    fn default() -> Self {
        Self::SelfEntity
    }
}

/// Camera cut or smooth blend segment on a `CameraCutTrack`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CameraCutSegment {
    pub start: f32,
    pub end: f32,
    pub camera_binding: TrackBinding,
    #[serde(default)]
    pub blend_in_sec: f32,
    #[serde(default = "default_ease")]
    pub blend_easing: Easing,
    #[serde(default)]
    pub fov_override: Option<f32>,
    #[serde(default)]
    pub roll_deg_override: Option<f32>,
    #[serde(default)]
    pub trauma_impulse: f32,
}

fn default_ease() -> Easing {
    Easing::EaseInOut
}

/// Sparse TRS keyframe on a `TransformTrack`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransformKey {
    pub time: f32,
    #[serde(default)]
    pub pos: Option<[f32; 3]>,
    #[serde(default)]
    pub rot_deg: Option<[f32; 3]>,
    #[serde(default)]
    pub scale: Option<[f32; 3]>,
    #[serde(default = "default_ease")]
    pub easing: Easing,
}

/// Skeletal animation clip segment evaluated deterministically at absolute `t`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkeletalAnimSegment {
    pub start: f32,
    pub end: f32,
    pub clip_name: String,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default = "default_one")]
    pub weight: f32,
    #[serde(default = "default_true")]
    pub looping: bool,
}

fn default_one() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}

/// Lighting, emissive material & render-style keyframe (sun / point / spot / rect light,
/// entity emissive intensity/color, or scene exposure / bloom / fog).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LightingStyleKey {
    pub time: f32,
    #[serde(default)]
    pub light_intensity: Option<f32>,
    #[serde(default)]
    pub light_color: Option<[f32; 3]>,
    #[serde(default)]
    pub emissive_intensity: Option<f32>,
    #[serde(default)]
    pub emissive_color: Option<[f32; 3]>,
    #[serde(default)]
    pub exposure_ev: Option<f32>,
    #[serde(default)]
    pub bloom_intensity: Option<f32>,
    #[serde(default)]
    pub fog_density: Option<f32>,
    #[serde(default)]
    pub sun_azimuth_deg: Option<f32>,
    #[serde(default)]
    pub sun_elevation_deg: Option<f32>,
    #[serde(default = "default_ease")]
    pub easing: Easing,
}

/// Impulse VFX or volumetric burst marker (fires on forward crossing only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VfxImpulseEvent {
    pub time: f32,
    pub recipe_uri: String,
    #[serde(default)]
    pub pos_offset: [f32; 3],
    #[serde(default = "default_up")]
    pub normal: [f32; 3],
    #[serde(default = "default_one")]
    pub scale: f32,
}

fn default_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

/// Impulse Wwise/native audio marker (fires on forward crossing only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioImpulseEvent {
    pub time: f32,
    pub event_name: String,
    #[serde(default)]
    pub switch_group: Option<String>,
    #[serde(default)]
    pub switch_state: Option<String>,
    #[serde(default)]
    pub state_group: Option<String>,
    #[serde(default)]
    pub state_value: Option<String>,
}

/// Generic gameplay/script/contact event marker (fires on forward crossing only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SequenceEventMarker {
    pub time: f32,
    pub event_name: String,
    #[serde(default)]
    pub payload_json: serde_json::Value,
    /// Optional Material Contact shortcut (`surface_a`, `surface_b`, `kind`, `impulse`) wired to M2.
    #[serde(default)]
    pub contact_surface_a: Option<String>,
    #[serde(default)]
    pub contact_surface_b: Option<String>,
    #[serde(default)]
    pub contact_kind: Option<String>,
}

/// Nested Sub-Sequence clip segment (supports cycle detection & depth limit).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubSequenceSegment {
    pub start: f32,
    pub end: f32,
    pub sequence_uri: String,
    #[serde(default)]
    pub inline_sequence: Option<Box<SequenceAsset>>,
    #[serde(default)]
    pub start_offset: f32,
    #[serde(default = "default_one")]
    pub time_scale: f32,
    #[serde(default)]
    pub loop_sub: bool,
}

/// Multi-track sequence union (externally tagged for RON 0.8 + JSON compatibility).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum SequenceTrack {
    // ── State tracks (pure function f(t), reversible scrub) ──
    CameraCut {
        name: String,
        #[serde(default)]
        segments: Vec<CameraCutSegment>,
    },
    Transform {
        name: String,
        binding: TrackBinding,
        #[serde(default)]
        keys: Vec<TransformKey>,
        /// Optional spline rail binding + normalized progress curve (`t -> spline_t`).
        #[serde(default)]
        spline_rail_binding: Option<TrackBinding>,
        #[serde(default)]
        spline_progress: Option<Curve1D>,
    },
    SkeletalAnim {
        name: String,
        binding: TrackBinding,
        #[serde(default)]
        segments: Vec<SkeletalAnimSegment>,
    },
    LightingAndStyle {
        name: String,
        #[serde(default)]
        binding: Option<TrackBinding>,
        #[serde(default)]
        keys: Vec<LightingStyleKey>,
    },
    AudioRtpc {
        name: String,
        rtpc_name: String,
        #[serde(default)]
        binding: Option<TrackBinding>,
        curve: Curve1D,
    },
    // ── Impulse tracks (forward-crossing (prev_t, curr_t] only) ──
    VfxAndVolume {
        name: String,
        #[serde(default)]
        binding: Option<TrackBinding>,
        #[serde(default)]
        events: Vec<VfxImpulseEvent>,
    },
    AudioEvent {
        name: String,
        #[serde(default)]
        binding: Option<TrackBinding>,
        #[serde(default)]
        events: Vec<AudioImpulseEvent>,
    },
    EventMarker {
        name: String,
        #[serde(default)]
        binding: Option<TrackBinding>,
        #[serde(default)]
        markers: Vec<SequenceEventMarker>,
    },
    // ── Nested Sub-Sequence track ──
    SubSequence {
        name: String,
        #[serde(default)]
        segments: Vec<SubSequenceSegment>,
    },
}

impl SequenceTrack {
    pub fn name(&self) -> &str {
        match self {
            Self::CameraCut { name, .. }
            | Self::Transform { name, .. }
            | Self::SkeletalAnim { name, .. }
            | Self::LightingAndStyle { name, .. }
            | Self::AudioRtpc { name, .. }
            | Self::VfxAndVolume { name, .. }
            | Self::AudioEvent { name, .. }
            | Self::EventMarker { name, .. }
            | Self::SubSequence { name, .. } => name,
        }
    }

    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::CameraCut { .. } => "camera_cut",
            Self::Transform { .. } => "transform",
            Self::SkeletalAnim { .. } => "skeletal_anim",
            Self::LightingAndStyle { .. } => "lighting_style",
            Self::AudioRtpc { .. } => "audio_rtpc",
            Self::VfxAndVolume { .. } => "vfx_volume",
            Self::AudioEvent { .. } => "audio_event",
            Self::EventMarker { .. } => "event_marker",
            Self::SubSequence { .. } => "sub_sequence",
        }
    }
}

/// Top-level `.seq.ron` Multi-Track Nested Level Sequence asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SequenceAsset {
    pub name: String,
    #[serde(default = "default_duration")]
    pub duration: f32,
    #[serde(default = "default_fps")]
    pub fps: f32,
    /// Optional quantization frame rate (e.g., 12.0 fps) to align pixel-art character & camera motion.
    #[serde(default)]
    pub quantize_fps: Option<f32>,
    #[serde(default)]
    pub loop_mode: SequenceLoopMode,
    #[serde(default)]
    pub tracks: Vec<SequenceTrack>,
}

fn default_duration() -> f32 {
    4.0
}
fn default_fps() -> f32 {
    30.0
}

impl Default for SequenceAsset {
    fn default() -> Self {
        Self {
            name: "UntitledSequence".into(),
            duration: default_duration(),
            fps: default_fps(),
            quantize_fps: None,
            loop_mode: SequenceLoopMode::Once,
            tracks: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SequenceValidationReport {
    pub valid: bool,
    pub track_count: usize,
    pub duration: f32,
    pub max_subsequence_depth: usize,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

impl SequenceAsset {
    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize SequenceAsset: {e}"))
    }

    pub fn from_ron(src: &str) -> Result<Self, String> {
        ron::from_str(src).map_err(|e| format!("Failed to parse SequenceAsset RON: {e}"))
    }

    pub fn sanitize(&mut self) {
        self.duration = if self.duration.is_finite() {
            self.duration.clamp(0.05, 3600.0)
        } else {
            default_duration()
        };
        self.fps = if self.fps.is_finite() {
            self.fps.clamp(1.0, 240.0)
        } else {
            default_fps()
        };
        if let Some(q) = self.quantize_fps {
            self.quantize_fps = if q.is_finite() && q >= 1.0 {
                Some(q.clamp(1.0, 120.0))
            } else {
                None
            };
        }
        for tr in &mut self.tracks {
            match tr {
                SequenceTrack::Transform { keys, .. } => {
                    keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                }
                SequenceTrack::LightingAndStyle { keys, .. } => {
                    keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                }
                SequenceTrack::VfxAndVolume { events, .. } => {
                    events.sort_by(|a, b| a.time.total_cmp(&b.time));
                }
                SequenceTrack::AudioEvent { events, .. } => {
                    events.sort_by(|a, b| a.time.total_cmp(&b.time));
                }
                SequenceTrack::EventMarker { markers, .. } => {
                    markers.sort_by(|a, b| a.time.total_cmp(&b.time));
                }
                _ => {}
            }
        }
    }

    /// Validate sequence structure, check for sub-sequence cycles and depth limits (`MAX_SUBSEQ_DEPTH = 8`).
    pub fn validate<F>(&self, root_uri: &str, resolver: &F) -> SequenceValidationReport
    where
        F: Fn(&str) -> Option<SequenceAsset>,
    {
        let mut rep = SequenceValidationReport {
            valid: true,
            track_count: self.tracks.len(),
            duration: self.duration,
            max_subsequence_depth: 0,
            warnings: Vec::new(),
            errors: Vec::new(),
        };
        if !self.duration.is_finite() || self.duration <= 0.0 {
            rep.errors.push("Sequence duration must be finite and > 0".into());
        }
        let mut stack = vec![normalize_uri(root_uri)];
        self.validate_recursive(0, &mut stack, resolver, &mut rep);
        rep.valid = rep.errors.is_empty();
        rep
    }

    fn validate_recursive<F>(
        &self,
        depth: usize,
        uri_stack: &mut Vec<String>,
        resolver: &F,
        rep: &mut SequenceValidationReport,
    ) where
        F: Fn(&str) -> Option<SequenceAsset>,
    {
        rep.max_subsequence_depth = rep.max_subsequence_depth.max(depth);
        if depth > MAX_SUBSEQ_DEPTH {
            rep.errors.push(format!(
                "Sub-sequence nesting depth exceeded MAX_SUBSEQ_DEPTH ({MAX_SUBSEQ_DEPTH})"
            ));
            return;
        }
        for tr in &self.tracks {
            if let SequenceTrack::SubSequence { segments, .. } = tr {
                for seg in segments {
                    if seg.end <= seg.start {
                        rep.warnings.push(format!(
                            "SubSequence '{}' has end ({}) <= start ({})",
                            seg.sequence_uri, seg.end, seg.start
                        ));
                    }
                    let norm = normalize_uri(&seg.sequence_uri);
                    if !norm.is_empty() && uri_stack.contains(&norm) {
                        rep.errors.push(format!(
                            "Cyclic sub-sequence reference detected: '{}' -> '{}'",
                            uri_stack.join(" -> "),
                            seg.sequence_uri
                        ));
                        continue;
                    }
                    let child = seg
                        .inline_sequence
                        .as_deref()
                        .cloned()
                        .or_else(|| resolver(&seg.sequence_uri));
                    if let Some(sub) = child {
                        uri_stack.push(norm);
                        sub.validate_recursive(depth + 1, uri_stack, resolver, rep);
                        uri_stack.pop();
                    } else if !seg.sequence_uri.is_empty() {
                        rep.warnings.push(format!(
                            "Unresolved sub-sequence URI '{}'",
                            seg.sequence_uri
                        ));
                    }
                }
            }
        }
    }

    /// Built-in showcase preset demonstrating multi-camera smooth Blend, Dolly,
    /// Lighting shift, VFX/Audio impulses, and a Nested Sub-Sequence!
    pub fn preset_boss_intro() -> Self {
        let sub_roar = SequenceAsset {
            name: "BossRoarSubSeq".into(),
            duration: 1.5,
            fps: 24.0,
            quantize_fps: None,
            loop_mode: SequenceLoopMode::Once,
            tracks: vec![
                SequenceTrack::Transform {
                    name: "BossRise".into(),
                    binding: TrackBinding::EntityName("BossSentinel".into()),
                    keys: vec![
                        TransformKey {
                            time: 0.0,
                            pos: Some([0.0, 0.7, 0.0]),
                            rot_deg: Some([0.0, 0.0, 0.0]),
                            scale: Some([1.0, 1.0, 1.0]),
                            easing: Easing::EaseOut,
                        },
                        TransformKey {
                            time: 0.75,
                            pos: Some([0.0, 1.35, 0.0]),
                            rot_deg: Some([-8.0, 18.0, 0.0]),
                            scale: Some([1.15, 1.22, 1.15]),
                            easing: Easing::EaseInOut,
                        },
                        TransformKey {
                            time: 1.5,
                            pos: Some([0.0, 0.9, 0.0]),
                            rot_deg: Some([0.0, 0.0, 0.0]),
                            scale: Some([1.05, 1.05, 1.05]),
                            easing: Easing::EaseOut,
                        },
                    ],
                    spline_rail_binding: None,
                    spline_progress: None,
                },
                SequenceTrack::AudioEvent {
                    name: "BossRoarSfx".into(),
                    binding: Some(TrackBinding::EntityName("BossSentinel".into())),
                    events: vec![AudioImpulseEvent {
                        time: 0.25,
                        event_name: "Play_Boss_Roar".into(),
                        switch_group: None,
                        switch_state: None,
                        state_group: None,
                        state_value: None,
                    }],
                },
                SequenceTrack::EventMarker {
                    name: "BossSlamContact".into(),
                    binding: Some(TrackBinding::EntityName("BossSentinel".into())),
                    markers: vec![SequenceEventMarker {
                        time: 0.5,
                        event_name: "boss_roar_peak".into(),
                        payload_json: serde_json::json!({ "phase": "enrage" }),
                        contact_surface_a: Some("metal".into()),
                        contact_surface_b: Some("stone".into()),
                        contact_kind: Some("impact".into()),
                    }],
                },
            ],
        };

        Self {
            name: "BossIntroSequence".into(),
            duration: 3.2,
            fps: 24.0,
            quantize_fps: None,
            loop_mode: SequenceLoopMode::Once,
            tracks: vec![
                SequenceTrack::CameraCut {
                    name: "DirectorCuts".into(),
                    segments: vec![
                        CameraCutSegment {
                            start: 0.0,
                            end: 1.4,
                            camera_binding: TrackBinding::EntityName("VCam_WideDolly".into()),
                            blend_in_sec: 0.0,
                            blend_easing: Easing::Linear,
                            fov_override: Some(46.0),
                            roll_deg_override: Some(0.0),
                            trauma_impulse: 0.0,
                        },
                        CameraCutSegment {
                            start: 1.4,
                            end: 3.2,
                            camera_binding: TrackBinding::EntityName("VCam_BossClose".into()),
                            blend_in_sec: 0.75,
                            blend_easing: Easing::EaseInOut,
                            fov_override: Some(36.0),
                            roll_deg_override: Some(-4.5),
                            trauma_impulse: 0.45,
                        },
                    ],
                },
                SequenceTrack::LightingAndStyle {
                    name: "DramaticSun".into(),
                    binding: Some(TrackBinding::EntityName("SunLight".into())),
                    keys: vec![
                        LightingStyleKey {
                            time: 0.0,
                            light_intensity: Some(2.4),
                            light_color: Some([1.0, 0.94, 0.86]),
                            emissive_intensity: None,
                            emissive_color: None,
                            exposure_ev: Some(0.0),
                            bloom_intensity: Some(0.18),
                            fog_density: None,
                            sun_azimuth_deg: Some(32.0),
                            sun_elevation_deg: Some(44.0),
                            easing: Easing::EaseInOut,
                        },
                        LightingStyleKey {
                            time: 2.2,
                            light_intensity: Some(3.1),
                            light_color: Some([1.0, 0.68, 0.48]),
                            emissive_intensity: None,
                            emissive_color: None,
                            exposure_ev: Some(0.25),
                            bloom_intensity: Some(0.42),
                            fog_density: None,
                            sun_azimuth_deg: Some(68.0),
                            sun_elevation_deg: Some(26.0),
                            easing: Easing::EaseInOut,
                        },
                    ],
                },
                SequenceTrack::VfxAndVolume {
                    name: "BossSparks".into(),
                    binding: Some(TrackBinding::EntityName("BossSentinel".into())),
                    events: vec![VfxImpulseEvent {
                        time: 1.65,
                        recipe_uri: "metal_sparks".into(),
                        pos_offset: [0.0, 0.9, 0.4],
                        normal: [0.0, 1.0, 0.0],
                        scale: 1.3,
                    }],
                },
                SequenceTrack::SubSequence {
                    name: "BossRoarNested".into(),
                    segments: vec![SubSequenceSegment {
                        start: 1.2,
                        end: 2.8,
                        sequence_uri: "inline://boss_roar".into(),
                        inline_sequence: Some(Box::new(sub_roar)),
                        start_offset: 0.0,
                        time_scale: 1.0,
                        loop_sub: false,
                    }],
                },
            ],
        }
    }
}

pub fn normalize_uri(uri: &str) -> String {
    uri.trim().replace('\\', "/").to_ascii_lowercase()
}

/// Transient playback runtime state on `SequencerComp` (skipped on serialization, wiped on Stop).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequencerRuntime {
    pub playing: bool,
    pub time: f32,
    pub prev_time: f32,
    pub direction: f32,
    pub completed: bool,
}

/// ECS Component: Level Sequencer player (`type_id = "sequencer"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SequencerComp {
    #[serde(default)]
    pub sequence_uri: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_asset: Option<SequenceAsset>,
    #[serde(default = "default_true")]
    pub auto_play: bool,
    #[serde(default = "default_one")]
    pub play_rate: f32,
    #[serde(default)]
    pub loop_mode_override: Option<SequenceLoopMode>,
    #[serde(skip)]
    #[schemars(skip)]
    pub runtime: SequencerRuntime,
}

impl Default for SequencerComp {
    fn default() -> Self {
        Self {
            sequence_uri: String::new(),
            inline_asset: Some(SequenceAsset::preset_boss_intro()),
            auto_play: false,
            play_rate: 1.0,
            loop_mode_override: None,
            runtime: SequencerRuntime::default(),
        }
    }
}

impl SequencerComp {
    pub fn sanitize(&mut self) {
        self.play_rate = if self.play_rate.is_finite() {
            self.play_rate.clamp(-8.0, 8.0)
        } else {
            1.0
        };
        if let Some(ref mut a) = self.inline_asset {
            a.sanitize();
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = SequencerRuntime::default();
    }
}
