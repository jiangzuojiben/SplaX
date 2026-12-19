use crate::bus::{AudioBusLayout, BusMeterAtomics, BusMixer, MASTER_BUS_NAME};
use crate::codec::decode_audio_file;
use crate::dsp::{AudioEffectInstance, BiquadFilterInstance, FilterMode, FreeverbInstance};
use crate::synth::synthesize_preset;
use crate::types::{
    AttenuationModel, AudioBuffer, AudioBusTelemetry, AudioFrame, AudioStreamSource,
    AudioTransform3D, AudioVoiceTelemetry, MAX_NATIVE_VOICES, PlayingId,
    SynthPreset, db_to_linear, safe_f32,
};
use glam::Vec3;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

/// Spatial & attenuation settings attached to a live playing voice.
#[derive(Clone, Debug)]
pub struct VoiceSpatialParams {
    pub is_3d: bool,
    pub transform: AudioTransform3D,
    pub attenuation: AttenuationModel,
    pub min_distance: f32,
    pub max_distance: f32,
    pub rolloff: f32,
    pub cone_inner_deg: f32,
    pub cone_outer_deg: f32,
    pub cone_outer_gain_db: f32,
    pub doppler_factor: f32,
    /// `[0.0, 1.0]` direct-path acoustic obstruction (low-pass muffling + slight level drop).
    pub obstruction: f32,
    /// `[0.0, 1.0]` full acoustic occlusion (stronger LPF + stronger volume drop).
    pub occlusion: f32,
    /// `[0.0, 1.0]` room reverb send wetness driven by `AudioRoomComp` + Portal opening.
    pub room_reverb_wet: f32,
}

impl Default for VoiceSpatialParams {
    fn default() -> Self {
        Self {
            is_3d: false,
            transform: AudioTransform3D::default(),
            attenuation: AttenuationModel::InverseDistance,
            min_distance: 1.5,
            max_distance: 28.0,
            rolloff: 1.0,
            cone_inner_deg: 360.0,
            cone_outer_deg: 360.0,
            cone_outer_gain_db: -6.0,
            doppler_factor: 0.35,
            obstruction: 0.0,
            occlusion: 0.0,
            room_reverb_wet: 0.0,
        }
    }
}

/// Request to spawn a new voice inside `AudioServer`.
#[derive(Clone, Debug)]
pub struct PlayVoiceRequest {
    pub entity_id: Option<u64>,
    pub label: String,
    pub source: AudioStreamSource,
    pub bus: String,
    pub volume_db: f32,
    pub pitch_scale: f32,
    pub looping: bool,
    pub spatial: VoiceSpatialParams,
}

/// Rule mapping a Wwise Event name onto a Native `AudioServer` sound (for zero-SDK Wwise semantic emulation).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct NativeEventMapping {
    pub event_name: String,
    pub stream: AudioStreamSource,
    #[serde(default = "default_sfx_bus")]
    pub bus: String,
    #[serde(default)]
    pub volume_db: f32,
    #[serde(default = "default_one")]
    pub pitch_scale: f32,
    #[serde(default)]
    pub looping: bool,
    /// Optional Wwise Switch group consulted to pick per-surface / per-variant preset overrides.
    #[serde(default)]
    pub switch_group: Option<String>,
    #[serde(default)]
    pub switch_overrides: BTreeMap<String, AudioStreamSource>,
}

fn default_sfx_bus() -> String {
    "SFX".to_string()
}
fn default_one() -> f32 {
    1.0
}

struct ActiveVoice {
    playing_id: PlayingId,
    entity_id: Option<u64>,
    label: String,
    bus_name: String,
    bus_idx: usize,
    buffer: Arc<AudioBuffer>,
    cursor: f64,
    volume_linear: f32,
    pitch_scale: f32,
    looping: bool,
    spatial: VoiceSpatialParams,
    /// Smoothly tracked obstruction/occlusion `[0, 1]` to prevent zipper noise when doors open.
    smooth_muffle: f32,
    /// Smoothly tracked occlusion linear gain `[0.22, 1.0]`.
    smooth_occ_atten: f32,
    /// Per-voice occlusion low-pass filter (Godot `attenuation_filter` / Wwise LPF equivalent).
    occlusion_lpf: BiquadFilterInstance,
    /// Anti-click 5ms fade-out counter (`None` = active, `Some(rem)` = fading out).
    fade_out_remaining: Option<usize>,
    fade_out_total: usize,
    last_gain: f32,
}

/// Real-time Godot-style mixing server (`servers/audio_server.cpp` architecture).
pub struct AudioServerCore {
    pub mix_rate: u32,
    pub bus_mixer: BusMixer,
    pub layout: AudioBusLayout,
    pub listener: AudioTransform3D,
    /// Dedicated auxiliary Freeverb engine for `AudioRoomComp` spatial sends.
    pub room_reverb: FreeverbInstance,
    pub room_reverb_buf: Vec<AudioFrame>,
    pub room_reverb_size: f32,
    pub room_reverb_damping: f32,
    /// Tail countdown so room reverb decays smoothly after voices finish instead of truncating.
    room_reverb_tail_frames: usize,
    voices: Vec<ActiveVoice>,
    next_playing_id: u32,
    synth_cache: HashMap<SynthPreset, Arc<AudioBuffer>>,
    file_cache: HashMap<String, Arc<AudioBuffer>>,
    rng_state: u64,
}

impl AudioServerCore {
    pub fn new(mix_rate: u32, layout: AudioBusLayout) -> Self {
        let sr = mix_rate.max(8_000);
        let mut clean_layout = layout;
        clean_layout.sanitize();
        let bus_mixer = BusMixer::from_layout(clean_layout.clone(), sr);
        Self {
            mix_rate: sr,
            bus_mixer,
            layout: clean_layout,
            listener: AudioTransform3D::default(),
            room_reverb: FreeverbInstance::new(0.75, 0.35, 0.90, 1.0, 0.0, true, sr),
            room_reverb_buf: Vec::new(),
            room_reverb_size: 0.75,
            room_reverb_damping: 0.35,
            room_reverb_tail_frames: 0,
            voices: Vec::with_capacity(MAX_NATIVE_VOICES),
            next_playing_id: 1,
            synth_cache: HashMap::new(),
            file_cache: HashMap::new(),
            rng_state: 0xC0DE_C1A0_5EED_1234,
        }
    }

    pub fn has_cached_file(&self, uri: &str) -> bool {
        self.file_cache.contains_key(uri)
    }

    pub fn insert_cached_file(&mut self, uri: String, buffer: Arc<AudioBuffer>) {
        self.file_cache.insert(uri, buffer);
    }

    /// Evict all decoded audio file buffers so edited `.wav`/`.ogg`/`.mp3`/`.flac` files
    /// re-decode from disk on next playback (already-playing voices keep their `Arc<AudioBuffer>`).
    pub fn clear_file_cache(&mut self) -> usize {
        let count = self.file_cache.len();
        self.file_cache.clear();
        count
    }

    fn next_rand_unit(&mut self) -> f32 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.rng_state >> 40) as u32) as f32 / ((1u32 << 24) as f32)
    }

    pub fn set_bus_layout(&mut self, mut layout: AudioBusLayout) {
        layout.sanitize();
        self.bus_mixer = BusMixer::from_layout(layout.clone(), self.mix_rate);
        self.layout = layout;
        // Re-resolve voice bus indices after layout swap
        for v in &mut self.voices {
            v.bus_idx = self.bus_mixer.bus_index(&v.bus_name);
        }
    }

    pub fn set_bus_params(
        &mut self,
        bus_name: &str,
        volume_db: Option<f32>,
        mute: Option<bool>,
        solo: Option<bool>,
        bypass_fx: Option<bool>,
    ) -> Result<(), String> {
        let Some(b) = self.layout.find_bus_mut(bus_name) else {
            return Err(format!("Audio bus '{bus_name}' not found"));
        };
        if let Some(v) = volume_db {
            b.volume_db = safe_f32(v, b.volume_db).clamp(-80.0, 12.0);
        }
        if let Some(m) = mute {
            b.mute = m;
        }
        if let Some(s) = solo {
            b.solo = s;
        }
        if let Some(bf) = bypass_fx {
            b.bypass_fx = bf;
        }
        // Apply live to runtime bus without tearing down DSP filter history
        let idx = self.bus_mixer.bus_index(bus_name);
        if let Some(rb) = self.bus_mixer.buses.get_mut(idx) {
            if let Some(v) = volume_db {
                rb.def.volume_db = safe_f32(v, rb.def.volume_db).clamp(-80.0, 12.0);
            }
            if let Some(m) = mute {
                rb.def.mute = m;
            }
            if let Some(s) = solo {
                rb.def.solo = s;
            }
            if let Some(bf) = bypass_fx {
                rb.def.bypass_fx = bf;
            }
        }
        Ok(())
    }

    pub fn set_room_reverb_params(&mut self, room_size: f32, damping: f32) {
        let rs = safe_f32(room_size, 0.75).clamp(0.1, 0.98);
        let dp = safe_f32(damping, 0.35).clamp(0.05, 0.95);
        if (rs - self.room_reverb_size).abs() > 1e-3 || (dp - self.room_reverb_damping).abs() > 1e-3
        {
            self.room_reverb_size = rs;
            self.room_reverb_damping = dp;
            self.room_reverb.update_params(rs, dp, 0.92, 1.0, 0.0);
        }
    }

    pub fn resolve_buffer(&mut self, source: &AudioStreamSource) -> Result<(Arc<AudioBuffer>, f32, f32), String> {
        self.resolve_buffer_depth(source, 0)
    }

    fn resolve_buffer_depth(
        &mut self,
        source: &AudioStreamSource,
        depth: usize,
    ) -> Result<(Arc<AudioBuffer>, f32, f32), String> {
        if depth > 8 {
            return Err("AudioStreamSource::Randomizer nesting depth exceeded".to_string());
        }
        match source {
            AudioStreamSource::Procedural { preset } => {
                let rate = self.mix_rate;
                let buf = self
                    .synth_cache
                    .entry(*preset)
                    .or_insert_with(|| Arc::new(synthesize_preset(*preset, rate)))
                    .clone();
                Ok((buf, 1.0, 0.0))
            }
            AudioStreamSource::File { uri } => {
                if let Some(cached) = self.file_cache.get(uri) {
                    return Ok((Arc::clone(cached), 1.0, 0.0));
                }
                let buf = Arc::new(decode_audio_file(Path::new(uri), self.mix_rate)?);
                self.file_cache.insert(uri.clone(), Arc::clone(&buf));
                Ok((buf, 1.0, 0.0))
            }
            AudioStreamSource::Randomizer {
                variants,
                pitch_jitter,
                volume_jitter_db,
            } => {
                if variants.is_empty() {
                    return Err("AudioStreamSource::Randomizer has no variants".to_string());
                }
                let pick = ((self.next_rand_unit() * variants.len() as f32) as usize)
                    .min(variants.len() - 1);
                let (buf, base_p, base_db) = self.resolve_buffer_depth(&variants[pick], depth + 1)?;
                let pj = safe_f32(*pitch_jitter, 0.0).clamp(0.0, 0.5);
                let vj = safe_f32(*volume_jitter_db, 0.0).clamp(0.0, 12.0);
                let dp = (self.next_rand_unit() * 2.0 - 1.0) * pj;
                let dv = (self.next_rand_unit() * 2.0 - 1.0) * vj;
                Ok((buf, (base_p * (1.0 + dp)).clamp(0.25, 4.0), base_db + dv))
            }
        }
    }

    pub fn play_voice(&mut self, mut req: PlayVoiceRequest) -> Result<PlayingId, String> {
        let (buffer, rand_pitch, rand_db) = self.resolve_buffer(&req.source)?;
        if self.voices.len() >= MAX_NATIVE_VOICES {
            // Voice stealing: evict oldest non-looping voice, else oldest voice
            if let Some(evict) = self.voices.iter().position(|v| !v.looping) {
                self.voices.remove(evict);
            } else {
                self.voices.remove(0);
            }
        }
        // Sanitize all spatial fields up front so NaN/Inf can never enter the audio mix loop
        req.spatial.transform = req.spatial.transform.sanitized();
        req.spatial.obstruction = safe_f32(req.spatial.obstruction, 0.0).clamp(0.0, 1.0);
        req.spatial.occlusion = safe_f32(req.spatial.occlusion, 0.0).clamp(0.0, 1.0);
        req.spatial.room_reverb_wet = safe_f32(req.spatial.room_reverb_wet, 0.0).clamp(0.0, 1.0);
        req.spatial.min_distance = safe_f32(req.spatial.min_distance, 1.5).clamp(0.05, 500.0);
        req.spatial.max_distance = safe_f32(req.spatial.max_distance, 28.0)
            .clamp(req.spatial.min_distance + 0.1, 2_000.0);
        req.spatial.rolloff = safe_f32(req.spatial.rolloff, 1.0).clamp(0.0, 8.0);

        let id = PlayingId(self.next_playing_id);
        self.next_playing_id = self.next_playing_id.wrapping_add(1).max(1);
        let bus_name = if req.bus.trim().is_empty() {
            MASTER_BUS_NAME.to_string()
        } else {
            req.bus
        };
        let bus_idx = self.bus_mixer.bus_index(&bus_name);
        let muffle = req.spatial.obstruction.max(req.spatial.occlusion);
        let occ_atten = (1.0 - req.spatial.obstruction * 0.25 - req.spatial.occlusion * 0.45)
            .clamp(0.22, 1.0);
        let cutoff = muffle_to_cutoff_hz(muffle);
        let lpf = BiquadFilterInstance::new(FilterMode::LowPass, cutoff, 0.707, true, self.mix_rate);
        let fade_samples = ((self.mix_rate as f32) * 0.005).round() as usize;

        self.voices.push(ActiveVoice {
            playing_id: id,
            entity_id: req.entity_id,
            label: req.label,
            bus_name,
            bus_idx,
            buffer,
            cursor: 0.0,
            volume_linear: db_to_linear(safe_f32(req.volume_db, 0.0) + rand_db),
            pitch_scale: (safe_f32(req.pitch_scale, 1.0) * rand_pitch).clamp(0.1, 4.0),
            looping: req.looping,
            spatial: req.spatial,
            smooth_muffle: muffle,
            smooth_occ_atten: occ_atten,
            occlusion_lpf: lpf,
            fade_out_remaining: None,
            fade_out_total: fade_samples.max(32),
            last_gain: 0.0,
        });
        Ok(id)
    }

    pub fn stop_playing_id(&mut self, id: PlayingId) {
        for v in &mut self.voices {
            if v.playing_id == id && v.fade_out_remaining.is_none() {
                v.fade_out_remaining = Some(v.fade_out_total);
            }
        }
    }

    pub fn stop_entity(&mut self, entity_id: u64) {
        for v in &mut self.voices {
            if v.entity_id == Some(entity_id) && v.fade_out_remaining.is_none() {
                v.fade_out_remaining = Some(v.fade_out_total);
            }
        }
    }

    pub fn stop_all_immediate(&mut self) {
        self.voices.clear();
        self.bus_mixer.reset_dsp();
        self.room_reverb.reset();
        self.room_reverb_tail_frames = 0;
    }

    pub fn update_entity_spatial(
        &mut self,
        entity_id: u64,
        transform: AudioTransform3D,
        obstruction: f32,
        occlusion: f32,
        room_reverb_wet: f32,
    ) {
        let clean_tr = transform.sanitized();
        let obs = safe_f32(obstruction, 0.0).clamp(0.0, 1.0);
        let occ = safe_f32(occlusion, 0.0).clamp(0.0, 1.0);
        let wet = safe_f32(room_reverb_wet, 0.0).clamp(0.0, 1.0);
        for v in &mut self.voices {
            if v.entity_id == Some(entity_id) {
                v.spatial.transform = clean_tr;
                v.spatial.obstruction = obs;
                v.spatial.occlusion = occ;
                v.spatial.room_reverb_wet = wet;
            }
        }
    }

    /// Batched spatial update for multiple entities in a single lock acquisition, writing per-entity
    /// `has_active_voice` flags into `active_out` (reusing its allocation).
    /// Each tuple is `(entity_id, transform, obstruction, occlusion, room_reverb_wet)`.
    pub fn update_entities_spatial_batch_into(
        &mut self,
        updates: &[(u64, AudioTransform3D, f32, f32, f32)],
        active_out: &mut Vec<bool>,
    ) {
        active_out.clear();
        active_out.resize(updates.len(), false);
        if updates.is_empty() || self.voices.is_empty() {
            return;
        }
        if updates.len() <= 16 {
            for v in &mut self.voices {
                let Some(eid) = v.entity_id else {
                    continue;
                };
                if let Some((idx, &(_, tr, obs, occ, wet))) =
                    updates.iter().enumerate().find(|(_, u)| u.0 == eid)
                {
                    v.spatial.transform = tr.sanitized();
                    v.spatial.obstruction = safe_f32(obs, 0.0).clamp(0.0, 1.0);
                    v.spatial.occlusion = safe_f32(occ, 0.0).clamp(0.0, 1.0);
                    v.spatial.room_reverb_wet = safe_f32(wet, 0.0).clamp(0.0, 1.0);
                    if v.fade_out_remaining.is_none() {
                        active_out[idx] = true;
                    }
                }
            }
        } else {
            let mut lookup: HashMap<u64, usize> = HashMap::with_capacity(updates.len());
            for (idx, &(eid, ..)) in updates.iter().enumerate() {
                lookup.insert(eid, idx);
            }
            for v in &mut self.voices {
                let Some(eid) = v.entity_id else {
                    continue;
                };
                if let Some(&idx) = lookup.get(&eid) {
                    let (_, tr, obs, occ, wet) = updates[idx];
                    v.spatial.transform = tr.sanitized();
                    v.spatial.obstruction = safe_f32(obs, 0.0).clamp(0.0, 1.0);
                    v.spatial.occlusion = safe_f32(occ, 0.0).clamp(0.0, 1.0);
                    v.spatial.room_reverb_wet = safe_f32(wet, 0.0).clamp(0.0, 1.0);
                    if v.fade_out_remaining.is_none() {
                        active_out[idx] = true;
                    }
                }
            }
        }
    }

    /// Batched spatial update returning per-entity `has_active_voice` flags in one mutex lock.
    pub fn update_entities_spatial_batch(
        &mut self,
        updates: &[(u64, AudioTransform3D, f32, f32, f32)],
    ) -> Vec<bool> {
        let mut active = Vec::with_capacity(updates.len());
        self.update_entities_spatial_batch_into(updates, &mut active);
        active
    }

    /// Populate `out` with `lowercase_bus_name -> max(peak_db_l, peak_db_r)` using only atomic meter loads
    /// (zero `AudioTelemetrySnapshot` / voice / event-log cloning).
    pub fn bus_peaks_lowercase_into(&self, out: &mut HashMap<String, f32>) {
        out.clear();
        out.reserve(self.bus_mixer.buses.len());
        for b in &self.bus_mixer.buses {
            let (peak_l, peak_r, _) = b.meters.load_db();
            out.insert(b.def.name.to_ascii_lowercase(), peak_l.max(peak_r));
        }
    }

    /// Lightweight single-lock bus peak telemetry (`lowercase_bus_name -> peak_db`).
    pub fn bus_peaks_lowercase(&self) -> HashMap<String, f32> {
        let mut out = HashMap::with_capacity(self.bus_mixer.buses.len());
        self.bus_peaks_lowercase_into(&mut out);
        out
    }

    /// Clone lock-free `Arc<BusMeterAtomics>` handles for each bus so callers can read live VU peaks
    /// across frames without locking `AudioServerCore` at all.
    pub fn bus_meter_handles(&self) -> Vec<(String, Arc<BusMeterAtomics>)> {
        self.bus_mixer
            .buses
            .iter()
            .map(|b| (b.def.name.to_ascii_lowercase(), Arc::clone(&b.meters)))
            .collect()
    }

    /// Combined per-tick synchronization helper: updates listener, optional room reverb params,
    /// batched spatial voice transforms, active-voice flags, and optional bus peaks in ONE lock!
    pub fn sync_tick_batch(
        &mut self,
        listener: AudioTransform3D,
        room_reverb: Option<(f32, f32)>,
        updates: &[(u64, AudioTransform3D, f32, f32, f32)],
        active_out: &mut Vec<bool>,
        peaks_out: Option<&mut HashMap<String, f32>>,
    ) {
        self.listener = listener.sanitized();
        if let Some((room_size, damping)) = room_reverb {
            self.set_room_reverb_params(room_size, damping);
        }
        self.update_entities_spatial_batch_into(updates, active_out);
        if let Some(peaks) = peaks_out {
            self.bus_peaks_lowercase_into(peaks);
        }
    }

    pub fn update_entity_mix_mod(&mut self, entity_id: u64, volume_db: f32, pitch_scale: f32) {
        let lin = db_to_linear(safe_f32(volume_db, 0.0));
        let pitch = safe_f32(pitch_scale, 1.0).clamp(0.1, 4.0);
        for v in &mut self.voices {
            if v.entity_id == Some(entity_id) {
                v.volume_linear = lin;
                v.pitch_scale = pitch;
            }
        }
    }

    pub fn has_active_voice_for_entity(&self, entity_id: u64) -> bool {
        self.voices
            .iter()
            .any(|v| v.entity_id == Some(entity_id) && v.fade_out_remaining.is_none())
    }

    /// Mix one block of `output.len()` stereo frames through Voices -> 3D Spatializer -> Room Reverb -> Bus DAG.
    pub fn mix_block(&mut self, output: &mut [AudioFrame]) {
        let n = output.len();
        if n == 0 {
            return;
        }
        self.bus_mixer.clear_buffers(n);
        self.room_reverb_buf.clear();
        self.room_reverb_buf.resize(n, AudioFrame::ZERO);

        let listener = self.listener.sanitized();
        let l_pos = Vec3::from(listener.pos);
        let l_fwd = Vec3::from(listener.forward);
        let l_up = Vec3::from(listener.up);
        let l_right = l_fwd.cross(l_up).normalize_or_zero();
        let l_vel = Vec3::from(listener.velocity);
        let mut any_reverb_send = false;
        let smooth_alpha = 1.0 - (-(n as f32) / (0.04 * self.mix_rate.max(8_000) as f32)).exp();

        let mut i = 0;
        while i < self.voices.len() {
            let mut finished = false;
            {
                let v = &mut self.voices[i];
                let (gain_l, gain_r, doppler_pitch, total_gain) = if v.spatial.is_3d {
                    compute_3d_spatial_gains(&v.spatial, l_pos, l_right, l_vel)
                } else {
                    (1.0, 1.0, 1.0, 1.0)
                };

                // Block-size-independent time smoothing (~40 ms) for occlusion LPF & attenuation
                let target_muffle = v.spatial.obstruction.max(v.spatial.occlusion).clamp(0.0, 1.0);
                v.smooth_muffle += (target_muffle - v.smooth_muffle) * smooth_alpha;
                let use_lpf = v.smooth_muffle > 0.01;
                if use_lpf {
                    let cutoff = muffle_to_cutoff_hz(v.smooth_muffle);
                    v.occlusion_lpf
                        .set_params(FilterMode::LowPass, cutoff, 0.707, self.mix_rate);
                }
                let target_occ_atten =
                    (1.0 - v.spatial.obstruction * 0.25 - v.spatial.occlusion * 0.45)
                        .clamp(0.22, 1.0);
                v.smooth_occ_atten += (target_occ_atten - v.smooth_occ_atten) * smooth_alpha;
                let occ_atten = v.smooth_occ_atten;

                let bus_idx = v.bus_idx.min(self.bus_mixer.buses.len().saturating_sub(1));
                let bus_direct_audible = self.bus_mixer.is_bus_direct_audible(bus_idx);
                let final_l = if bus_direct_audible {
                    v.volume_linear * gain_l * occ_atten
                } else {
                    0.0
                };
                let final_r = if bus_direct_audible {
                    v.volume_linear * gain_r * occ_atten
                } else {
                    0.0
                };
                v.last_gain = if bus_direct_audible {
                    (v.volume_linear * total_gain * occ_atten).clamp(0.0, 4.0)
                } else {
                    0.0
                };
                let step = (v.pitch_scale * doppler_pitch).clamp(0.15, 4.0) as f64;
                let buf_frames = &v.buffer.frames;
                let buf_len = buf_frames.len();
                let reverb_send = if v.spatial.is_3d && bus_direct_audible {
                    v.spatial.room_reverb_wet.clamp(0.0, 1.0)
                } else {
                    0.0
                };

                if buf_len == 0 {
                    finished = true;
                } else {
                    for s_idx in 0..n {
                        let idx0 = v.cursor.floor() as usize;
                        if idx0 >= buf_len {
                            if v.looping {
                                v.cursor %= buf_len as f64;
                            } else {
                                finished = true;
                                break;
                            }
                        }
                        let idx0 = (v.cursor.floor() as usize).min(buf_len - 1);
                        let idx1 = if idx0 + 1 < buf_len {
                            idx0 + 1
                        } else if v.looping {
                            0
                        } else {
                            idx0
                        };
                        let frac = (v.cursor - v.cursor.floor()) as f32;
                        let f0 = buf_frames[idx0];
                        let f1 = buf_frames[idx1];
                        let mut sample = AudioFrame::new(
                            f0.left + (f1.left - f0.left) * frac,
                            f0.right + (f1.right - f0.right) * frac,
                        );
                        if use_lpf {
                            sample = v.occlusion_lpf.process_sample(sample);
                        }
                        let mut fade = 1.0_f32;
                        if let Some(rem) = v.fade_out_remaining.as_mut() {
                            if *rem == 0 {
                                finished = true;
                                break;
                            }
                            fade = *rem as f32 / v.fade_out_total as f32;
                            *rem -= 1;
                        }
                        let mixed = AudioFrame::new(
                            sample.left * final_l * fade,
                            sample.right * final_r * fade,
                        );
                        self.bus_mixer.buses[bus_idx].buffer[s_idx].add_assign(mixed);
                        if reverb_send > 1e-3 {
                            any_reverb_send = true;
                            self.room_reverb_buf[s_idx].add_assign(mixed.scale(reverb_send));
                        }
                        v.cursor += step;
                        if v.looping && v.cursor >= buf_len as f64 {
                            v.cursor %= buf_len as f64;
                        }
                    }
                }
            }
            if finished {
                self.voices.remove(i);
            } else {
                i += 1;
            }
        }

        // Process Spatial Room Reverb auxiliary bus with smooth 3-second tail decay & route into Master
        if any_reverb_send {
            self.room_reverb_tail_frames = (self.mix_rate as usize).saturating_mul(3);
        }
        if self.room_reverb_tail_frames > 0 {
            self.room_reverb.process(&mut self.room_reverb_buf);
            if let Some(master) = self.bus_mixer.buses.first_mut() {
                if !master.def.mute {
                    for (dst, &wet) in master.buffer.iter_mut().zip(self.room_reverb_buf.iter()) {
                        dst.add_assign(wet);
                    }
                }
            }
            self.room_reverb_tail_frames = self.room_reverb_tail_frames.saturating_sub(n);
            if self.room_reverb_tail_frames == 0 {
                self.room_reverb.reset();
            }
        }

        self.bus_mixer.mix_to_output(output);
    }

    pub fn bus_telemetry(&self) -> Vec<AudioBusTelemetry> {
        self.bus_mixer.telemetry()
    }

    pub fn voice_telemetry(&self) -> Vec<AudioVoiceTelemetry> {
        self.voices
            .iter()
            .map(|v| AudioVoiceTelemetry {
                playing_id: v.playing_id.0,
                entity_id: v.entity_id,
                label: v.label.clone(),
                bus: v.bus_name.clone(),
                is_3d: v.spatial.is_3d,
                looping: v.looping,
                obstruction: v.spatial.obstruction,
                occlusion: v.spatial.occlusion,
                gain_linear: v.last_gain,
            })
            .collect()
    }

    pub fn active_voice_count(&self) -> usize {
        self.voices.len()
    }
}

/// Maps `[0.0, 1.0]` acoustic muffle factor logarithmically from `16 kHz` (clear) down to `550 Hz` (heavily occluded).
#[inline]
pub fn muffle_to_cutoff_hz(muffle: f32) -> f32 {
    let m = safe_f32(muffle, 0.0).clamp(0.0, 1.0);
    // Exponential curve matches human perception of low-pass muffling behind walls
    16_000.0 * (550.0_f32 / 16_000.0).powf(m)
}

/// Compute 3D distance attenuation, directivity cone gain, equal-power stereo panning, and Doppler pitch shift.
pub fn compute_3d_spatial_gains(
    spatial: &VoiceSpatialParams,
    listener_pos: Vec3,
    listener_right: Vec3,
    listener_vel: Vec3,
) -> (f32, f32, f32, f32) {
    let src = spatial.transform.sanitized();
    let s_pos = Vec3::from(src.pos);
    let to_src = s_pos - listener_pos;
    let dist = to_src.length();

    // 1. Distance attenuation
    let dist_gain = spatial.attenuation.compute_gain(
        dist,
        spatial.min_distance,
        spatial.max_distance,
        spatial.rolloff,
    );
    if dist_gain <= 1e-5 {
        return (0.0, 0.0, 1.0, 0.0);
    }

    // 2. Directivity cone attenuation
    let mut cone_gain = 1.0_f32;
    let inner_deg = safe_f32(spatial.cone_inner_deg, 360.0).clamp(0.0, 360.0);
    let outer_deg = safe_f32(spatial.cone_outer_deg, 360.0).clamp(inner_deg, 360.0);
    if inner_deg < 359.5 && dist > 1e-4 {
        let dir_to_listener = (-to_src) / dist;
        let s_fwd = Vec3::from(src.forward);
        let angle_deg = s_fwd.dot(dir_to_listener).clamp(-1.0, 1.0).acos().to_degrees() * 2.0;
        if angle_deg > inner_deg {
            let t = ((angle_deg - inner_deg) / (outer_deg - inner_deg).max(1.0)).clamp(0.0, 1.0);
            let outer_lin = db_to_linear(spatial.cone_outer_gain_db);
            cone_gain = 1.0 + (outer_lin - 1.0) * t;
        }
    }

    // 3. Equal-power stereo pan from listener's right axis
    let pan = if dist > 1e-4 && listener_right.length_squared() > 1e-4 {
        (to_src / dist).dot(listener_right).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let pan_angle = (pan + 1.0) * 0.25 * std::f32::consts::PI; // [0, pi/2]
    let pan_l = pan_angle.cos();
    let pan_r = pan_angle.sin();

    // 4. Doppler pitch shift (speed of sound = 343 m/s, safely clamped to [0.5, 2.0])
    let mut doppler = 1.0_f32;
    let df = safe_f32(spatial.doppler_factor, 0.0).clamp(0.0, 2.0);
    if df > 1e-4 && dist > 1e-3 {
        let dir = to_src / dist; // listener -> source
        let s_vel = Vec3::from(src.velocity);
        let v_listener = listener_vel.dot(dir);
        let v_source = s_vel.dot(dir);
        let c = 343.0_f32;
        let num = (c + v_listener * df).clamp(60.0, 680.0);
        let den = (c + v_source * df).clamp(60.0, 680.0);
        doppler = (num / den).clamp(0.5, 2.0);
    }

    let total = (dist_gain * cone_gain).clamp(0.0, 1.0);
    (total * pan_l, total * pan_r, doppler, total)
}
