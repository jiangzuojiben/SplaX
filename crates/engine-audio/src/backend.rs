use crate::bus::AudioBusLayout;
use crate::components::default_gameplay_event_map;
use crate::driver::{
    AudioDriver, CaptureAudioDriver, MixCallback, NullAudioDriver, open_best_hardware_or_null,
};
use crate::server::{AudioServerCore, NativeEventMapping, PlayVoiceRequest, VoiceSpatialParams};
use crate::types::{
    ActiveBackendKind, AudioBackendKind, AudioEventLogEntry, AudioFrame, AudioTelemetrySnapshot,
    AudioTransform3D, DEFAULT_MIX_RATE, MAX_TELEMETRY_EVENTS, PlayingId, safe_f32,
};
use crate::wwise::{
    SplaxWwisePortalParams, SplaxWwiseRoomParams, WwiseDynamicBridge, WwiseManifest, wwise_fnv1_hash,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

/// Data-driven RTPC modulation binding rule (configured by `ProjectManifest` or game scripts,
/// eliminating hardcoded game-specific RTPC names from the closed-source engine core).
#[derive(Clone, Debug)]
pub enum RtpcTargetKind {
    BusVolumeDb {
        bus_name: String,
        in_min: f32,
        in_max: f32,
        out_min_db: f32,
        out_max_db: f32,
    },
    EventPitch {
        event_pattern: String,
        base: f32,
        slope: f32,
        min_val: f32,
        max_val: f32,
    },
    EventVolumeDb {
        event_pattern: String,
        center: f32,
        scale_db: f32,
        min_db: f32,
        max_db: f32,
    },
}

#[derive(Clone, Debug)]
pub struct RtpcBindingRule {
    pub rtpc_name: String,
    pub target: RtpcTargetKind,
}

fn pattern_matches_event(pattern: &str, event: &str) -> bool {
    let p = pattern.trim();
    if p == "*" || p.is_empty() {
        return true;
    }
    if let Some(sub) = p.strip_prefix('*').and_then(|s| s.strip_suffix('*')) {
        return event.to_ascii_lowercase().contains(&sub.to_ascii_lowercase());
    }
    if let Some(prefix) = p.strip_suffix('*') {
        return event
            .to_ascii_lowercase()
            .starts_with(&prefix.to_ascii_lowercase());
    }
    event.eq_ignore_ascii_case(p)
}

/// Optional VFS-backed byte loader for virtual audio URIs (`res://...`, `user://...`),
/// returning `(raw_file_bytes, optional_lowercase_extension_hint)`.
pub type AudioUriLoader =
    Arc<dyn Fn(&str) -> Result<(Vec<u8>, Option<String>), String> + Send + Sync>;

/// Startup output driver mode for `AudioEngine`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AudioDriverMode {
    /// Open real OS hardware via `cpal` (falls back to `NullAudioDriver` if unavailable).
    HardwareOrNull,
    /// Deterministic offline capture driver recording stereo PCM for `splax audio bounce` & tests.
    CaptureOffline,
    /// Silent deterministic null driver.
    Null,
}

/// Unified Godot-style + Audiokinetic Wwise Audio Engine owned by `EngineHost`.
pub struct AudioEngine {
    pub backend_preference: AudioBackendKind,
    pub active_backend: ActiveBackendKind,
    pub driver_mode: AudioDriverMode,
    pub core: Arc<Mutex<AudioServerCore>>,
    driver: Box<dyn AudioDriver>,
    offline_capture_depth: u32,
    pub wwise: Option<WwiseDynamicBridge>,
    pub manifest: WwiseManifest,
    pub event_map: HashMap<String, NativeEventMapping>,
    pub rtpc_bindings: Vec<RtpcBindingRule>,
    pub loaded_banks: Vec<String>,
    pub global_states: BTreeMap<String, String>,
    pub global_rtpcs: BTreeMap<String, f32>,
    pub object_switches: HashMap<u64, BTreeMap<String, String>>,
    pub object_rtpcs: HashMap<u64, BTreeMap<String, f32>>,
    pub registered_objects: HashSet<u64>,
    pub active_rooms: HashSet<u64>,
    pub active_portals: HashSet<u64>,
    pub primary_listener_id: u64,
    uri_loader: Option<AudioUriLoader>,
    telemetry_log: VecDeque<AudioEventLogEntry>,
    next_log_seq: u64,
}

impl AudioEngine {
    pub fn new(preference: AudioBackendKind, driver_mode: AudioDriverMode) -> Self {
        let core = Arc::new(Mutex::new(AudioServerCore::new(
            DEFAULT_MIX_RATE,
            AudioBusLayout::default(),
        )));
        let mixer_cb: MixCallback = {
            let core_ref = Arc::clone(&core);
            let non_blocking = driver_mode == AudioDriverMode::HardwareOrNull;
            Arc::new(Mutex::new(move |out: &mut [AudioFrame]| {
                if non_blocking {
                    if let Ok(mut guard) = core_ref.try_lock() {
                        guard.mix_block(out);
                    }
                } else if let Ok(mut guard) = core_ref.lock() {
                    guard.mix_block(out);
                }
            }))
        };
        let driver: Box<dyn AudioDriver> = match driver_mode {
            AudioDriverMode::HardwareOrNull => open_best_hardware_or_null(mixer_cb),
            AudioDriverMode::CaptureOffline => {
                Box::new(CaptureAudioDriver::new(DEFAULT_MIX_RATE, mixer_cb))
            }
            AudioDriverMode::Null => Box::new(NullAudioDriver::new(DEFAULT_MIX_RATE, mixer_cb)),
        };

        // Sync `AudioServerCore` mix_rate with the actual hardware driver sample rate!
        let actual_rate = driver.mix_rate();
        if let Ok(mut guard) = core.lock() {
            if guard.mix_rate != actual_rate {
                let layout = guard.layout.clone();
                *guard = AudioServerCore::new(actual_rate, layout);
            }
        }

        let mut engine = Self {
            backend_preference: preference,
            active_backend: ActiveBackendKind::NativeWwiseEmulation,
            driver_mode,
            core,
            driver,
            offline_capture_depth: 0,
            wwise: None,
            manifest: WwiseManifest::default(),
            event_map: HashMap::new(),
            rtpc_bindings: Vec::new(),
            loaded_banks: Vec::new(),
            global_states: BTreeMap::new(),
            global_rtpcs: BTreeMap::new(),
            object_switches: HashMap::new(),
            object_rtpcs: HashMap::new(),
            registered_objects: HashSet::new(),
            active_rooms: HashSet::new(),
            active_portals: HashSet::new(),
            primary_listener_id: 1,
            uri_loader: None,
            telemetry_log: VecDeque::with_capacity(MAX_TELEMETRY_EVENTS),
            next_log_seq: 1,
        };
        engine.select_backend(preference, "", false, 24024);
        engine
    }

    /// Resume audio output after browser autoplay unlock (first user gesture) or mobile focus resume.
    pub fn resume_hardware(&mut self) -> Result<(), String> {
        if self.offline_capture_depth > 0 {
            return Ok(());
        }
        self.driver.resume()
    }

    /// Enter deterministic offline capture mode: pauses real-time hardware callbacks and prevents
    /// `tick_frame` from advancing non-hardware drivers so callers can pull exact frame blocks.
    pub fn begin_offline_capture(&mut self) {
        if self.offline_capture_depth == 0 {
            if let Err(err) = self.driver.pause() {
                log::debug!("Audio pause during offline capture: {err}");
            }
        }
        self.offline_capture_depth = self.offline_capture_depth.saturating_add(1);
    }

    /// Exit deterministic offline capture mode and resume real-time hardware playback when depth hits 0.
    pub fn end_offline_capture(&mut self) {
        if self.offline_capture_depth == 0 {
            return;
        }
        self.offline_capture_depth -= 1;
        if self.offline_capture_depth == 0 {
            if let Err(err) = self.driver.resume() {
                log::debug!("Audio resume after offline capture: {err}");
            }
        }
    }

    pub fn is_offline_capturing(&self) -> bool {
        self.offline_capture_depth > 0
    }

    /// Replace active data-driven RTPC modulation rules (typically populated from `ProjectManifest`).
    pub fn set_rtpc_bindings(&mut self, bindings: Vec<RtpcBindingRule>) {
        self.rtpc_bindings = bindings;
    }

    /// Seed the optional showcase/sample Wwise manifest, event map, and RTPC rules.
    /// Never called automatically by `AudioEngine::new()` so closed-source games start completely clean.
    pub fn seed_sample_defaults(&mut self) {
        self.manifest = WwiseManifest::gameplay_sample();
        self.set_event_map(default_gameplay_event_map());
        self.rtpc_bindings = vec![
            RtpcBindingRule {
                rtpc_name: "MasterVolume".into(),
                target: RtpcTargetKind::BusVolumeDb {
                    bus_name: "Master".into(),
                    in_min: 0.0,
                    in_max: 100.0,
                    out_min_db: -60.0,
                    out_max_db: 0.0,
                },
            },
            RtpcBindingRule {
                rtpc_name: "SFXVolume".into(),
                target: RtpcTargetKind::BusVolumeDb {
                    bus_name: "SFX".into(),
                    in_min: 0.0,
                    in_max: 100.0,
                    out_min_db: -60.0,
                    out_max_db: 0.0,
                },
            },
            RtpcBindingRule {
                rtpc_name: "PlayerSpeed".into(),
                target: RtpcTargetKind::EventPitch {
                    event_pattern: "Play_Footstep".into(),
                    base: 0.90,
                    slope: 0.04,
                    min_val: 0.75,
                    max_val: 1.35,
                },
            },
            RtpcBindingRule {
                rtpc_name: "FireIntensity".into(),
                target: RtpcTargetKind::EventVolumeDb {
                    event_pattern: "*fire*".into(),
                    center: 0.5,
                    scale_db: 6.0,
                    min_db: -6.0,
                    max_db: 4.0,
                },
            },
        ];
    }

    /// Re-evaluate active backend (`Auto` / `Native` / `Wwise` / `Null`).
    /// When `Wwise` or `Auto` is chosen and `splax_wwise` shared library is present, initializes native Wwise SDK;
    /// otherwise seamlessly falls back to `NativeWwiseEmulation` (never panics, never blocks offline workflows).
    pub fn select_backend(
        &mut self,
        preference: AudioBackendKind,
        soundbanks_root: &str,
        enable_profiler: bool,
        profiler_port: u16,
    ) {
        self.backend_preference = preference;
        match preference {
            AudioBackendKind::Null => {
                self.stop_all();
                self.wwise = None;
                self.active_backend = ActiveBackendKind::Null;
                self.push_log("backend", "Null", None, "Switched to Null silent backend");
            }
            AudioBackendKind::Native => {
                self.wwise = None;
                self.active_backend = ActiveBackendKind::NativeWwiseEmulation;
                self.push_log(
                    "backend",
                    "Native",
                    None,
                    "Active Godot AudioServer + Wwise Emulation",
                );
            }
            AudioBackendKind::Auto | AudioBackendKind::Wwise => {
                let try_wwise = if let Some(w) = self.wwise.as_mut() {
                    if !soundbanks_root.trim().is_empty() {
                        let _ = w.set_base_path(soundbanks_root);
                    }
                    Ok(())
                } else if let Some(path) = WwiseDynamicBridge::discover_library_path() {
                    match WwiseDynamicBridge::load(&path) {
                        Ok(mut bridge) => match bridge.init(
                            soundbanks_root,
                            enable_profiler,
                            profiler_port,
                        ) {
                            Ok(()) => {
                                let p = bridge.library_path.display().to_string();
                                self.wwise = Some(bridge);
                                self.push_log(
                                    "backend",
                                    "WwiseNativeSdk",
                                    None,
                                    format!("Loaded Wwise C-ABI bridge from {p}"),
                                );
                                Ok(())
                            }
                            Err(e) => Err(e),
                        },
                        Err(e) => Err(e),
                    }
                } else {
                    Err(format!(
                        "Wwise bridge '{}' not found; using Native Wwise Emulation",
                        WwiseDynamicBridge::default_library_filename()
                    ))
                };

                match try_wwise {
                    Ok(()) => {
                        self.active_backend = ActiveBackendKind::WwiseNativeSdk;
                    }
                    Err(msg) => {
                        self.wwise = None;
                        self.active_backend = ActiveBackendKind::NativeWwiseEmulation;
                        self.push_log("backend", "Fallback", None, msg);
                    }
                }
            }
        }
    }

    pub fn push_log(
        &mut self,
        kind: &str,
        name: &str,
        entity_id: Option<u64>,
        detail: impl Into<String>,
    ) {
        let entry = AudioEventLogEntry {
            seq: self.next_log_seq,
            kind: kind.to_string(),
            name: name.to_string(),
            entity_id,
            detail: detail.into(),
        };
        self.next_log_seq = self.next_log_seq.saturating_add(1);
        if self.telemetry_log.len() >= MAX_TELEMETRY_EVENTS {
            self.telemetry_log.pop_front();
        }
        self.telemetry_log.push_back(entry);
    }

    pub fn set_event_map(&mut self, rules: Vec<NativeEventMapping>) {
        self.event_map.clear();
        for rule in rules {
            self.event_map
                .insert(rule.event_name.to_ascii_lowercase(), rule);
        }
    }

    pub fn set_bus_layout(&mut self, layout: AudioBusLayout) {
        if let Ok(mut guard) = self.core.lock() {
            guard.set_bus_layout(layout);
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
        let res = {
            let mut guard = self
                .core
                .lock()
                .map_err(|_| "AudioServer mutex poisoned".to_string())?;
            guard.set_bus_params(bus_name, volume_db, mute, solo, bypass_fx)
        };
        if res.is_ok() {
            self.push_log(
                "bus",
                bus_name,
                None,
                format!(
                    "vol={:?} mute={:?} solo={:?} bypass={:?}",
                    volume_db, mute, solo, bypass_fx
                ),
            );
        }
        res
    }

    pub fn set_room_reverb_params(&mut self, room_size: f32, damping: f32) {
        if let Ok(mut guard) = self.core.lock() {
            guard.set_room_reverb_params(room_size, damping);
        }
    }

    pub fn set_listener(&mut self, listener_id: u64, transform: AudioTransform3D) {
        self.primary_listener_id = listener_id;
        let clean = transform.sanitized();
        if let Ok(mut guard) = self.core.lock() {
            guard.listener = clean;
        }
        if let Some(w) = self.wwise.as_mut() {
            if self.registered_objects.insert(listener_id) {
                let _ = w.register_game_obj(listener_id, "PrimaryListener");
            }
            let _ = w.set_default_listeners(&[listener_id]);
            w.set_position(listener_id, clean);
        } else {
            self.registered_objects.insert(listener_id);
        }
    }

    pub fn register_game_obj(&mut self, entity_id: u64, name: &str) {
        if self.registered_objects.insert(entity_id) {
            if let Some(w) = self.wwise.as_mut() {
                let _ = w.register_game_obj(entity_id, name);
            }
        }
    }

    pub fn unregister_game_obj(&mut self, entity_id: u64) {
        if self.registered_objects.remove(&entity_id) {
            if let Some(w) = self.wwise.as_mut() {
                w.unregister_game_obj(entity_id);
            }
        }
        self.object_switches.remove(&entity_id);
        self.object_rtpcs.remove(&entity_id);
        if let Ok(mut guard) = self.core.lock() {
            guard.stop_entity(entity_id);
        }
    }

    pub fn update_entity_spatial(
        &mut self,
        entity_id: u64,
        transform: AudioTransform3D,
        obstruction: f32,
        occlusion: f32,
        room_reverb_wet: f32,
    ) {
        let clean = transform.sanitized();
        if let Ok(mut guard) = self.core.lock() {
            guard.update_entity_spatial(entity_id, clean, obstruction, occlusion, room_reverb_wet);
        }
        if let Some(w) = self.wwise.as_mut() {
            w.set_position(entity_id, clean);
            w.set_obstruction_occlusion(
                entity_id,
                self.primary_listener_id,
                obstruction,
                occlusion,
            );
        }
    }

    pub fn sync_room(
        &mut self,
        room_id: u64,
        aux_bus: &str,
        reverb_level: f32,
        wall_occlusion: f32,
        transform: AudioTransform3D,
    ) {
        self.active_rooms.insert(room_id);
        if let Some(w) = self.wwise.as_mut() {
            let (_, fwd, up) = transform.to_wwise_lh();
            w.set_room(&SplaxWwiseRoomParams {
                room_id,
                aux_bus_id: wwise_fnv1_hash(aux_bus),
                reverb_level: safe_f32(reverb_level, 0.5).clamp(0.0, 1.0),
                wall_occlusion: safe_f32(wall_occlusion, 0.5).clamp(0.0, 1.0),
                front: fwd,
                up,
                keep_registered: 1,
            });
        }
    }

    pub fn sync_portal(
        &mut self,
        portal_id: u64,
        front_room_id: u64,
        back_room_id: u64,
        center_rh: [f32; 3],
        transform: AudioTransform3D,
        half_extents: [f32; 3],
        enabled: bool,
    ) {
        self.active_portals.insert(portal_id);
        if let Some(w) = self.wwise.as_mut() {
            let (_, fwd, up) = transform.to_wwise_lh();
            w.set_portal(&SplaxWwisePortalParams {
                portal_id,
                front_room_id,
                back_room_id,
                center: [
                    safe_f32(center_rh[0], 0.0),
                    safe_f32(center_rh[1], 0.0),
                    -safe_f32(center_rh[2], 0.0),
                ],
                front: fwd,
                up,
                extent: [
                    safe_f32(half_extents[0], 1.0).max(0.1),
                    safe_f32(half_extents[1], 1.0).max(0.1),
                    safe_f32(half_extents[2], 0.4).max(0.1),
                ],
                enabled: u32::from(enabled),
            });
        }
    }

    pub fn set_game_obj_in_room(&mut self, entity_id: u64, room_id: u64) {
        if let Some(w) = self.wwise.as_mut() {
            w.set_game_obj_in_room(entity_id, room_id);
        }
    }

    /// Attach a VFS-backed byte loader so `AudioStreamSource::File { uri: "res://..." }`
    /// decodes project audio assets seamlessly in both loose-folder and `.splaxpak` builds.
    pub fn set_uri_loader(&mut self, loader: Option<AudioUriLoader>) {
        self.uri_loader = loader;
    }

    pub fn uri_loader(&self) -> Option<AudioUriLoader> {
        self.uri_loader.clone()
    }

    /// Pre-decode any uncached `AudioStreamSource::File` assets on the caller thread
    /// BEFORE acquiring `self.core.lock()`, avoiding disk I/O contention with the real-time `cpal` thread.
    fn predecode_files_unlocked(
        &self,
        source: &crate::types::AudioStreamSource,
        depth: usize,
    ) -> Result<(), String> {
        if depth > 8 {
            return Ok(());
        }
        match source {
            crate::types::AudioStreamSource::Procedural { .. } => Ok(()),
            crate::types::AudioStreamSource::Randomizer { variants, .. } => {
                for v in variants {
                    self.predecode_files_unlocked(v, depth + 1)?;
                }
                Ok(())
            }
            crate::types::AudioStreamSource::File { uri } => {
                let (already_cached, rate) = {
                    let guard = self
                        .core
                        .lock()
                        .map_err(|_| "AudioServer mutex poisoned".to_string())?;
                    (guard.has_cached_file(uri), guard.mix_rate)
                };
                if !already_cached {
                    let is_virtual = uri.starts_with("res://") || uri.starts_with("user://");
                    let decoded = if is_virtual {
                        let loader = self.uri_loader.as_ref().ok_or_else(|| {
                            format!("Cannot resolve virtual audio URI '{uri}' without a VFS loader")
                        })?;
                        let (bytes, ext) = loader(uri)?;
                        crate::codec::decode_audio_bytes(&bytes, ext.as_deref(), rate)?
                    } else if std::path::Path::new(uri).is_file() {
                        crate::codec::decode_audio_file(std::path::Path::new(uri), rate)?
                    } else if let Some(ref loader) = self.uri_loader {
                        let (bytes, ext) = loader(uri)?;
                        crate::codec::decode_audio_bytes(&bytes, ext.as_deref(), rate)?
                    } else {
                        crate::codec::decode_audio_file(std::path::Path::new(uri), rate)?
                    };
                    let buf = Arc::new(decoded);
                    let mut guard = self
                        .core
                        .lock()
                        .map_err(|_| "AudioServer mutex poisoned".to_string())?;
                    guard.insert_cached_file(uri.clone(), buf);
                }
                Ok(())
            }
        }
    }

    /// Play a native Godot-style voice directly (used by `AudioSourceComp` without a Wwise event, or one-shots).
    pub fn play_native(&mut self, req: PlayVoiceRequest) -> Result<PlayingId, String> {
        if self.active_backend == ActiveBackendKind::Null {
            return Ok(PlayingId(0));
        }
        self.predecode_files_unlocked(&req.source, 0)?;
        let label = req.label.clone();
        let ent = req.entity_id;
        let id = {
            let mut guard = self
                .core
                .lock()
                .map_err(|_| "AudioServer mutex poisoned".to_string())?;
            guard.play_voice(req)?
        };
        self.push_log("play", &label, ent, format!("playing_id={}", id.0));
        Ok(id)
    }

    /// Post a Wwise Event (runs native Wwise SDK if loaded, else resolves through `event_map` on `AudioServer`!).
    pub fn post_event(
        &mut self,
        event_name: &str,
        entity_id: Option<u64>,
        spatial: Option<VoiceSpatialParams>,
    ) -> Result<PlayingId, String> {
        let ev_trim = event_name.trim();
        if ev_trim.is_empty() {
            return Err("Audio event name cannot be empty".to_string());
        }
        if self.active_backend == ActiveBackendKind::Null {
            self.push_log("event", ev_trim, entity_id, "ignored (Null backend)");
            return Ok(PlayingId(0));
        }
        let obj_id = entity_id.unwrap_or(self.primary_listener_id);
        self.register_game_obj(obj_id, "AudioEmitter");

        // 1. Native Wwise SDK path
        if let Some(w) = self.wwise.as_mut() {
            if let Some(ref sp) = spatial {
                if sp.is_3d {
                    w.set_position(obj_id, sp.transform);
                    w.set_obstruction_occlusion(
                        obj_id,
                        self.primary_listener_id,
                        sp.obstruction,
                        sp.occlusion,
                    );
                }
            }
            let pid = w.post_event(ev_trim, obj_id)?;
            self.push_log(
                "wwise_event",
                ev_trim,
                entity_id,
                format!("playing_id={pid} hash={}", wwise_fnv1_hash(ev_trim)),
            );
            return Ok(PlayingId(pid));
        }

        // 2. Native Wwise Semantic Emulation path (zero-SDK full authoring & runtime audio!)
        let rule = self
            .event_map
            .get(&ev_trim.to_ascii_lowercase())
            .cloned()
            .ok_or_else(|| {
                format!(
                    "Wwise event '{ev_trim}' has no Native event_map entry (hash={})",
                    wwise_fnv1_hash(ev_trim)
                )
            })?;

        // Consult per-object Wwise Switch overrides (e.g. `Surface = Wood | Water | Ice | Stone`)
        let mut chosen_stream = rule.stream.clone();
        if let Some(ref sg) = rule.switch_group {
            let sw_val = self
                .object_switches
                .get(&obj_id)
                .and_then(|m| {
                    m.iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case(sg))
                        .map(|(_, v)| v.clone())
                });
            if let Some(val) = sw_val {
                if let Some((_, ov)) = rule
                    .switch_overrides
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&val))
                {
                    chosen_stream = ov.clone();
                }
            }
        }

        // Apply data-driven RTPC modulation rules (no hardcoded game-specific RTPC names!)
        let mut vol_db = rule.volume_db;
        let mut pitch = rule.pitch_scale;
        for binding in &self.rtpc_bindings {
            let val = entity_id
                .and_then(|eid| {
                    self.object_rtpcs
                        .get(&eid)
                        .and_then(|m| m.get(&binding.rtpc_name).copied())
                })
                .or_else(|| self.global_rtpcs.get(&binding.rtpc_name).copied());
            let Some(v) = val else {
                continue;
            };
            match &binding.target {
                RtpcTargetKind::EventPitch {
                    event_pattern,
                    base,
                    slope,
                    min_val,
                    max_val,
                } if pattern_matches_event(event_pattern, ev_trim) => {
                    pitch *= (base + v * slope).clamp(*min_val, *max_val);
                }
                RtpcTargetKind::EventVolumeDb {
                    event_pattern,
                    center,
                    scale_db,
                    min_db,
                    max_db,
                } if pattern_matches_event(event_pattern, ev_trim) => {
                    vol_db += ((v - center) * scale_db).clamp(*min_db, *max_db);
                }
                _ => {}
            }
        }

        let pid = self.play_native(PlayVoiceRequest {
            entity_id,
            label: ev_trim.to_string(),
            source: chosen_stream,
            bus: rule.bus,
            volume_db: vol_db,
            pitch_scale: pitch,
            looping: rule.looping,
            spatial: spatial.unwrap_or_default(),
        })?;
        self.push_log(
            "wwise_emulated",
            ev_trim,
            entity_id,
            format!("playing_id={} hash={}", pid.0, wwise_fnv1_hash(ev_trim)),
        );
        Ok(pid)
    }

    pub fn stop_playing_id(&mut self, id: PlayingId, transition_ms: i32) {
        if let Some(w) = self.wwise.as_mut() {
            w.stop_playing_id(id.0, transition_ms);
        }
        if let Ok(mut guard) = self.core.lock() {
            guard.stop_playing_id(id);
        }
        self.push_log("stop", &format!("#{}", id.0), None, "stop_playing_id");
    }

    pub fn stop_all(&mut self) {
        if let Some(w) = self.wwise.as_mut() {
            w.stop_all(u64::MAX);
        }
        if let Ok(mut guard) = self.core.lock() {
            guard.stop_all_immediate();
        }
        self.push_log("stop_all", "All", None, "Stopped all active audio voices");
    }

    /// Evict cached decoded audio files so externally updated audio assets reload cleanly on `Ctrl+R`.
    pub fn clear_file_cache(&mut self) -> usize {
        let cleared = self
            .core
            .lock()
            .map(|mut guard| guard.clear_file_cache())
            .unwrap_or(0);
        if cleared > 0 {
            self.push_log(
                "refresh",
                "AudioFileCache",
                None,
                format!("Cleared {cleared} cached audio file(s)"),
            );
        }
        cleared
    }

    pub fn set_rtpc(&mut self, name: &str, value: f32, entity_id: Option<u64>) -> Result<(), String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("RTPC name cannot be empty".to_string());
        }
        let val = safe_f32(value, 0.0).clamp(-10_000.0, 10_000.0);
        if let Some(eid) = entity_id {
            self.object_rtpcs
                .entry(eid)
                .or_default()
                .insert(name.to_string(), val);
        } else {
            self.global_rtpcs.insert(name.to_string(), val);
            // Apply any data-driven BusVolumeDb RTPC bindings
            let bus_updates: Vec<(String, f32)> = self
                .rtpc_bindings
                .iter()
                .filter(|b| b.rtpc_name.eq_ignore_ascii_case(name))
                .filter_map(|b| match &b.target {
                    RtpcTargetKind::BusVolumeDb {
                        bus_name,
                        in_min,
                        in_max,
                        out_min_db,
                        out_max_db,
                    } => {
                        let span = (in_max - in_min).abs().max(1e-5);
                        let t = ((val - in_min) / span).clamp(0.0, 1.0);
                        let db = out_min_db + t * (out_max_db - out_min_db);
                        Some((bus_name.clone(), db.clamp(-80.0, 12.0)))
                    }
                    _ => None,
                })
                .collect();
            for (bus_name, db) in bus_updates {
                let _ = self.set_bus_params(&bus_name, Some(db), None, None, None);
            }
        }
        if let Some(w) = self.wwise.as_mut() {
            let gid = entity_id.unwrap_or(u64::MAX);
            w.set_rtpc(name, val, gid, 50)?;
        }
        self.push_log("rtpc", name, entity_id, format!("value={val:.3}"));
        Ok(())
    }

    pub fn set_switch(&mut self, group: &str, state: &str, entity_id: u64) -> Result<(), String> {
        let g = group.trim();
        let s = state.trim();
        if g.is_empty() || s.is_empty() {
            return Err("Switch group and state cannot be empty".to_string());
        }
        self.register_game_obj(entity_id, "SwitchTarget");
        self.object_switches
            .entry(entity_id)
            .or_default()
            .insert(g.to_string(), s.to_string());
        if let Some(w) = self.wwise.as_mut() {
            w.set_switch(g, s, entity_id)?;
        }
        self.push_log("switch", g, Some(entity_id), format!("state={s}"));
        Ok(())
    }

    pub fn set_state(&mut self, group: &str, state: &str) -> Result<(), String> {
        let g = group.trim();
        let s = state.trim();
        if g.is_empty() || s.is_empty() {
            return Err("State group and value cannot be empty".to_string());
        }
        self.global_states.insert(g.to_string(), s.to_string());
        if let Some(w) = self.wwise.as_mut() {
            w.set_state(g, s)?;
        }
        self.push_log("state", g, None, format!("state={s}"));
        Ok(())
    }

    pub fn post_trigger(&mut self, trigger: &str, entity_id: Option<u64>) -> Result<(), String> {
        let t = trigger.trim();
        if t.is_empty() {
            return Err("Trigger name cannot be empty".to_string());
        }
        let gid = entity_id.unwrap_or(self.primary_listener_id);
        if let Some(w) = self.wwise.as_mut() {
            w.post_trigger(t, gid)?;
        }
        self.push_log("trigger", t, entity_id, "posted");
        Ok(())
    }

    pub fn load_bank(&mut self, bank_name: &str) -> Result<(), String> {
        let b = bank_name.trim();
        if b.is_empty() {
            return Err("SoundBank name cannot be empty".to_string());
        }
        if let Some(w) = self.wwise.as_mut() {
            let _ = w.load_bank(b)?;
        }
        if !self.loaded_banks.iter().any(|x| x.eq_ignore_ascii_case(b)) {
            self.loaded_banks.push(b.to_string());
        }
        self.push_log("bank_load", b, None, format!("hash={}", wwise_fnv1_hash(b)));
        Ok(())
    }

    pub fn unload_bank(&mut self, bank_name: &str) -> Result<(), String> {
        let b = bank_name.trim();
        if b.is_empty() {
            return Err("SoundBank name cannot be empty".to_string());
        }
        if let Some(w) = self.wwise.as_mut() {
            w.unload_bank(b)?;
        }
        self.loaded_banks.retain(|x| !x.eq_ignore_ascii_case(b));
        self.push_log("bank_unload", b, None, "unloaded");
        Ok(())
    }

    /// Per-frame audio pump: drives `AK::SoundEngine::RenderAudio()` (Wwise) and offline capture stepping (if Capture/Null).
    pub fn tick_frame(&mut self, dt: f32) {
        if let Some(w) = self.wwise.as_mut() {
            let _ = w.render_audio();
            let cbs = w.poll_callbacks();
            for cb in cbs {
                self.push_log(
                    "wwise_cb",
                    &format!("kind={}", cb.kind),
                    Some(cb.game_obj_id),
                    format!("playing_id={}", cb.playing_id),
                );
            }
        }
        if !self.driver.is_hardware() && self.offline_capture_depth == 0 {
            let dt_clamped = safe_f32(dt, 1.0 / 60.0).clamp(1e-4, 0.25);
            let samples = ((self.driver.mix_rate() as f32) * dt_clamped).round() as usize;
            self.driver.step_offline(samples.max(1));
        }
    }

    /// Deterministically step and return newly captured stereo PCM frames (only non-empty on `CaptureOffline`).
    pub fn step_and_capture(&mut self, frame_count: usize) -> Vec<AudioFrame> {
        self.driver.step_offline(frame_count);
        self.driver.take_captured_frames()
    }

    pub fn take_captured_frames(&mut self) -> Vec<AudioFrame> {
        self.driver.take_captured_frames()
    }

    pub fn mix_rate(&self) -> u32 {
        self.driver.mix_rate()
    }

    pub fn get_bus_peak_db(&self, bus_name: &str) -> f32 {
        if let Ok(guard) = self.core.lock() {
            for b in guard.bus_telemetry() {
                if b.name.eq_ignore_ascii_case(bus_name) {
                    return b.peak_db_l.max(b.peak_db_r);
                }
            }
        }
        crate::types::SILENCE_DB
    }

    pub fn reset_play_session(&mut self) {
        self.stop_all();
        if let Some(w) = self.wwise.as_mut() {
            for &rid in &self.active_rooms {
                w.remove_room(rid);
            }
            for &pid in &self.active_portals {
                w.remove_portal(pid);
            }
            for &gid in &self.registered_objects {
                if gid != self.primary_listener_id {
                    w.unregister_game_obj(gid);
                }
            }
        }
        self.active_rooms.clear();
        self.active_portals.clear();
        self.registered_objects
            .retain(|&id| id == self.primary_listener_id);
        self.object_switches.clear();
        self.object_rtpcs.clear();
        self.driver.take_captured_frames();
    }

    pub fn inspect_snapshot(&self) -> AudioTelemetrySnapshot {
        let (buses, voices, active_voice_count) = if let Ok(guard) = self.core.lock() {
            (
                guard.bus_telemetry(),
                guard.voice_telemetry(),
                guard.active_voice_count(),
            )
        } else {
            (Vec::new(), Vec::new(), 0)
        };
        AudioTelemetrySnapshot {
            backend_preference: self.backend_preference,
            active_backend: self.active_backend,
            driver_name: self.driver.device_name().to_string(),
            mix_rate: self.driver.mix_rate(),
            wwise_bridge_loaded: self.wwise.is_some(),
            wwise_bridge_path: self
                .wwise
                .as_ref()
                .map(|w| w.library_path.display().to_string()),
            wwise_profiler_active: self
                .wwise
                .as_ref()
                .map(|w| w.profiler_active)
                .unwrap_or(false),
            active_voice_count,
            registered_game_objects: self.registered_objects.len(),
            active_rooms: self.active_rooms.len(),
            loaded_banks: self.loaded_banks.clone(),
            global_states: self.global_states.clone(),
            global_rtpcs: self.global_rtpcs.clone(),
            buses,
            voices,
            recent_events: self.telemetry_log.iter().cloned().collect(),
        }
    }
}
