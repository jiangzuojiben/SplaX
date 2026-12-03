use crate::dsp::{AudioEffectDef, AudioEffectInstance};
use crate::types::{AudioBusTelemetry, AudioFrame, SILENCE_DB, db_to_linear, linear_to_db, safe_f32};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

pub const MASTER_BUS_NAME: &str = "Master";

/// Serializable channel-strip definition mirroring Godot's `AudioBusLayout`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioBusDef {
    pub name: String,
    /// Parent bus to route mixed output into (`None` only for `"Master"`).
    #[serde(default)]
    pub send: Option<String>,
    #[serde(default)]
    pub volume_db: f32,
    #[serde(default)]
    pub mute: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub bypass_fx: bool,
    #[serde(default)]
    pub effects: Vec<AudioEffectDef>,
}

impl AudioBusDef {
    pub fn sanitize(&mut self) {
        if self.name.trim().is_empty() {
            self.name = "Unnamed".to_string();
        }
        self.volume_db = safe_f32(self.volume_db, 0.0).clamp(-80.0, 12.0);
        if self.name.eq_ignore_ascii_case(MASTER_BUS_NAME) {
            self.name = MASTER_BUS_NAME.to_string();
            self.send = None;
        }
        for fx in &mut self.effects {
            fx.sanitize();
        }
    }
}

/// Complete scene/engine audio bus layout with DAG validation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioBusLayout {
    pub buses: Vec<AudioBusDef>,
}

impl Default for AudioBusLayout {
    fn default() -> Self {
        Self {
            buses: vec![
                AudioBusDef {
                    name: MASTER_BUS_NAME.to_string(),
                    send: None,
                    volume_db: 0.0,
                    mute: false,
                    solo: false,
                    bypass_fx: false,
                    effects: vec![AudioEffectDef::Compressor {
                        threshold_db: -2.0,
                        ratio: 8.0,
                        attack_ms: 2.0,
                        release_ms: 60.0,
                        makeup_db: 0.0,
                        enabled: true,
                    }],
                },
                AudioBusDef {
                    name: "SFX".to_string(),
                    send: Some(MASTER_BUS_NAME.to_string()),
                    volume_db: 0.0,
                    mute: false,
                    solo: false,
                    bypass_fx: false,
                    effects: vec![],
                },
                AudioBusDef {
                    name: "Music".to_string(),
                    send: Some(MASTER_BUS_NAME.to_string()),
                    volume_db: -3.0,
                    mute: false,
                    solo: false,
                    bypass_fx: false,
                    effects: vec![],
                },
                AudioBusDef {
                    name: "Ambient".to_string(),
                    send: Some(MASTER_BUS_NAME.to_string()),
                    volume_db: -2.0,
                    mute: false,
                    solo: false,
                    bypass_fx: false,
                    effects: vec![AudioEffectDef::Reverb {
                        room_size: 0.58,
                        damping: 0.50,
                        spread: 0.85,
                        wet: 0.22,
                        dry: 0.90,
                        enabled: true,
                    }],
                },
                AudioBusDef {
                    name: "UI".to_string(),
                    send: Some(MASTER_BUS_NAME.to_string()),
                    volume_db: 0.0,
                    mute: false,
                    solo: false,
                    bypass_fx: false,
                    effects: vec![],
                },
                AudioBusDef {
                    name: "Voice".to_string(),
                    send: Some(MASTER_BUS_NAME.to_string()),
                    volume_db: 0.0,
                    mute: false,
                    solo: false,
                    bypass_fx: false,
                    effects: vec![],
                },
            ],
        }
    }
}

impl AudioBusLayout {
    /// Ensure `"Master"` exists at index 0, deduplicate names, sanitize parameters, and break any send cycles.
    pub fn sanitize(&mut self) {
        let mut seen = HashSet::new();
        let mut clean = Vec::with_capacity(self.buses.len().max(1));
        for mut b in self.buses.drain(..) {
            b.sanitize();
            let key = b.name.to_ascii_lowercase();
            if seen.insert(key) {
                clean.push(b);
            }
        }
        if let Some(pos) = clean
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case(MASTER_BUS_NAME))
        {
            if pos != 0 {
                let m = clean.remove(pos);
                clean.insert(0, m);
            }
        } else {
            clean.insert(
                0,
                AudioBusDef {
                    name: MASTER_BUS_NAME.to_string(),
                    send: None,
                    volume_db: 0.0,
                    mute: false,
                    solo: false,
                    bypass_fx: false,
                    effects: vec![],
                },
            );
        }
        clean[0].send = None;
        self.buses = clean;

        // Validate every send target exists (case-insensitively) and forms no cycle
        let canonical_by_lower: HashMap<String, String> = self
            .buses
            .iter()
            .map(|b| (b.name.to_ascii_lowercase(), b.name.clone()))
            .collect();
        for i in 1..self.buses.len() {
            let my_lower = self.buses[i].name.to_ascii_lowercase();
            let target = self.buses[i]
                .send
                .as_ref()
                .and_then(|s| {
                    let sl = s.to_ascii_lowercase();
                    if sl == my_lower {
                        None
                    } else {
                        canonical_by_lower.get(&sl).cloned()
                    }
                })
                .unwrap_or_else(|| MASTER_BUS_NAME.to_string());
            self.buses[i].send = Some(target);
        }
        if self.validate_acyclic().is_err() {
            for b in self.buses.iter_mut().skip(1) {
                b.send = Some(MASTER_BUS_NAME.to_string());
            }
        }
    }

    /// Return `Err` if bus sends contain a cycle or invalid parent target.
    pub fn validate_acyclic(&self) -> Result<Vec<usize>, String> {
        let mut idx_by_lower = HashMap::new();
        for (i, b) in self.buses.iter().enumerate() {
            idx_by_lower.insert(b.name.to_ascii_lowercase(), i);
        }
        let n = self.buses.len();
        // Compute topological depth (leaves first, Master index 0 last!)
        let mut depths = vec![0usize; n];
        for i in 0..n {
            let mut cur = i;
            let mut visited = HashSet::new();
            let mut hops = 0usize;
            while let Some(send_name) = self.buses[cur].send.as_deref() {
                if !visited.insert(cur) {
                    return Err(format!(
                        "Audio bus routing cycle detected involving '{}'",
                        self.buses[cur].name
                    ));
                }
                let Some(&next) = idx_by_lower.get(&send_name.to_ascii_lowercase()) else {
                    return Err(format!(
                        "Audio bus '{}' sends to unknown bus '{}'",
                        self.buses[cur].name, send_name
                    ));
                };
                cur = next;
                hops += 1;
                if hops > n {
                    return Err("Audio bus send graph exceeded depth bound".to_string());
                }
            }
            depths[i] = hops;
        }
        // Sort by descending hop depth so child buses are always mixed BEFORE their send parent!
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| depths[b].cmp(&depths[a]).then_with(|| a.cmp(&b)));
        Ok(order)
    }

    pub fn find_bus_mut(&mut self, name: &str) -> Option<&mut AudioBusDef> {
        self.buses
            .iter_mut()
            .find(|b| b.name.eq_ignore_ascii_case(name))
    }

    /// Attempt to set `bus_name`'s send target, rejecting cycles immediately without corrupting state.
    pub fn try_set_send(&mut self, bus_name: &str, new_send: &str) -> Result<(), String> {
        if bus_name.eq_ignore_ascii_case(MASTER_BUS_NAME) {
            return Err("Master bus cannot send to another bus".to_string());
        }
        if !self.buses.iter().any(|b| b.name.eq_ignore_ascii_case(new_send)) {
            return Err(format!("Target send bus '{new_send}' does not exist"));
        }
        let canonical_target = self
            .buses
            .iter()
            .find(|b| b.name.eq_ignore_ascii_case(new_send))
            .unwrap()
            .name
            .clone();
        let old = self
            .find_bus_mut(bus_name)
            .ok_or_else(|| format!("Bus '{bus_name}' not found"))?
            .send
            .clone();
        self.find_bus_mut(bus_name).unwrap().send = Some(canonical_target);
        if let Err(e) = self.validate_acyclic() {
            self.find_bus_mut(bus_name).unwrap().send = old;
            return Err(e);
        }
        Ok(())
    }
}

/// Lock-free atomic stereo VU peak + RMS meters shared between audio thread and UI/CLI thread.
#[derive(Debug, Default)]
pub struct BusMeterAtomics {
    peak_l_bits: AtomicU32,
    peak_r_bits: AtomicU32,
    rms_bits: AtomicU32,
}

impl BusMeterAtomics {
    pub fn new() -> Self {
        Self {
            peak_l_bits: AtomicU32::new(SILENCE_DB.to_bits()),
            peak_r_bits: AtomicU32::new(SILENCE_DB.to_bits()),
            rms_bits: AtomicU32::new(SILENCE_DB.to_bits()),
        }
    }

    pub fn store_block(&self, frames: &[AudioFrame]) {
        if frames.is_empty() {
            return;
        }
        let mut pk_l = 0.0_f32;
        let mut pk_r = 0.0_f32;
        let mut sum_sq = 0.0_f64;
        for f in frames {
            let (al, ar) = f.peak_abs();
            pk_l = pk_l.max(al);
            pk_r = pk_r.max(ar);
            sum_sq += (f.left as f64) * (f.left as f64) + (f.right as f64) * (f.right as f64);
        }
        let rms = (sum_sq / (2.0 * frames.len() as f64)).sqrt() as f32;
        let db_l = linear_to_db(pk_l);
        let db_r = linear_to_db(pk_r);
        let db_rms = linear_to_db(rms);
        // Smooth decay on peak meters for crisp Studio VU readability
        let prev_l = f32::from_bits(self.peak_l_bits.load(Ordering::Relaxed));
        let prev_r = f32::from_bits(self.peak_r_bits.load(Ordering::Relaxed));
        let smooth_l = db_l.max(prev_l - 1.5).clamp(SILENCE_DB, 24.0);
        let smooth_r = db_r.max(prev_r - 1.5).clamp(SILENCE_DB, 24.0);
        self.peak_l_bits.store(smooth_l.to_bits(), Ordering::Relaxed);
        self.peak_r_bits.store(smooth_r.to_bits(), Ordering::Relaxed);
        self.rms_bits.store(db_rms.to_bits(), Ordering::Relaxed);
    }

    pub fn load_db(&self) -> (f32, f32, f32) {
        (
            f32::from_bits(self.peak_l_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.peak_r_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.rms_bits.load(Ordering::Relaxed)),
        )
    }

    pub fn reset(&self) {
        self.peak_l_bits
            .store(SILENCE_DB.to_bits(), Ordering::Relaxed);
        self.peak_r_bits
            .store(SILENCE_DB.to_bits(), Ordering::Relaxed);
        self.rms_bits.store(SILENCE_DB.to_bits(), Ordering::Relaxed);
    }
}

/// Audio-thread runtime bus strip with instantiated DSP effect chain & scratch mix buffer.
pub struct RuntimeBus {
    pub def: AudioBusDef,
    pub send_idx: Option<usize>,
    pub effects: Vec<Box<dyn AudioEffectInstance>>,
    pub buffer: Vec<AudioFrame>,
    pub meters: Arc<BusMeterAtomics>,
}

/// Complete audio-thread mixer rack compiled from `AudioBusLayout`.
pub struct BusMixer {
    pub sample_rate: u32,
    pub buses: Vec<RuntimeBus>,
    pub topo_order: Vec<usize>,
    name_to_idx: HashMap<String, usize>,
}

impl BusMixer {
    pub fn from_layout(mut layout: AudioBusLayout, sample_rate: u32) -> Self {
        layout.sanitize();
        let topo_order = layout
            .validate_acyclic()
            .unwrap_or_else(|_| (0..layout.buses.len()).rev().collect());
        let mut name_to_idx = HashMap::new();
        for (i, b) in layout.buses.iter().enumerate() {
            name_to_idx.insert(b.name.to_ascii_lowercase(), i);
        }
        let buses = layout
            .buses
            .into_iter()
            .map(|def| {
                let send_idx = def
                    .send
                    .as_ref()
                    .and_then(|s| name_to_idx.get(&s.to_ascii_lowercase()).copied());
                let effects = def
                    .effects
                    .iter()
                    .map(|fx| fx.instantiate(sample_rate))
                    .collect();
                RuntimeBus {
                    def,
                    send_idx,
                    effects,
                    buffer: Vec::new(),
                    meters: Arc::new(BusMeterAtomics::new()),
                }
            })
            .collect();
        Self {
            sample_rate,
            buses,
            topo_order,
            name_to_idx,
        }
    }

    pub fn bus_index(&self, name: &str) -> usize {
        self.name_to_idx
            .get(&name.to_ascii_lowercase())
            .copied()
            .unwrap_or(0)
    }

    pub fn clear_buffers(&mut self, frame_count: usize) {
        for b in &mut self.buses {
            b.buffer.clear();
            b.buffer.resize(frame_count, AudioFrame::ZERO);
        }
    }

    /// Returns true if voices routed directly into `bus_idx` are audible under current Mute/Solo state.
    pub fn is_bus_direct_audible(&self, bus_idx: usize) -> bool {
        let Some(bus) = self.buses.get(bus_idx) else {
            return false;
        };
        if bus.def.mute {
            return false;
        }
        let any_solo = self.buses.iter().skip(1).any(|b| b.def.solo);
        if any_solo && bus_idx != 0 && !bus.def.solo {
            return false;
        }
        // Also ensure no ancestor up to Master is explicitly muted
        let mut cur = bus.send_idx;
        let mut guard = 0usize;
        while let Some(parent) = cur {
            if guard > self.buses.len() {
                break;
            }
            guard += 1;
            let Some(pb) = self.buses.get(parent) else {
                break;
            };
            if pb.def.mute {
                return false;
            }
            cur = pb.send_idx;
        }
        true
    }

    /// Execute Godot-style topological bus processing (Effects -> Volume -> Mute/Solo -> Send Parent)
    /// and copy final `"Master"` mix into `output`.
    pub fn mix_to_output(&mut self, output: &mut [AudioFrame]) {
        let frame_count = output.len();
        let any_solo = self.buses.iter().skip(1).any(|b| b.def.solo);

        // Compute ancestor pass-through set so soloing a child bus on a multi-hop chain
        // (e.g. SFX -> Ambient -> Master) keeps its signal flowing through non-muted ancestors!
        let mut pass_through = vec![false; self.buses.len()];
        if any_solo {
            for (i, b) in self.buses.iter().enumerate() {
                if i == 0 || (b.def.solo && !b.def.mute) {
                    pass_through[i] = true;
                    let mut cur = b.send_idx;
                    let mut hops = 0usize;
                    while let Some(parent) = cur {
                        if hops > self.buses.len() {
                            break;
                        }
                        hops += 1;
                        if self.buses[parent].def.mute {
                            break;
                        }
                        pass_through[parent] = true;
                        cur = self.buses[parent].send_idx;
                    }
                }
            }
        }

        for &idx in &self.topo_order {
            let is_master = idx == 0;
            let muted = if is_master {
                self.buses[idx].def.mute
            } else if any_solo {
                self.buses[idx].def.mute || !pass_through[idx]
            } else {
                self.buses[idx].def.mute
            };

            if muted {
                self.buses[idx].buffer.fill(AudioFrame::ZERO);
                self.buses[idx].meters.store_block(&self.buses[idx].buffer);
                continue;
            }

            if !self.buses[idx].def.bypass_fx {
                let bus = &mut self.buses[idx];
                for fx in &mut bus.effects {
                    fx.process(&mut bus.buffer);
                }
            }

            let gain = db_to_linear(self.buses[idx].def.volume_db);
            if (gain - 1.0).abs() > 1e-5 {
                for f in &mut self.buses[idx].buffer {
                    *f = f.scale(gain).sanitize();
                }
            }
            self.buses[idx].meters.store_block(&self.buses[idx].buffer);

            if let Some(parent_idx) = self.buses[idx].send_idx {
                if parent_idx != idx && parent_idx < self.buses.len() {
                    for i in 0..frame_count {
                        let sample = self.buses[idx].buffer[i];
                        self.buses[parent_idx].buffer[i].add_assign(sample);
                    }
                }
            }
        }

        if let Some(master) = self.buses.first() {
            for (dst, &src) in output.iter_mut().zip(master.buffer.iter()) {
                *dst = AudioFrame::new(src.left.clamp(-1.0, 1.0), src.right.clamp(-1.0, 1.0));
            }
        } else {
            output.fill(AudioFrame::ZERO);
        }
    }

    pub fn telemetry(&self) -> Vec<AudioBusTelemetry> {
        self.buses
            .iter()
            .map(|b| {
                let (peak_db_l, peak_db_r, rms_db) = b.meters.load_db();
                AudioBusTelemetry {
                    name: b.def.name.clone(),
                    send: b.def.send.clone(),
                    volume_db: b.def.volume_db,
                    mute: b.def.mute,
                    solo: b.def.solo,
                    bypass_fx: b.def.bypass_fx,
                    effect_count: b.def.effects.len(),
                    peak_db_l,
                    peak_db_r,
                    rms_db,
                }
            })
            .collect()
    }

    pub fn reset_dsp(&mut self) {
        for b in &mut self.buses {
            for fx in &mut b.effects {
                fx.reset();
            }
            b.meters.reset();
        }
    }
}
