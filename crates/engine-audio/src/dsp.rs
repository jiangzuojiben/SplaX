use crate::types::{AudioFrame, db_to_linear, safe_f32};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FilterMode {
    #[default]
    LowPass,
    HighPass,
    BandPass,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DistortionMode {
    #[default]
    SoftClip,
    Overdrive,
    Bitcrush,
}

/// Serializable Godot-style `AudioEffect` configuration (externally tagged for RON 0.8 + JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum AudioEffectDef {
    Filter {
        #[serde(default)]
        mode: FilterMode,
        #[serde(default = "default_cutoff_hz")]
        cutoff_hz: f32,
        #[serde(default = "default_resonance")]
        resonance: f32,
        #[serde(default = "default_true")]
        enabled: bool,
    },
    Reverb {
        #[serde(default = "default_room_size")]
        room_size: f32,
        #[serde(default = "default_damping")]
        damping: f32,
        #[serde(default = "default_spread")]
        spread: f32,
        #[serde(default = "default_reverb_wet")]
        wet: f32,
        #[serde(default = "default_reverb_dry")]
        dry: f32,
        #[serde(default = "default_true")]
        enabled: bool,
    },
    Delay {
        #[serde(default = "default_delay_ms")]
        delay_ms: f32,
        #[serde(default = "default_feedback")]
        feedback: f32,
        #[serde(default = "default_delay_wet")]
        wet: f32,
        #[serde(default = "default_true")]
        ping_pong: bool,
        #[serde(default = "default_true")]
        enabled: bool,
    },
    Compressor {
        #[serde(default = "default_threshold_db")]
        threshold_db: f32,
        #[serde(default = "default_ratio")]
        ratio: f32,
        #[serde(default = "default_attack_ms")]
        attack_ms: f32,
        #[serde(default = "default_release_ms")]
        release_ms: f32,
        #[serde(default)]
        makeup_db: f32,
        #[serde(default = "default_true")]
        enabled: bool,
    },
    Distortion {
        #[serde(default)]
        mode: DistortionMode,
        #[serde(default = "default_drive")]
        drive: f32,
        #[serde(default = "default_dist_wet")]
        wet: f32,
        #[serde(default = "default_true")]
        enabled: bool,
    },
    StereoEnhance {
        #[serde(default = "default_width")]
        width: f32,
        #[serde(default = "default_true")]
        enabled: bool,
    },
}

fn default_true() -> bool {
    true
}
fn default_cutoff_hz() -> f32 {
    2_200.0
}
fn default_resonance() -> f32 {
    0.707
}
fn default_room_size() -> f32 {
    0.65
}
fn default_damping() -> f32 {
    0.45
}
fn default_spread() -> f32 {
    0.85
}
fn default_reverb_wet() -> f32 {
    0.30
}
fn default_reverb_dry() -> f32 {
    0.85
}
fn default_delay_ms() -> f32 {
    240.0
}
fn default_feedback() -> f32 {
    0.35
}
fn default_delay_wet() -> f32 {
    0.25
}
fn default_threshold_db() -> f32 {
    -6.0
}
fn default_ratio() -> f32 {
    4.0
}
fn default_attack_ms() -> f32 {
    5.0
}
fn default_release_ms() -> f32 {
    80.0
}
fn default_drive() -> f32 {
    0.45
}
fn default_dist_wet() -> f32 {
    0.50
}
fn default_width() -> f32 {
    1.25
}

impl AudioEffectDef {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Filter { mode, .. } => match mode {
                FilterMode::LowPass => "LowPass Filter",
                FilterMode::HighPass => "HighPass Filter",
                FilterMode::BandPass => "BandPass Filter",
            },
            Self::Reverb { .. } => "Reverb (Freeverb)",
            Self::Delay { .. } => "Stereo Delay",
            Self::Compressor { .. } => "Compressor / Limiter",
            Self::Distortion { .. } => "Distortion",
            Self::StereoEnhance { .. } => "Stereo Enhance",
        }
    }

    pub fn is_enabled(&self) -> bool {
        match *self {
            Self::Filter { enabled, .. }
            | Self::Reverb { enabled, .. }
            | Self::Delay { enabled, .. }
            | Self::Compressor { enabled, .. }
            | Self::Distortion { enabled, .. }
            | Self::StereoEnhance { enabled, .. } => enabled,
        }
    }

    pub fn sanitize(&mut self) {
        match self {
            Self::Filter {
                cutoff_hz,
                resonance,
                ..
            } => {
                *cutoff_hz = safe_f32(*cutoff_hz, 2_200.0).clamp(40.0, 20_000.0);
                *resonance = safe_f32(*resonance, 0.707).clamp(0.1, 10.0);
            }
            Self::Reverb {
                room_size,
                damping,
                spread,
                wet,
                dry,
                ..
            } => {
                *room_size = safe_f32(*room_size, 0.65).clamp(0.05, 0.98);
                *damping = safe_f32(*damping, 0.45).clamp(0.0, 0.99);
                *spread = safe_f32(*spread, 0.85).clamp(0.0, 1.0);
                *wet = safe_f32(*wet, 0.30).clamp(0.0, 1.0);
                *dry = safe_f32(*dry, 0.85).clamp(0.0, 1.0);
            }
            Self::Delay {
                delay_ms,
                feedback,
                wet,
                ..
            } => {
                *delay_ms = safe_f32(*delay_ms, 240.0).clamp(5.0, 1_500.0);
                *feedback = safe_f32(*feedback, 0.35).clamp(0.0, 0.92);
                *wet = safe_f32(*wet, 0.25).clamp(0.0, 1.0);
            }
            Self::Compressor {
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                makeup_db,
                ..
            } => {
                *threshold_db = safe_f32(*threshold_db, -6.0).clamp(-48.0, 0.0);
                *ratio = safe_f32(*ratio, 4.0).clamp(1.0, 32.0);
                *attack_ms = safe_f32(*attack_ms, 5.0).clamp(0.5, 250.0);
                *release_ms = safe_f32(*release_ms, 80.0).clamp(5.0, 2_000.0);
                *makeup_db = safe_f32(*makeup_db, 0.0).clamp(-12.0, 24.0);
            }
            Self::Distortion { drive, wet, .. } => {
                *drive = safe_f32(*drive, 0.45).clamp(0.0, 1.0);
                *wet = safe_f32(*wet, 0.50).clamp(0.0, 1.0);
            }
            Self::StereoEnhance { width, .. } => {
                *width = safe_f32(*width, 1.25).clamp(0.0, 2.0);
            }
        }
    }

    pub fn instantiate(&self, sample_rate: u32) -> Box<dyn AudioEffectInstance> {
        let mut def = self.clone();
        def.sanitize();
        match def {
            AudioEffectDef::Filter {
                mode,
                cutoff_hz,
                resonance,
                enabled,
            } => Box::new(BiquadFilterInstance::new(
                mode,
                cutoff_hz,
                resonance,
                enabled,
                sample_rate,
            )),
            AudioEffectDef::Reverb {
                room_size,
                damping,
                spread,
                wet,
                dry,
                enabled,
            } => Box::new(FreeverbInstance::new(
                room_size,
                damping,
                spread,
                wet,
                dry,
                enabled,
                sample_rate,
            )),
            AudioEffectDef::Delay {
                delay_ms,
                feedback,
                wet,
                ping_pong,
                enabled,
            } => Box::new(StereoDelayInstance::new(
                delay_ms,
                feedback,
                wet,
                ping_pong,
                enabled,
                sample_rate,
            )),
            AudioEffectDef::Compressor {
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                makeup_db,
                enabled,
            } => Box::new(CompressorInstance::new(
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                makeup_db,
                enabled,
                sample_rate,
            )),
            AudioEffectDef::Distortion { mode, drive, wet, enabled } => {
                Box::new(DistortionInstance {
                    mode,
                    drive,
                    wet,
                    enabled,
                })
            }
            AudioEffectDef::StereoEnhance { width, enabled } => {
                Box::new(StereoEnhanceInstance { width, enabled })
            }
        }
    }
}

/// Real-time audio-thread DSP processor (mirrors Godot `AudioEffectInstance`).
pub trait AudioEffectInstance: Send {
    fn process(&mut self, frames: &mut [AudioFrame]);
    fn reset(&mut self);
}

// ─────────────────────────── 1. RBJ Biquad Filter ───────────────────────────

pub struct BiquadFilterInstance {
    enabled: bool,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1_l: f32,
    z2_l: f32,
    z1_r: f32,
    z2_r: f32,
}

impl BiquadFilterInstance {
    pub fn new(
        mode: FilterMode,
        cutoff_hz: f32,
        resonance: f32,
        enabled: bool,
        sample_rate: u32,
    ) -> Self {
        let mut inst = Self {
            enabled,
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        };
        inst.set_params(mode, cutoff_hz, resonance, sample_rate);
        inst
    }

    pub fn set_params(&mut self, mode: FilterMode, cutoff_hz: f32, resonance: f32, sample_rate: u32) {
        let sr = sample_rate.max(8_000) as f32;
        let fc = safe_f32(cutoff_hz, 2_200.0).clamp(40.0, sr * 0.45);
        let q = safe_f32(resonance, 0.707).clamp(0.1, 10.0);
        let w0 = TAU * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let (b0, b1, b2) = match mode {
            FilterMode::LowPass => ((1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5),
            FilterMode::HighPass => ((1.0 + cos_w0) * 0.5, -(1.0 + cos_w0), (1.0 + cos_w0) * 0.5),
            FilterMode::BandPass => (alpha, 0.0, -alpha),
        };
        let a0 = (1.0 + alpha).max(1e-6);
        self.b0 = b0 / a0;
        self.b1 = b1 / a0;
        self.b2 = b2 / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    #[inline]
    pub fn process_sample(&mut self, f: AudioFrame) -> AudioFrame {
        let f = f.sanitize();
        if !self.enabled {
            return f;
        }
        let y_l = self.b0 * f.left + self.z1_l;
        self.z1_l = self.b1 * f.left - self.a1 * y_l + self.z2_l;
        self.z2_l = self.b2 * f.left - self.a2 * y_l;

        let y_r = self.b0 * f.right + self.z1_r;
        self.z1_r = self.b1 * f.right - self.a1 * y_r + self.z2_r;
        self.z2_r = self.b2 * f.right - self.a2 * y_r;

        // Flush denormals & NaN
        if !self.z1_l.is_finite() || self.z1_l.abs() < 1e-20 {
            self.z1_l = 0.0;
        }
        if !self.z2_l.is_finite() || self.z2_l.abs() < 1e-20 {
            self.z2_l = 0.0;
        }
        if !self.z1_r.is_finite() || self.z1_r.abs() < 1e-20 {
            self.z1_r = 0.0;
        }
        if !self.z2_r.is_finite() || self.z2_r.abs() < 1e-20 {
            self.z2_r = 0.0;
        }
        AudioFrame::new(y_l, y_r).sanitize()
    }
}

impl AudioEffectInstance for BiquadFilterInstance {
    fn process(&mut self, frames: &mut [AudioFrame]) {
        if !self.enabled {
            return;
        }
        for f in frames.iter_mut() {
            *f = self.process_sample(*f);
        }
    }

    fn reset(&mut self) {
        self.z1_l = 0.0;
        self.z2_l = 0.0;
        self.z1_r = 0.0;
        self.z2_r = 0.0;
    }
}

// ─────────────────────────── 2. Schroeder / Freeverb Stereo Reverb ───────────────────────────

struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(16)],
            idx: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let input = if input.is_finite() { input } else { 0.0 };
        let out = self.buf[self.idx];
        let out = if out.is_finite() && out.abs() >= 1e-20 {
            out
        } else {
            0.0
        };
        self.filter_store = out * (1.0 - damp) + self.filter_store * damp;
        if self.filter_store.abs() < 1e-20 || !self.filter_store.is_finite() {
            self.filter_store = 0.0;
        }
        let next = input + self.filter_store * feedback;
        self.buf[self.idx] = if next.is_finite() && next.abs() >= 1e-20 {
            next.clamp(-8.0, 8.0)
        } else {
            0.0
        };
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.filter_store = 0.0;
        self.idx = 0;
    }
}

struct AllpassFilter {
    buf: Vec<f32>,
    idx: usize,
}

impl AllpassFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(8)],
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let input = if input.is_finite() { input } else { 0.0 };
        let buf_out = self.buf[self.idx];
        let buf_out = if buf_out.is_finite() && buf_out.abs() >= 1e-20 {
            buf_out
        } else {
            0.0
        };
        let out = -input + buf_out;
        let next = input + buf_out * 0.5;
        self.buf[self.idx] = if next.is_finite() && next.abs() >= 1e-20 {
            next.clamp(-8.0, 8.0)
        } else {
            0.0
        };
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        if out.is_finite() && out.abs() >= 1e-20 {
            out
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }
}

pub struct FreeverbInstance {
    enabled: bool,
    feedback: f32,
    damp: f32,
    wet1: f32,
    wet2: f32,
    dry: f32,
    combs_l: Vec<CombFilter>,
    combs_r: Vec<CombFilter>,
    allpasses_l: Vec<AllpassFilter>,
    allpasses_r: Vec<AllpassFilter>,
}

impl FreeverbInstance {
    pub fn new(
        room_size: f32,
        damping: f32,
        spread: f32,
        wet: f32,
        dry: f32,
        enabled: bool,
        sample_rate: u32,
    ) -> Self {
        let scale = (sample_rate.max(8_000) as f32) / 44_100.0;
        const COMB_TUNING: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
        const ALLPASS_TUNING: [usize; 4] = [556, 441, 341, 225];
        const STEREO_SPREAD: usize = 23;

        let combs_l = COMB_TUNING
            .iter()
            .map(|&n| CombFilter::new((n as f32 * scale) as usize))
            .collect();
        let combs_r = COMB_TUNING
            .iter()
            .map(|&n| CombFilter::new(((n + STEREO_SPREAD) as f32 * scale) as usize))
            .collect();
        let allpasses_l = ALLPASS_TUNING
            .iter()
            .map(|&n| AllpassFilter::new((n as f32 * scale) as usize))
            .collect();
        let allpasses_r = ALLPASS_TUNING
            .iter()
            .map(|&n| AllpassFilter::new(((n + STEREO_SPREAD) as f32 * scale) as usize))
            .collect();

        let mut inst = Self {
            enabled,
            feedback: 0.8,
            damp: 0.4,
            wet1: 0.3,
            wet2: 0.05,
            dry: 0.85,
            combs_l,
            combs_r,
            allpasses_l,
            allpasses_r,
        };
        inst.update_params(room_size, damping, spread, wet, dry);
        inst
    }

    pub fn update_params(&mut self, room_size: f32, damping: f32, spread: f32, wet: f32, dry: f32) {
        let rs = safe_f32(room_size, 0.65).clamp(0.05, 0.98);
        let dp = safe_f32(damping, 0.45).clamp(0.0, 0.98);
        let sp = safe_f32(spread, 0.85).clamp(0.0, 1.0);
        let w = safe_f32(wet, 0.30).clamp(0.0, 1.0);
        let d = safe_f32(dry, 0.85).clamp(0.0, 1.0);
        self.feedback = 0.70 + rs * 0.28;
        self.damp = dp * 0.45;
        self.wet1 = w * (sp * 0.5 + 0.5);
        self.wet2 = w * ((1.0 - sp) * 0.5);
        self.dry = d;
    }
}

impl AudioEffectInstance for FreeverbInstance {
    fn process(&mut self, frames: &mut [AudioFrame]) {
        if !self.enabled {
            return;
        }
        for f in frames.iter_mut() {
            let s = f.sanitize();
            let input = (s.left + s.right) * 0.015;
            let mut out_l = 0.0_f32;
            let mut out_r = 0.0_f32;
            for c in &mut self.combs_l {
                out_l += c.process(input, self.feedback, self.damp);
            }
            for c in &mut self.combs_r {
                out_r += c.process(input, self.feedback, self.damp);
            }
            for ap in &mut self.allpasses_l {
                out_l = ap.process(out_l);
            }
            for ap in &mut self.allpasses_r {
                out_r = ap.process(out_r);
            }
            let l = s.left * self.dry + out_l * self.wet1 + out_r * self.wet2;
            let r = s.right * self.dry + out_r * self.wet1 + out_l * self.wet2;
            *f = AudioFrame::new(l, r).sanitize();
        }
    }

    fn reset(&mut self) {
        for c in &mut self.combs_l {
            c.reset();
        }
        for c in &mut self.combs_r {
            c.reset();
        }
        for a in &mut self.allpasses_l {
            a.reset();
        }
        for a in &mut self.allpasses_r {
            a.reset();
        }
    }
}

// ─────────────────────────── 3. Stereo Delay ───────────────────────────

pub struct StereoDelayInstance {
    enabled: bool,
    feedback: f32,
    wet: f32,
    ping_pong: bool,
    buf: Vec<AudioFrame>,
    idx: usize,
}

impl StereoDelayInstance {
    pub fn new(
        delay_ms: f32,
        feedback: f32,
        wet: f32,
        ping_pong: bool,
        enabled: bool,
        sample_rate: u32,
    ) -> Self {
        let len = ((safe_f32(delay_ms, 240.0).clamp(5.0, 1_500.0) / 1_000.0)
            * sample_rate.max(8_000) as f32)
            .round() as usize;
        Self {
            enabled,
            feedback: safe_f32(feedback, 0.35).clamp(0.0, 0.92),
            wet: safe_f32(wet, 0.25).clamp(0.0, 1.0),
            ping_pong,
            buf: vec![AudioFrame::ZERO; len.max(16)],
            idx: 0,
        }
    }
}

impl AudioEffectInstance for StereoDelayInstance {
    fn process(&mut self, frames: &mut [AudioFrame]) {
        if !self.enabled || self.buf.is_empty() {
            return;
        }
        let flush = |v: f32| -> f32 {
            if v.is_finite() && v.abs() >= 1e-20 {
                v.clamp(-8.0, 8.0)
            } else {
                0.0
            }
        };
        for f in frames.iter_mut() {
            let s = f.sanitize();
            let delayed = self.buf[self.idx].sanitize();
            let write = if self.ping_pong {
                AudioFrame::new(
                    flush(s.left + delayed.right * self.feedback),
                    flush(s.right + delayed.left * self.feedback),
                )
            } else {
                AudioFrame::new(
                    flush(s.left + delayed.left * self.feedback),
                    flush(s.right + delayed.right * self.feedback),
                )
            };
            self.buf[self.idx] = write;
            self.idx += 1;
            if self.idx >= self.buf.len() {
                self.idx = 0;
            }
            *f = AudioFrame::new(
                s.left * (1.0 - self.wet * 0.5) + delayed.left * self.wet,
                s.right * (1.0 - self.wet * 0.5) + delayed.right * self.wet,
            )
            .sanitize();
        }
    }

    fn reset(&mut self) {
        self.buf.fill(AudioFrame::ZERO);
        self.idx = 0;
    }
}

// ─────────────────────────── 4. Dynamics Compressor / Soft Limiter ───────────────────────────

pub struct CompressorInstance {
    enabled: bool,
    threshold_lin: f32,
    ratio: f32,
    attack_coeff: f32,
    release_coeff: f32,
    makeup_lin: f32,
    env: f32,
}

impl CompressorInstance {
    pub fn new(
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
        makeup_db: f32,
        enabled: bool,
        sample_rate: u32,
    ) -> Self {
        let sr = sample_rate.max(8_000) as f32;
        let att_s = safe_f32(attack_ms, 5.0).clamp(0.5, 250.0) / 1_000.0;
        let rel_s = safe_f32(release_ms, 80.0).clamp(5.0, 2_000.0) / 1_000.0;
        Self {
            enabled,
            threshold_lin: db_to_linear(threshold_db).max(1e-4),
            ratio: safe_f32(ratio, 4.0).clamp(1.0, 32.0),
            attack_coeff: (-1.0 / (att_s * sr)).exp(),
            release_coeff: (-1.0 / (rel_s * sr)).exp(),
            makeup_lin: db_to_linear(makeup_db),
            env: 0.0,
        }
    }
}

impl AudioEffectInstance for CompressorInstance {
    fn process(&mut self, frames: &mut [AudioFrame]) {
        if !self.enabled {
            return;
        }
        for f in frames.iter_mut() {
            let s = f.sanitize();
            let level = s.left.abs().max(s.right.abs());
            let coeff = if level > self.env {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.env = level + coeff * (self.env - level);
            if !self.env.is_finite() || self.env < 1e-20 {
                self.env = 0.0;
            }
            let gain = if self.env > self.threshold_lin {
                let over = self.env / self.threshold_lin;
                let reduced = over.powf(1.0 / self.ratio - 1.0);
                reduced * self.makeup_lin
            } else {
                self.makeup_lin
            };
            *f = AudioFrame::new(s.left * gain, s.right * gain).sanitize();
        }
    }

    fn reset(&mut self) {
        self.env = 0.0;
    }
}

// ─────────────────────────── 5. Distortion (SoftClip / Overdrive / Bitcrush) ───────────────────────────

pub struct DistortionInstance {
    mode: DistortionMode,
    drive: f32,
    wet: f32,
    enabled: bool,
}

impl AudioEffectInstance for DistortionInstance {
    fn process(&mut self, frames: &mut [AudioFrame]) {
        if !self.enabled {
            return;
        }
        let drive = safe_f32(self.drive, 0.45).clamp(0.0, 1.0);
        let wet = safe_f32(self.wet, 0.50).clamp(0.0, 1.0);
        let shape = |x: f32| -> f32 {
            match self.mode {
                DistortionMode::SoftClip => {
                    let g = 1.0 + drive * 6.0;
                    (x * g).tanh() / g.tanh().max(1e-3)
                }
                DistortionMode::Overdrive => {
                    let g = 1.0 + drive * 12.0;
                    (x * g).clamp(-1.0, 1.0)
                }
                DistortionMode::Bitcrush => {
                    let steps = (32.0 - drive * 26.0).clamp(4.0, 32.0);
                    (x * steps).round() / steps
                }
            }
        };
        for f in frames.iter_mut() {
            let l = f.left * (1.0 - wet) + shape(f.left) * wet;
            let r = f.right * (1.0 - wet) + shape(f.right) * wet;
            *f = AudioFrame::new(l, r).sanitize();
        }
    }

    fn reset(&mut self) {}
}

// ─────────────────────────── 6. Stereo Enhance (Mid-Side Width) ───────────────────────────

pub struct StereoEnhanceInstance {
    width: f32,
    enabled: bool,
}

impl AudioEffectInstance for StereoEnhanceInstance {
    fn process(&mut self, frames: &mut [AudioFrame]) {
        if !self.enabled {
            return;
        }
        let w = safe_f32(self.width, 1.25).clamp(0.0, 2.0);
        for f in frames.iter_mut() {
            let mid = 0.5 * (f.left + f.right);
            let side = 0.5 * (f.left - f.right) * w;
            *f = AudioFrame::new(mid + side, mid - side).sanitize();
        }
    }

    fn reset(&mut self) {}
}
