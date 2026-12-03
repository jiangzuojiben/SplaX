use crate::types::{AudioBuffer, AudioFrame, DEFAULT_MIX_RATE, SynthPreset};
use std::f32::consts::TAU;

/// Deterministic SplitMix64 PRNG for repeatable procedural audio synthesis.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[-1.0, 1.0]`.
    fn next_bipolar(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

/// Synthesize a crisp, zero-asset stereo PCM buffer for any built-in HD-2D / pixel-art preset.
pub fn synthesize_preset(preset: SynthPreset, sample_rate: u32) -> AudioBuffer {
    let sr = if sample_rate >= 8_000 {
        sample_rate
    } else {
        DEFAULT_MIX_RATE
    };
    let srf = sr as f32;
    let seed = (preset as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95);
    let mut rng = Rng::new(seed);

    let (duration_s, looping_hint) = match preset {
        SynthPreset::FootstepStone => (0.14, false),
        SynthPreset::FootstepWood => (0.16, false),
        SynthPreset::FootstepWater => (0.24, false),
        SynthPreset::FootstepIce => (0.18, false),
        SynthPreset::SwordSlash => (0.26, false),
        SynthPreset::FireballExplosion => (0.78, false),
        SynthPreset::FrostChime => (0.65, false),
        SynthPreset::LightningZap => (0.36, false),
        SynthPreset::HealShrineChord => (1.15, false),
        SynthPreset::GateRumble => (0.95, false),
        SynthPreset::AmbientWindLoop => (2.0, true),
        SynthPreset::AmbientFountainLoop => (2.0, true),
        SynthPreset::CampfireCrackleLoop => (2.0, true),
        SynthPreset::BellToll => (1.40, false),
    };

    let count = ((duration_s * srf).round() as usize).max(64);
    let mut frames = Vec::with_capacity(count);
    let mut lp_l = 0.0_f32;
    let mut lp_r = 0.0_f32;
    let mut hp_prev_l = 0.0_f32;
    let mut hp_prev_r = 0.0_f32;
    let mut phase = 0.0_f32;
    let mut phase2 = 0.0_f32;

    for i in 0..count {
        let t = i as f32 / srf;
        let u = i as f32 / count as f32;
        let n_l = rng.next_bipolar();
        let n_r = rng.next_bipolar();

        let (l, r) = match preset {
            SynthPreset::FootstepStone => {
                let env = (t / 0.004).min(1.0) * (-t * 28.0).exp();
                let body = (TAU * (155.0 - 70.0 * u) * t).sin() * 0.45;
                lp_l += 0.28 * (n_l - lp_l);
                lp_r += 0.28 * (n_r - lp_r);
                let grit = (n_l - lp_l) * 0.55;
                let grit_r = (n_r - lp_r) * 0.55;
                ((body + grit) * env * 0.8, (body + grit_r) * env * 0.8)
            }
            SynthPreset::FootstepWood => {
                let env = (t / 0.005).min(1.0) * (-t * 20.0).exp();
                let knock = (TAU * 210.0 * t).sin() * 0.55 + (TAU * 390.0 * t).sin() * 0.25;
                lp_l += 0.18 * (n_l - lp_l);
                lp_r += 0.18 * (n_r - lp_r);
                ((knock + lp_l * 0.35) * env * 0.78, (knock + lp_r * 0.35) * env * 0.78)
            }
            SynthPreset::FootstepWater => {
                let env = (t / 0.012).min(1.0) * (-t * 11.0).exp();
                lp_l += 0.32 * (n_l - lp_l);
                lp_r += 0.32 * (n_r - lp_r);
                let splash_l = lp_l - hp_prev_l * 0.65;
                let splash_r = lp_r - hp_prev_r * 0.65;
                hp_prev_l = lp_l;
                hp_prev_r = lp_r;
                let droplet = (TAU * (520.0 + 420.0 * u) * t).sin() * 0.22 * (-t * 18.0).exp();
                ((splash_l * 0.8 + droplet) * env, (splash_r * 0.8 + droplet) * env)
            }
            SynthPreset::FootstepIce => {
                let env = (t / 0.003).min(1.0) * (-t * 24.0).exp();
                let crunch_l = (n_l - hp_prev_l) * 0.45;
                let crunch_r = (n_r - hp_prev_r) * 0.45;
                hp_prev_l = n_l;
                hp_prev_r = n_r;
                let crystal = (TAU * 2450.0 * t).sin() * 0.28 + (TAU * 3680.0 * t).sin() * 0.18;
                ((crunch_l + crystal) * env * 0.72, (crunch_r + crystal) * env * 0.72)
            }
            SynthPreset::SwordSlash => {
                let env = (t / 0.015).min(1.0) * (-t * 11.5).exp();
                let sweep = 2400.0 * (1.0 - 0.75 * u);
                let alpha = (TAU * sweep / srf).clamp(0.02, 0.8);
                lp_l += alpha * (n_l - lp_l);
                lp_r += alpha * (n_r - lp_r);
                let ring = (TAU * (880.0 - 260.0 * u) * t).sin() * 0.32 * (-t * 14.0).exp();
                ((lp_l * 0.75 + ring) * env * 0.85, (lp_r * 0.75 + ring) * env * 0.85)
            }
            SynthPreset::FireballExplosion => {
                let env = (t / 0.008).min(1.0) * (-t * 4.2).exp();
                let freq = 110.0 * (-t * 5.0).exp() + 34.0;
                phase += TAU * freq / srf;
                let sub = phase.sin() * 0.65;
                lp_l += 0.12 * (n_l - lp_l);
                lp_r += 0.12 * (n_r - lp_r);
                let crackle = if (i % 137) < 4 { n_l * 0.4 } else { 0.0 };
                let s_l = (sub + lp_l * 0.85 + crackle) * env;
                let s_r = (sub + lp_r * 0.85 - crackle * 0.6) * env;
                (s_l.tanh() * 0.85, s_r.tanh() * 0.85)
            }
            SynthPreset::FrostChime => {
                let env = (t / 0.008).min(1.0) * (-t * 4.8).exp();
                let f1 = 1046.5_f32; // C6
                let f2 = 1567.98_f32; // G6
                let f3 = 2093.0_f32; // C7
                let s_l = (TAU * f1 * t).sin() * 0.42
                    + (TAU * (f2 * 1.003) * t).sin() * 0.28
                    + (TAU * f3 * t).sin() * 0.18 * (-t * 8.0).exp();
                let s_r = (TAU * (f1 * 0.998) * t).sin() * 0.42
                    + (TAU * f2 * t).sin() * 0.28
                    + (TAU * (f3 * 1.004) * t).sin() * 0.18 * (-t * 8.0).exp();
                (s_l * env * 0.75, s_r * env * 0.75)
            }
            SynthPreset::LightningZap => {
                let env = (t / 0.004).min(1.0) * (-t * 8.5).exp();
                let mod_f = 180.0 + 900.0 * (1.0 - u);
                phase += TAU * mod_f / srf;
                let buzz = (phase.sin() * 3.2).tanh() * 0.45;
                let snap = (n_l - hp_prev_l) * 0.5;
                hp_prev_l = n_l;
                let snap_r = (n_r - hp_prev_r) * 0.5;
                hp_prev_r = n_r;
                ((buzz + snap) * env * 0.8, (buzz + snap_r) * env * 0.8)
            }
            SynthPreset::HealShrineChord => {
                let env = (t / 0.06).min(1.0) * (-t * 2.4).exp();
                // Warm emerald major-9th arpeggio chord (C5 - E5 - G5 - B5 - D6)
                let notes = [523.25_f32, 659.25, 783.99, 987.77, 1174.66];
                let mut sum_l = 0.0_f32;
                let mut sum_r = 0.0_f32;
                for (ni, &nf) in notes.iter().enumerate() {
                    let onset = ni as f32 * 0.055;
                    if t >= onset {
                        let dt = t - onset;
                        let n_env = (dt / 0.025).min(1.0) * (-dt * 2.6).exp();
                        let pan = (ni as f32 / 4.0) * 0.6 + 0.2;
                        let sig = (TAU * nf * dt).sin() * 0.75 + (TAU * nf * 2.0 * dt).sin() * 0.15;
                        sum_l += sig * n_env * (1.0 - pan * 0.5);
                        sum_r += sig * n_env * (0.5 + pan * 0.5);
                    }
                }
                (sum_l * env * 0.35, sum_r * env * 0.35)
            }
            SynthPreset::GateRumble => {
                let env = (t / 0.08).min(1.0) * (1.0 - (u - 0.75).max(0.0) / 0.25).clamp(0.0, 1.0);
                phase += TAU * (52.0 + 14.0 * (TAU * 2.5 * t).sin()) / srf;
                lp_l += 0.06 * (n_l - lp_l);
                lp_r += 0.06 * (n_r - lp_r);
                let grind = phase.sin() * 0.45 + lp_l * 0.65;
                let grind_r = phase.sin() * 0.45 + lp_r * 0.65;
                (grind * env * 0.75, grind_r * env * 0.75)
            }
            SynthPreset::AmbientWindLoop => {
                let lfo = 0.5 + 0.5 * (TAU * 1.0 * u).sin();
                let alpha = 0.018 + 0.032 * lfo;
                lp_l += alpha * (n_l - lp_l);
                lp_r += alpha * (n_r - lp_r);
                let whistle = (TAU * (260.0 + 40.0 * lfo) * t).sin() * 0.04 * lfo;
                (lp_l * 0.55 + whistle, lp_r * 0.55 - whistle)
            }
            SynthPreset::AmbientFountainLoop => {
                // Bright sparkling water cascade (rich high-mid content so occlusion LPF is super obvious!)
                let lfo = 0.5 + 0.5 * (TAU * 2.0 * u).sin();
                lp_l += (0.28 + 0.10 * lfo) * (n_l - lp_l);
                lp_r += (0.28 + 0.10 * lfo) * (n_r - lp_r);
                let bright_l = lp_l - hp_prev_l * 0.45;
                let bright_r = lp_r - hp_prev_r * 0.45;
                hp_prev_l = lp_l;
                hp_prev_r = lp_r;
                let shimmer = (TAU * 1860.0 * t).sin() * 0.08 * lfo
                    + (TAU * 3120.0 * t).sin() * 0.06 * (1.0 - lfo);
                (
                    (bright_l * 0.52 + shimmer).clamp(-0.9, 0.9),
                    (bright_r * 0.52 - shimmer).clamp(-0.9, 0.9),
                )
            }
            SynthPreset::CampfireCrackleLoop => {
                lp_l += 0.09 * (n_l - lp_l);
                lp_r += 0.09 * (n_r - lp_r);
                let pop = if (i % 823) < 6 || (i % 1511) < 4 {
                    n_l * 0.65
                } else {
                    0.0
                };
                let pop_r = if (i % 977) < 5 { n_r * 0.65 } else { 0.0 };
                let warmth = (TAU * 75.0 * t).sin() * 0.08;
                (
                    (lp_l * 0.45 + pop + warmth).clamp(-0.9, 0.9),
                    (lp_r * 0.45 + pop_r + warmth).clamp(-0.9, 0.9),
                )
            }
            SynthPreset::BellToll => {
                // Rich cathedral bell with harmonic + inharmonic partials (great for occlusion & reverb!)
                let env = (t / 0.005).min(1.0) * (-t * 2.1).exp();
                let hi_env = (t / 0.003).min(1.0) * (-t * 5.2).exp();
                phase += TAU * 440.0 / srf;
                phase2 += TAU * 880.0 / srf;
                let p1 = phase.sin() * 0.45;
                let p2 = phase2.sin() * 0.25 * hi_env;
                let p3 = (TAU * 1318.5 * t).sin() * 0.18 * hi_env;
                let p4 = (TAU * 2637.0 * t).sin() * 0.12 * (-t * 7.5).exp();
                let p5 = (TAU * 4186.0 * t).sin() * 0.09 * (-t * 9.5).exp();
                let s_l = (p1 + p2 + p3 + p4 + p5) * env;
                let s_r = (p1 + p2 * 0.95 + p3 * 1.05 + p4 * 0.92 + p5) * env;
                (s_l * 0.78, s_r * 0.78)
            }
        };

        frames.push(AudioFrame::new(l, r).sanitize());
    }

    // Smooth seamless loop crossfade for looping ambient presets
    if looping_hint && frames.len() > 2048 {
        let fade = 1024usize;
        let n = frames.len();
        for k in 0..fade {
            let alpha = k as f32 / fade as f32;
            let tail = frames[n - fade + k];
            let head = frames[k];
            frames[k] = AudioFrame::new(
                head.left * alpha + tail.left * (1.0 - alpha),
                head.right * alpha + tail.right * (1.0 - alpha),
            );
        }
        frames.truncate(n - fade);
    }

    AudioBuffer {
        sample_rate: sr,
        frames,
        looping_hint,
    }
}
