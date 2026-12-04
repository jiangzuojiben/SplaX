//! 1D parametric curves, easing functions (shared with `engine-anim`, `engine-vfx`, `engine-cinematics`),
//! and RGBA color gradients.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MAX_CURVE1D_KEYS: usize = 128;
pub const MAX_GRADIENT_STOPS: usize = 32;

#[inline]
pub(crate) fn clean_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
pub(crate) fn clean_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback.clamp(lo, hi)
    }
}

/// Interpolation easing curve between two consecutive keyframes.
/// Wire-compatible with `engine_anim::Easing`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Easing {
    Step,
    #[default]
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    CubicBezier {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
    },
}

impl Easing {
    pub fn eval(self, u: f32) -> f32 {
        let t = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
        match self {
            Easing::Step => {
                if t >= 1.0 { 1.0 } else { 0.0 }
            }
            Easing::Linear => t,
            Easing::EaseIn => t * t,
            Easing::EaseOut => 1.0 - (1.0 - t) * (1.0 - t),
            Easing::EaseInOut => t * t * (3.0 - 2.0 * t),
            Easing::CubicBezier { x1, y1, x2, y2 } => eval_cubic_bezier(t, x1, y1, x2, y2),
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "step" => Some(Self::Step),
            "linear" => Some(Self::Linear),
            "ease_in" | "easein" => Some(Self::EaseIn),
            "ease_out" | "easeout" => Some(Self::EaseOut),
            "ease_in_out" | "easeinout" | "smooth" => Some(Self::EaseInOut),
            _ => None,
        }
    }
}

pub fn eval_cubic_bezier(x: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let x = clean_clamp(x, 0.0, 1.0, 0.0);
    let cx1 = clean_clamp(x1, 0.0, 1.0, 0.25);
    let cx2 = clean_clamp(x2, 0.0, 1.0, 0.75);
    let cy1 = clean_f32(y1, 0.0);
    let cy2 = clean_f32(y2, 1.0);

    let sample_x = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * cx1 + 3.0 * inv * u * u * cx2 + u * u * u
    };
    let sample_dx = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * cx1 + 6.0 * inv * u * (cx2 - cx1) + 3.0 * u * u * (1.0 - cx2)
    };
    let sample_y = |u: f32| -> f32 {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * cy1 + 3.0 * inv * u * u * cy2 + u * u * u
    };

    let mut u = x;
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    for _ in 0..8 {
        let err = sample_x(u) - x;
        if err.abs() < 1e-5 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let d = sample_dx(u);
        if d.abs() > 1e-5 {
            let next = u - err / d;
            u = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        } else {
            u = 0.5 * (lo + hi);
        }
    }
    sample_y(u.clamp(0.0, 1.0))
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KeyInterp {
    Step,
    #[default]
    Linear,
    Hermite,
    EaseIn,
    EaseOut,
    EaseInOut,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurveKey {
    pub time: f32,
    pub value: f32,
    #[serde(default)]
    pub in_tangent: f32,
    #[serde(default)]
    pub out_tangent: f32,
    #[serde(default)]
    pub interp: KeyInterp,
}

impl CurveKey {
    pub fn linear(time: f32, value: f32) -> Self {
        Self {
            time,
            value,
            in_tangent: 0.0,
            out_tangent: 0.0,
            interp: KeyInterp::Linear,
        }
    }

    pub fn smooth(time: f32, value: f32) -> Self {
        Self {
            time,
            value,
            in_tangent: 0.0,
            out_tangent: 0.0,
            interp: KeyInterp::EaseInOut,
        }
    }

    pub fn hermite(time: f32, value: f32, in_tangent: f32, out_tangent: f32) -> Self {
        Self {
            time,
            value,
            in_tangent,
            out_tangent,
            interp: KeyInterp::Hermite,
        }
    }
}

/// 1D keyframed parametric curve (normalized `[0, 1]` or arbitrary time domain).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Curve1D {
    #[serde(default = "default_unit_keys")]
    pub keys: Vec<CurveKey>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clamp_min: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clamp_max: Option<f32>,
}

fn default_unit_keys() -> Vec<CurveKey> {
    vec![CurveKey::linear(0.0, 1.0), CurveKey::linear(1.0, 1.0)]
}

impl Default for Curve1D {
    fn default() -> Self {
        Self::constant(1.0)
    }
}

impl Curve1D {
    pub fn constant(v: f32) -> Self {
        let v = clean_f32(v, 1.0);
        Self {
            keys: vec![CurveKey::linear(0.0, v), CurveKey::linear(1.0, v)],
            clamp_min: None,
            clamp_max: None,
        }
    }

    pub fn linear(start: f32, end: f32) -> Self {
        Self {
            keys: vec![
                CurveKey::linear(0.0, clean_f32(start, 0.0)),
                CurveKey::linear(1.0, clean_f32(end, 1.0)),
            ],
            clamp_min: None,
            clamp_max: None,
        }
    }

    pub fn fade_out() -> Self {
        Self {
            keys: vec![
                CurveKey::smooth(0.0, 1.0),
                CurveKey::smooth(0.65, 0.85),
                CurveKey::smooth(1.0, 0.0),
            ],
            clamp_min: Some(0.0),
            clamp_max: Some(1.0),
        }
    }

    pub fn bell(peak: f32) -> Self {
        let p = clean_f32(peak, 1.0);
        Self {
            keys: vec![
                CurveKey::smooth(0.0, 0.0),
                CurveKey::smooth(0.35, p),
                CurveKey::smooth(1.0, 0.0),
            ],
            clamp_min: None,
            clamp_max: None,
        }
    }

    pub fn from_keys(keys: Vec<CurveKey>) -> Self {
        let mut c = Self {
            keys,
            clamp_min: None,
            clamp_max: None,
        };
        c.sanitize();
        c
    }

    pub fn sanitize(&mut self) {
        if self.keys.len() > MAX_CURVE1D_KEYS {
            self.keys.truncate(MAX_CURVE1D_KEYS);
        }
        for k in &mut self.keys {
            k.time = clean_f32(k.time, 0.0);
            k.value = clean_f32(k.value, 0.0);
            k.in_tangent = clean_f32(k.in_tangent, 0.0);
            k.out_tangent = clean_f32(k.out_tangent, 0.0);
        }
        self.keys.sort_by(|a, b| a.time.total_cmp(&b.time));
        if self.keys.is_empty() {
            self.keys = default_unit_keys();
        }
        self.clamp_min = self.clamp_min.filter(|v| v.is_finite());
        self.clamp_max = self.clamp_max.filter(|v| v.is_finite());
        if let (Some(lo), Some(hi)) = (self.clamp_min, self.clamp_max) {
            if lo > hi {
                self.clamp_min = Some(hi);
                self.clamp_max = Some(lo);
            }
        }
    }

    fn apply_clamp(&self, v: f32) -> f32 {
        let mut out = clean_f32(v, 0.0);
        if let Some(lo) = self.clamp_min.filter(|x| x.is_finite()) {
            out = out.max(lo);
        }
        if let Some(hi) = self.clamp_max.filter(|x| x.is_finite()) {
            out = out.min(hi);
        }
        out
    }

    pub fn eval(&self, t: f32) -> f32 {
        if self.keys.is_empty() {
            return self.apply_clamp(0.0);
        }
        let t = clean_f32(t, 0.0);
        if self.keys.len() == 1 || t <= self.keys[0].time {
            return self.apply_clamp(self.keys[0].value);
        }
        let last = self.keys.last().unwrap();
        if t >= last.time {
            return self.apply_clamp(last.value);
        }

        // Binary search for segment [k0, k1]
        let idx = self
            .keys
            .partition_point(|k| k.time <= t)
            .saturating_sub(1)
            .min(self.keys.len() - 2);
        let k0 = self.keys[idx];
        let k1 = self.keys[idx + 1];
        let span = (k1.time - k0.time).max(1e-6);
        let u = ((t - k0.time) / span).clamp(0.0, 1.0);

        let val = match k0.interp {
            KeyInterp::Step => k0.value,
            KeyInterp::Linear => k0.value + (k1.value - k0.value) * u,
            KeyInterp::EaseIn => {
                let e = Easing::EaseIn.eval(u);
                k0.value + (k1.value - k0.value) * e
            }
            KeyInterp::EaseOut => {
                let e = Easing::EaseOut.eval(u);
                k0.value + (k1.value - k0.value) * e
            }
            KeyInterp::EaseInOut => {
                let e = Easing::EaseInOut.eval(u);
                k0.value + (k1.value - k0.value) * e
            }
            KeyInterp::Hermite => {
                let u2 = u * u;
                let u3 = u2 * u;
                let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                let h10 = u3 - 2.0 * u2 + u;
                let h01 = -2.0 * u3 + 3.0 * u2;
                let h11 = u3 - u2;
                h00 * k0.value
                    + h10 * (k0.out_tangent * span)
                    + h01 * k1.value
                    + h11 * (k1.in_tangent * span)
            }
        };
        self.apply_clamp(val)
    }

    pub fn sample_uniform(&self, count: usize) -> Vec<(f32, f32)> {
        let n = count.clamp(2, 256);
        let t0 = self.keys.first().map(|k| k.time).unwrap_or(0.0);
        let t1 = self.keys.last().map(|k| k.time).unwrap_or(1.0).max(t0 + 1e-4);
        (0..n)
            .map(|i| {
                let u = i as f32 / (n - 1) as f32;
                let t = t0 + (t1 - t0) * u;
                (t, self.eval(t))
            })
            .collect()
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GradientBlendMode {
    #[default]
    LinearRgb,
    Step,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GradientStop {
    pub time: f32,
    pub color: [u8; 4],
}

impl GradientStop {
    pub fn new(time: f32, color: [u8; 4]) -> Self {
        Self {
            time: clean_clamp(time, 0.0, 1.0, 0.0),
            color,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ColorGradient {
    #[serde(default = "default_gradient_stops")]
    pub stops: Vec<GradientStop>,
    #[serde(default)]
    pub blend_mode: GradientBlendMode,
}

fn default_gradient_stops() -> Vec<GradientStop> {
    vec![
        GradientStop::new(0.0, [255, 255, 255, 255]),
        GradientStop::new(1.0, [255, 255, 255, 0]),
    ]
}

impl Default for ColorGradient {
    fn default() -> Self {
        Self {
            stops: default_gradient_stops(),
            blend_mode: GradientBlendMode::LinearRgb,
        }
    }
}

impl ColorGradient {
    pub fn solid(color: [u8; 4]) -> Self {
        Self {
            stops: vec![GradientStop::new(0.0, color), GradientStop::new(1.0, color)],
            blend_mode: GradientBlendMode::LinearRgb,
        }
    }

    pub fn two_tone(start: [u8; 4], end: [u8; 4]) -> Self {
        Self {
            stops: vec![GradientStop::new(0.0, start), GradientStop::new(1.0, end)],
            blend_mode: GradientBlendMode::LinearRgb,
        }
    }

    pub fn sanitize(&mut self) {
        if self.stops.len() > MAX_GRADIENT_STOPS {
            self.stops.truncate(MAX_GRADIENT_STOPS);
        }
        for s in &mut self.stops {
            s.time = clean_clamp(s.time, 0.0, 1.0, 0.0);
        }
        self.stops.sort_by(|a, b| a.time.total_cmp(&b.time));
        if self.stops.is_empty() {
            self.stops = default_gradient_stops();
        }
    }

    pub fn eval_rgba8(&self, t: f32) -> [u8; 4] {
        if self.stops.is_empty() {
            return [255, 255, 255, 255];
        }
        let t = clean_clamp(t, 0.0, 1.0, 0.0);
        if self.stops.len() == 1 || t <= self.stops[0].time {
            return self.stops[0].color;
        }
        let last = self.stops.last().unwrap();
        if t >= last.time {
            return last.color;
        }
        let idx = self
            .stops
            .partition_point(|s| s.time <= t)
            .saturating_sub(1)
            .min(self.stops.len() - 2);
        let s0 = self.stops[idx];
        let s1 = self.stops[idx + 1];
        if self.blend_mode == GradientBlendMode::Step {
            return s0.color;
        }
        let span = (s1.time - s0.time).max(1e-6);
        let u = ((t - s0.time) / span).clamp(0.0, 1.0);
        let mut out = [0u8; 4];
        for i in 0..4 {
            let a = s0.color[i] as f32;
            let b = s1.color[i] as f32;
            out[i] = (a + (b - a) * u).round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    pub fn eval_rgba_f32(&self, t: f32) -> [f32; 4] {
        let c = self.eval_rgba8(t);
        [
            c[0] as f32 / 255.0,
            c[1] as f32 / 255.0,
            c[2] as f32 / 255.0,
            c[3] as f32 / 255.0,
        ]
    }
}
