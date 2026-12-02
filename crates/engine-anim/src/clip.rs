use crate::skeleton::{
    BonePose, SkeletonRig, euler_deg_to_quat, sanitize_clamp, sanitize_quat, sanitize_vec3,
};
use glam::{Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// Interpolation easing curve between two consecutive keyframes.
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
}

fn eval_cubic_bezier(x: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let cx1 = sanitize_clamp(x1, 0.0, 1.0, 0.25);
    let cx2 = sanitize_clamp(x2, 0.0, 1.0, 0.75);
    let cy1 = if y1.is_finite() { y1 } else { 0.0 };
    let cy2 = if y2.is_finite() { y2 } else { 1.0 };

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

    // Solve x(u) = x via Newton-Raphson with bisection fallback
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

/// Sparse per-bone keyframe: any omitted channel (`None`) leaves that channel free for independent timing!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Keyframe {
    pub time: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rot_deg: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<[f32; 3]>,
    #[serde(default)]
    pub easing: Easing,
}

impl Keyframe {
    pub fn rot(time: f32, rot_deg: [f32; 3], easing: Easing) -> Self {
        Self {
            time,
            pos: None,
            rot_deg: Some(rot_deg),
            scale: None,
            easing,
        }
    }

    pub fn pos(time: f32, pos: [f32; 3], easing: Easing) -> Self {
        Self {
            time,
            pos: Some(pos),
            rot_deg: None,
            scale: None,
            easing,
        }
    }

    pub fn trs(
        time: f32,
        pos: Option<[f32; 3]>,
        rot_deg: Option<[f32; 3]>,
        scale: Option<[f32; 3]>,
        easing: Easing,
    ) -> Self {
        Self {
            time,
            pos,
            rot_deg,
            scale,
            easing,
        }
    }
}

/// Keyframe track targeting a single named bone in a `SkeletonRig`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoneTrack {
    pub bone_name: String,
    #[serde(default)]
    pub keyframes: Vec<Keyframe>,
}

impl BoneTrack {
    /// Sample position channel at `time`, falling back to `rest_pos` if no position keys exist.
    pub fn sample_pos(&self, time: f32, rest_pos: Vec3) -> Vec3 {
        let time = if time.is_finite() { time } else { 0.0 };
        let mut keys: Vec<(f32, Vec3, Easing)> = self
            .keyframes
            .iter()
            .filter(|k| k.time.is_finite())
            .filter_map(|k| {
                k.pos
                    .map(|p| (k.time, sanitize_vec3(Vec3::from(p), rest_pos), k.easing))
            })
            .collect();
        if keys.is_empty() {
            return rest_pos;
        }
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        if time <= keys[0].0 {
            return keys[0].1;
        }
        let last = keys.len() - 1;
        if time >= keys[last].0 {
            return keys[last].1;
        }
        for i in 0..last {
            let (t0, v0, ease) = keys[i];
            let (t1, v1, _) = keys[i + 1];
            if time >= t0 && time <= t1 {
                let span = (t1 - t0).max(1e-6);
                let w = ease.eval((time - t0) / span);
                return v0.lerp(v1, w);
            }
        }
        keys[last].1
    }

    /// Sample rotation channel at `time` using shortest-path quaternion Slerp.
    pub fn sample_rot(&self, time: f32, rest_rot: Quat) -> Quat {
        let time = if time.is_finite() { time } else { 0.0 };
        let mut keys: Vec<(f32, Quat, Easing)> = self
            .keyframes
            .iter()
            .filter(|k| k.time.is_finite())
            .filter_map(|k| k.rot_deg.map(|r| (k.time, euler_deg_to_quat(r), k.easing)))
            .collect();
        if keys.is_empty() {
            return rest_rot;
        }
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        if time <= keys[0].0 {
            return keys[0].1;
        }
        let last = keys.len() - 1;
        if time >= keys[last].0 {
            return keys[last].1;
        }
        for i in 0..last {
            let (t0, q0, ease) = keys[i];
            let (t1, mut q1, _) = keys[i + 1];
            if time >= t0 && time <= t1 {
                let span = (t1 - t0).max(1e-6);
                let w = ease.eval((time - t0) / span);
                if q0.dot(q1) < 0.0 {
                    q1 = -q1;
                }
                return sanitize_quat(q0.slerp(q1, w));
            }
        }
        keys[last].1
    }

    /// Sample scale channel at `time`, falling back to `rest_scale` if no scale keys exist.
    pub fn sample_scale(&self, time: f32, rest_scale: Vec3) -> Vec3 {
        let time = if time.is_finite() { time } else { 0.0 };
        let mut keys: Vec<(f32, Vec3, Easing)> = self
            .keyframes
            .iter()
            .filter(|k| k.time.is_finite())
            .filter_map(|k| {
                k.scale
                    .map(|s| (k.time, sanitize_vec3(Vec3::from(s), rest_scale), k.easing))
            })
            .collect();
        if keys.is_empty() {
            return rest_scale;
        }
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        if time <= keys[0].0 {
            return keys[0].1;
        }
        let last = keys.len() - 1;
        if time >= keys[last].0 {
            return keys[last].1;
        }
        for i in 0..last {
            let (t0, v0, ease) = keys[i];
            let (t1, v1, _) = keys[i + 1];
            if time >= t0 && time <= t1 {
                let span = (t1 - t0).max(1e-6);
                let w = ease.eval((time - t0) / span);
                return v0.lerp(v1, w);
            }
        }
        keys[last].1
    }
}

/// Destination routing target for an animation timeline notify event.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnimNotifyKind {
    /// Emits a GAS `GameplayEvent` onto the owning entity (wakes `AbilityTask.wait_anim_notify` / `wait_event` / `Script.on_event`).
    #[default]
    GameplayEvent,
    /// Emits a GAS `GameplayCueEvent` directly to `cues/*.luau` (e.g. footstep dust, sword trail, impact burst).
    GameplayCue,
    /// Routes specifically as a `ScriptComp` / Luau notify callback event.
    LuauCallback,
}

/// Authored event pin on an `AnimClip` timeline (replaces blind `wait_delay` timers!).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimNotifyEvent {
    pub time: f32,
    pub tag: String,
    #[serde(default)]
    pub kind: AnimNotifyKind,
    #[serde(default)]
    pub magnitude: f32,
    #[serde(default)]
    pub payload: serde_json::Value,
}

/// Headless keyframed animation clip (Ink Studio `K.anim.timeline`-inspired, pure serializable data).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimClip {
    pub name: String,
    pub duration: f32,
    #[serde(default = "default_true")]
    pub looping: bool,
    /// Optional per-clip stepped pixel-art FPS quantization (e.g. `Some(12.0)`).
    /// `None` inherits `AnimPlayerComp.quantize_fps`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantize_fps: Option<f32>,
    #[serde(default)]
    pub tracks: Vec<BoneTrack>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notifies: Vec<AnimNotifyEvent>,
}

/// Quantize a continuous clip timestamp to stepped pixel-art FPS (e.g. 8/12/15 FPS).
pub fn quantize_clip_time(time: f32, duration: f32, looping: bool, quantize_fps: Option<f32>) -> f32 {
    let dur = if duration.is_finite() { duration.max(1e-5) } else { 1.0 };
    let t = if !time.is_finite() {
        0.0
    } else if looping {
        time.rem_euclid(dur)
    } else {
        time.clamp(0.0, dur)
    };
    let Some(fps) = quantize_fps else {
        return t;
    };
    if !fps.is_finite() || fps <= 0.0 {
        return t;
    }
    let f = fps.clamp(1.0, 240.0);
    // `+ 1e-5` guards exact frame multiples (e.g. t = 0.25 at 12fps -> 3.0, never 2.9999999 -> 2)
    let q = (t * f + 1e-5).floor() / f;
    if looping {
        q.rem_euclid(dur)
    } else {
        q.clamp(0.0, dur)
    }
}

impl AnimClip {
    /// Sample full local bone poses for `rig` at `time` using the clip's own `self.looping`.
    pub fn sample_pose(
        &self,
        rig: &SkeletonRig,
        time: f32,
        player_quantize_fps: Option<f32>,
        smooth_root_motion: bool,
    ) -> Vec<BonePose> {
        self.sample_pose_with_looping(rig, time, player_quantize_fps, smooth_root_motion, self.looping)
    }

    /// Sample full local bone poses for `rig` at `time` with an explicit `looping` override
    /// (respecting `AnimState.looping`, `MotionLayer.looping`, and `ActiveCrossfade.from_looping`).
    pub fn sample_pose_with_looping(
        &self,
        rig: &SkeletonRig,
        time: f32,
        player_quantize_fps: Option<f32>,
        smooth_root_motion: bool,
        looping: bool,
    ) -> Vec<BonePose> {
        let eff_fps = self.quantize_fps.or(player_quantize_fps);
        let dur = if self.duration.is_finite() {
            self.duration.max(1e-5)
        } else {
            1.0
        };
        let cont_t = if !time.is_finite() {
            0.0
        } else if looping {
            time.rem_euclid(dur)
        } else {
            time.clamp(0.0, dur)
        };
        let q_t = quantize_clip_time(cont_t, dur, looping, eff_fps);

        let mut poses = rig.rest_poses();
        for track in &self.tracks {
            let Some(b_idx) = rig.bone_index(&track.bone_name) else {
                continue;
            };
            let rest = poses[b_idx];
            let is_root = rig.bones[b_idx].parent.is_none();
            let pos_t = if smooth_root_motion && is_root {
                cont_t
            } else {
                q_t
            };
            poses[b_idx] = BonePose {
                pos: track.sample_pos(pos_t, rest.pos),
                rot: track.sample_rot(q_t, rest.rot),
                scale: track.sample_scale(q_t, rest.scale),
            };
        }
        poses
    }

    /// Deterministically collect all `AnimNotifyEvent`s crossed during `(prev_time, curr_time]`
    /// in strict chronological order (pre-wrap tail events BEFORE post-wrap head events!).
    /// Handles first-frame `t == 0` (`just_started`), first-frame wrap (`just_started && wrapped`),
    /// and standard loop wrap-around cleanly without dropping or reordering events.
    pub fn collect_notifies(
        &self,
        prev_time: f32,
        curr_time: f32,
        wrapped: bool,
        just_started: bool,
    ) -> Vec<AnimNotifyEvent> {
        if self.notifies.is_empty() {
            return Vec::new();
        }
        let dur = if self.duration.is_finite() {
            self.duration.max(1e-5)
        } else {
            1.0
        };
        let mut sorted: Vec<AnimNotifyEvent> = self
            .notifies
            .iter()
            .filter(|ev| ev.time.is_finite())
            .cloned()
            .collect();
        sorted.sort_by(|a, b| a.time.total_cmp(&b.time));

        let mut fired = Vec::new();
        if just_started && wrapped {
            // First full cycle [0.0, dur], followed by wrapped head [0.0, curr_time]
            for ev in &sorted {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= dur + 1e-6 {
                    fired.push(ev.clone());
                }
            }
            for ev in &sorted {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        } else if just_started {
            for ev in &sorted {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        } else if wrapped {
            // Strict chronological order: tail (prev_time, dur] FIRST, then head [0.0, curr_time]
            for ev in &sorted {
                let et = ev.time.clamp(0.0, dur);
                if et > prev_time + 1e-6 && et <= dur + 1e-6 {
                    fired.push(ev.clone());
                }
            }
            for ev in &sorted {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        } else {
            for ev in &sorted {
                let et = ev.time.clamp(0.0, dur);
                if et > prev_time + 1e-6 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        }
        fired
    }
}
