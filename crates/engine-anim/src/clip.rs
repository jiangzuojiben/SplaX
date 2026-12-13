use crate::skeleton::{BonePose, SkeletonRig, euler_deg_to_quat, sanitize_quat, sanitize_vec3};
pub use engine_curve::Easing;
use glam::{Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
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

enum ChannelBracket<T> {
    Empty,
    Single(T),
    Span {
        t0: f32,
        v0: T,
        ease: Easing,
        t1: f32,
        v1: T,
    },
}

fn find_channel_bracket<T: Copy>(
    keyframes: &[Keyframe],
    time: f32,
    extract: impl Fn(&Keyframe) -> Option<T>,
) -> ChannelBracket<T> {
    if keyframes.is_empty() {
        return ChannelBracket::Empty;
    }

    // Fast path (99.9% of clips): keyframes already have finite non-decreasing timestamps ->
    // zero allocations + O(log K) binary search via `partition_point`!
    let mut sorted_finite = true;
    let mut prev_t = f32::NEG_INFINITY;
    for k in keyframes {
        if !k.time.is_finite() || k.time < prev_t {
            sorted_finite = false;
            break;
        }
        prev_t = k.time;
    }

    if sorted_finite {
        let split = keyframes.partition_point(|k| k.time < time);
        let right = keyframes[split..]
            .iter()
            .find_map(|k| extract(k).map(|v| (k.time, v)));
        let left = keyframes[..split]
            .iter()
            .rev()
            .find_map(|k| extract(k).map(|v| (k.time, v, k.easing)));

        return match (left, right) {
            (None, None) => ChannelBracket::Empty,
            (None, Some((_, v1))) => ChannelBracket::Single(v1),
            (Some((_, v0, _)), None) => ChannelBracket::Single(v0),
            (Some((t0, v0, ease)), Some((t1, v1))) => {
                if t1 <= time {
                    ChannelBracket::Single(v1)
                } else {
                    ChannelBracket::Span {
                        t0,
                        v0,
                        ease,
                        t1,
                        v1,
                    }
                }
            }
        };
    }

    // Fallback for unsorted or non-finite keyframes: sort raw values first (no Euler->Quat trig yet!).
    let mut keys: Vec<(f32, T, Easing)> = keyframes
        .iter()
        .filter(|k| k.time.is_finite())
        .filter_map(|k| extract(k).map(|v| (k.time, v, k.easing)))
        .collect();
    if keys.is_empty() {
        return ChannelBracket::Empty;
    }
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    if time <= keys[0].0 {
        return ChannelBracket::Single(keys[0].1);
    }
    let last = keys.len() - 1;
    if time >= keys[last].0 {
        return ChannelBracket::Single(keys[last].1);
    }
    let idx = keys.partition_point(|k| k.0 < time);
    if idx == 0 {
        return ChannelBracket::Single(keys[0].1);
    }
    let (t0, v0, ease) = keys[idx - 1];
    let (t1, v1, _) = keys[idx];
    ChannelBracket::Span {
        t0,
        v0,
        ease,
        t1,
        v1,
    }
}

impl BoneTrack {
    /// Sample position channel at `time`, falling back to `rest_pos` if no position keys exist.
    pub fn sample_pos(&self, time: f32, rest_pos: Vec3) -> Vec3 {
        let time = if time.is_finite() { time } else { 0.0 };
        match find_channel_bracket(&self.keyframes, time, |k| k.pos) {
            ChannelBracket::Empty => rest_pos,
            ChannelBracket::Single(p) => sanitize_vec3(Vec3::from(p), rest_pos),
            ChannelBracket::Span {
                t0,
                v0,
                ease,
                t1,
                v1,
            } => {
                let p0 = sanitize_vec3(Vec3::from(v0), rest_pos);
                let p1 = sanitize_vec3(Vec3::from(v1), rest_pos);
                let span = (t1 - t0).max(1e-6);
                let w = ease.eval((time - t0) / span);
                p0.lerp(p1, w)
            }
        }
    }

    /// Sample rotation channel at `time` using shortest-path quaternion Slerp.
    /// Converts ONLY the 1–2 bracketing keyframes from Euler degrees to `Quat`.
    pub fn sample_rot(&self, time: f32, rest_rot: Quat) -> Quat {
        let time = if time.is_finite() { time } else { 0.0 };
        match find_channel_bracket(&self.keyframes, time, |k| k.rot_deg) {
            ChannelBracket::Empty => rest_rot,
            ChannelBracket::Single(r) => euler_deg_to_quat(r),
            ChannelBracket::Span {
                t0,
                v0,
                ease,
                t1,
                v1,
            } => {
                let q0 = euler_deg_to_quat(v0);
                let mut q1 = euler_deg_to_quat(v1);
                let span = (t1 - t0).max(1e-6);
                let w = ease.eval((time - t0) / span);
                if q0.dot(q1) < 0.0 {
                    q1 = -q1;
                }
                sanitize_quat(q0.slerp(q1, w))
            }
        }
    }

    /// Sample scale channel at `time`, falling back to `rest_scale` if no scale keys exist.
    pub fn sample_scale(&self, time: f32, rest_scale: Vec3) -> Vec3 {
        let time = if time.is_finite() { time } else { 0.0 };
        match find_channel_bracket(&self.keyframes, time, |k| k.scale) {
            ChannelBracket::Empty => rest_scale,
            ChannelBracket::Single(s) => sanitize_vec3(Vec3::from(s), rest_scale),
            ChannelBracket::Span {
                t0,
                v0,
                ease,
                t1,
                v1,
            } => {
                let s0 = sanitize_vec3(Vec3::from(v0), rest_scale);
                let s1 = sanitize_vec3(Vec3::from(v1), rest_scale);
                let span = (t1 - t0).max(1e-6);
                let w = ease.eval((time - t0) / span);
                s0.lerp(s1, w)
            }
        }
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

    /// Sample full local bone poses for `rig` at `time` into a reusable `poses` buffer.
    pub fn sample_pose_with_looping_into(
        &self,
        rig: &SkeletonRig,
        time: f32,
        player_quantize_fps: Option<f32>,
        smooth_root_motion: bool,
        looping: bool,
        poses: &mut Vec<BonePose>,
    ) {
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

        rig.rest_poses_into(poses);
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
        let mut poses = Vec::with_capacity(rig.bones.len());
        self.sample_pose_with_looping_into(
            rig,
            time,
            player_quantize_fps,
            smooth_root_motion,
            looping,
            &mut poses,
        );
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

        let mut sorted_finite = true;
        let mut prev_t = f32::NEG_INFINITY;
        for ev in &self.notifies {
            if !ev.time.is_finite() || ev.time < prev_t {
                sorted_finite = false;
                break;
            }
            prev_t = ev.time;
        }

        let mut sorted_buf: Vec<AnimNotifyEvent>;
        let ordered: &[AnimNotifyEvent] = if sorted_finite {
            &self.notifies
        } else {
            sorted_buf = self
                .notifies
                .iter()
                .filter(|ev| ev.time.is_finite())
                .cloned()
                .collect();
            sorted_buf.sort_by(|a, b| a.time.total_cmp(&b.time));
            &sorted_buf
        };

        let mut fired = Vec::new();
        if just_started && wrapped {
            for ev in ordered {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= dur + 1e-6 {
                    fired.push(ev.clone());
                }
            }
            for ev in ordered {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        } else if just_started {
            for ev in ordered {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        } else if wrapped {
            for ev in ordered {
                let et = ev.time.clamp(0.0, dur);
                if et > prev_time + 1e-6 && et <= dur + 1e-6 {
                    fired.push(ev.clone());
                }
            }
            for ev in ordered {
                let et = ev.time.clamp(0.0, dur);
                if et >= 0.0 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        } else {
            for ev in ordered {
                let et = ev.time.clamp(0.0, dur);
                if et > prev_time + 1e-6 && et <= curr_time + 1e-6 {
                    fired.push(ev.clone());
                }
            }
        }
        fired
    }
}
