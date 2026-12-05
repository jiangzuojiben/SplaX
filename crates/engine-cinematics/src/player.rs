//! Deterministic Level Sequencer evaluator separating pure-function State tracks `f(t)`
//! from forward-crossing Impulse tracks `(prev_t, curr_t]` with nested Sub-Sequence recursion.

use crate::sequence::{
    AudioImpulseEvent, LightingStyleKey, MAX_SUBSEQ_DEPTH, SequenceAsset, SequenceEventMarker,
    SequenceLoopMode, SequenceTrack, SequencerComp, TrackBinding, TransformKey, VfxImpulseEvent,
    normalize_uri,
};
use engine_curve::Easing;
use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Evaluated Transform state from a `TransformTrack` (either TRS keyframes or Spline rail).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedTransform {
    pub binding: TrackBinding,
    pub pos: Option<[f32; 3]>,
    pub rot_deg: Option<[f32; 3]>,
    pub scale: Option<[f32; 3]>,
    pub spline_rail_binding: Option<TrackBinding>,
    pub spline_t: Option<f32>,
}

/// Evaluated Skeletal Animation state at absolute clip time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedSkeletalAnim {
    pub binding: TrackBinding,
    pub clip_name: String,
    pub local_time: f32,
    pub weight: f32,
    pub looping: bool,
}

/// Evaluated Lighting, Emissive & RenderSettings state at time `t`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedLightingStyle {
    pub binding: Option<TrackBinding>,
    pub light_intensity: Option<f32>,
    pub light_color: Option<[f32; 3]>,
    pub emissive_intensity: Option<f32>,
    pub emissive_color: Option<[f32; 3]>,
    pub exposure_ev: Option<f32>,
    pub bloom_intensity: Option<f32>,
    pub fog_density: Option<f32>,
    pub sun_azimuth_deg: Option<f32>,
    pub sun_elevation_deg: Option<f32>,
}

/// Evaluated continuous Audio RTPC value at time `t`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedAudioRtpc {
    pub rtpc_name: String,
    pub binding: Option<TrackBinding>,
    pub value: f32,
}

/// Active CameraCut state at time `t`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedCameraCut {
    pub camera_binding: TrackBinding,
    pub blend_in_sec: f32,
    pub blend_easing: Easing,
    pub fov_override: Option<f32>,
    pub roll_deg_override: Option<f32>,
    pub entered_this_tick: bool,
    pub trauma_impulse: f32,
}

/// Forward-crossing impulse event emitted during `(prev_t, curr_t]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SequenceImpulse {
    Vfx {
        binding: Option<TrackBinding>,
        event: VfxImpulseEvent,
    },
    Audio {
        binding: Option<TrackBinding>,
        event: AudioImpulseEvent,
    },
    EventMarker {
        binding: Option<TrackBinding>,
        marker: SequenceEventMarker,
    },
}

/// Combined State + Impulse evaluation output for one frame or scrub pose.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SequenceEvalOutput {
    pub evaluated_time: f32,
    pub camera_cut: Option<EvaluatedCameraCut>,
    pub transforms: Vec<EvaluatedTransform>,
    pub skeletal_anims: Vec<EvaluatedSkeletalAnim>,
    pub lighting_styles: Vec<EvaluatedLightingStyle>,
    pub audio_rtpcs: Vec<EvaluatedAudioRtpc>,
    pub impulses: Vec<SequenceImpulse>,
}

/// Advance a `SequencerComp` by `dt` seconds and evaluate all State + Impulse tracks (with Sub-Sequences).
pub fn step_sequencer<F>(
    comp: &mut SequencerComp,
    asset: &SequenceAsset,
    dt: f32,
    resolver: &F,
) -> SequenceEvalOutput
where
    F: Fn(&str) -> Option<SequenceAsset>,
{
    let dur = asset.duration.max(0.05);
    let loop_mode = comp.loop_mode_override.unwrap_or(asset.loop_mode);
    let rate = if comp.play_rate.is_finite() {
        comp.play_rate
    } else {
        1.0
    };
    let prev_t = comp.runtime.time;
    if comp.runtime.direction == 0.0 {
        comp.runtime.direction = 1.0;
    }

    let mut curr_t = prev_t;
    let mut intervals: Vec<(f32, f32)> = Vec::new();
    let emit_impulses = comp.runtime.playing && dt > 0.0 && rate != 0.0;

    if comp.runtime.playing && dt > 0.0 {
        let delta = dt * rate * comp.runtime.direction;
        match loop_mode {
            SequenceLoopMode::Once => {
                curr_t = (prev_t + delta).clamp(0.0, dur);
                if delta > 0.0 {
                    intervals.push((prev_t, curr_t));
                }
                if (delta > 0.0 && curr_t >= dur) || (delta < 0.0 && curr_t <= 0.0) {
                    comp.runtime.playing = false;
                    comp.runtime.completed = true;
                }
            }
            SequenceLoopMode::Loop => {
                let raw = prev_t + delta;
                if delta > 0.0 {
                    // Multi-wrap impulse collector!
                    let mut rem_start = prev_t;
                    let mut rem_end = raw;
                    let mut guard = 0;
                    while rem_end > dur && guard < 16 {
                        intervals.push((rem_start, dur));
                        rem_start = -1e-6;
                        rem_end -= dur;
                        guard += 1;
                    }
                    curr_t = rem_end.rem_euclid(dur);
                    intervals.push((rem_start, curr_t));
                } else {
                    curr_t = raw.rem_euclid(dur);
                }
            }
            SequenceLoopMode::PingPong => {
                let raw = prev_t + delta;
                if raw >= dur {
                    if delta > 0.0 {
                        intervals.push((prev_t, dur));
                    }
                    curr_t = (2.0 * dur - raw).clamp(0.0, dur);
                    comp.runtime.direction = -1.0;
                } else if raw <= 0.0 {
                    curr_t = (-raw).clamp(0.0, dur);
                    comp.runtime.direction = 1.0;
                } else {
                    if delta > 0.0 {
                        intervals.push((prev_t, raw));
                    }
                    curr_t = raw;
                }
            }
        }
    }

    comp.runtime.prev_time = prev_t;
    comp.runtime.time = curr_t;

    let sample_t = quantize_time(curr_t, asset.quantize_fps);
    let mut out = SequenceEvalOutput {
        evaluated_time: sample_t,
        ..Default::default()
    };
    let mut uri_stack = vec![normalize_uri(&comp.sequence_uri)];
    evaluate_asset_recursive(
        asset,
        sample_t,
        if emit_impulses { &intervals } else { &[] },
        0,
        &mut uri_stack,
        resolver,
        &mut out,
    );
    out
}

/// Pure non-destructive scrub evaluation `f(t)` (never fires Impulse tracks — safe for Edit preview & backward scrub!).
pub fn evaluate_sequence_scrub<F>(
    asset: &SequenceAsset,
    root_uri: &str,
    time: f32,
    resolver: &F,
) -> SequenceEvalOutput
where
    F: Fn(&str) -> Option<SequenceAsset>,
{
    let dur = asset.duration.max(0.05);
    let clamped = if time.is_finite() {
        time.clamp(0.0, dur)
    } else {
        0.0
    };
    let sample_t = quantize_time(clamped, asset.quantize_fps);
    let mut out = SequenceEvalOutput {
        evaluated_time: sample_t,
        ..Default::default()
    };
    let mut uri_stack = vec![normalize_uri(root_uri)];
    evaluate_asset_recursive(asset, sample_t, &[], 0, &mut uri_stack, resolver, &mut out);
    out
}

fn quantize_time(t: f32, q_fps: Option<f32>) -> f32 {
    if let Some(fps) = q_fps {
        if fps.is_finite() && fps >= 1.0 {
            return (t * fps).floor() / fps;
        }
    }
    t
}

fn crossed_forward(event_t: f32, intervals: &[(f32, f32)]) -> bool {
    intervals.iter().any(|&(a, b)| {
        if a <= 0.0 && event_t == 0.0 && b >= 0.0 {
            true
        } else {
            event_t > a && event_t <= b
        }
    })
}

fn evaluate_asset_recursive<F>(
    asset: &SequenceAsset,
    t: f32,
    impulse_intervals: &[(f32, f32)],
    depth: usize,
    uri_stack: &mut Vec<String>,
    resolver: &F,
    out: &mut SequenceEvalOutput,
) where
    F: Fn(&str) -> Option<SequenceAsset>,
{
    if depth > MAX_SUBSEQ_DEPTH {
        return;
    }
    let sample_t = quantize_time(t, asset.quantize_fps);

    for track in &asset.tracks {
        match track {
            SequenceTrack::CameraCut { segments, .. } => {
                if let Some(seg) = segments.iter().rev().find(|s| sample_t >= s.start && sample_t <= s.end) {
                    let entered = crossed_forward(seg.start, impulse_intervals);
                    out.camera_cut = Some(EvaluatedCameraCut {
                        camera_binding: seg.camera_binding.clone(),
                        blend_in_sec: seg.blend_in_sec,
                        blend_easing: seg.blend_easing,
                        fov_override: seg.fov_override,
                        roll_deg_override: seg.roll_deg_override,
                        entered_this_tick: entered,
                        trauma_impulse: if entered { seg.trauma_impulse } else { 0.0 },
                    });
                }
            }
            SequenceTrack::Transform {
                binding,
                keys,
                spline_rail_binding,
                spline_progress,
                ..
            } => {
                let (pos, rot_deg, scale) = eval_transform_keys(keys, sample_t);
                let spline_t = spline_progress
                    .as_ref()
                    .map(|c| c.eval(sample_t).clamp(0.0, 1.0));
                if pos.is_some()
                    || rot_deg.is_some()
                    || scale.is_some()
                    || (spline_rail_binding.is_some() && spline_t.is_some())
                {
                    out.transforms.push(EvaluatedTransform {
                        binding: binding.clone(),
                        pos,
                        rot_deg,
                        scale,
                        spline_rail_binding: spline_rail_binding.clone(),
                        spline_t,
                    });
                }
            }
            SequenceTrack::SkeletalAnim {
                binding, segments, ..
            } => {
                for seg in segments {
                    if sample_t >= seg.start && sample_t <= seg.end {
                        let local_time = (sample_t - seg.start) * seg.speed.max(0.0);
                        out.skeletal_anims.push(EvaluatedSkeletalAnim {
                            binding: binding.clone(),
                            clip_name: seg.clip_name.clone(),
                            local_time,
                            weight: seg.weight.clamp(0.0, 1.0),
                            looping: seg.looping,
                        });
                    }
                }
            }
            SequenceTrack::LightingAndStyle { binding, keys, .. } => {
                if let Some(ls) = eval_lighting_keys(binding.clone(), keys, sample_t) {
                    out.lighting_styles.push(ls);
                }
            }
            SequenceTrack::AudioRtpc {
                rtpc_name,
                binding,
                curve,
                ..
            } => {
                out.audio_rtpcs.push(EvaluatedAudioRtpc {
                    rtpc_name: rtpc_name.clone(),
                    binding: binding.clone(),
                    value: curve.eval(sample_t),
                });
            }
            SequenceTrack::VfxAndVolume {
                binding, events, ..
            } => {
                if !impulse_intervals.is_empty() {
                    for ev in events {
                        if crossed_forward(ev.time, impulse_intervals) {
                            out.impulses.push(SequenceImpulse::Vfx {
                                binding: binding.clone(),
                                event: ev.clone(),
                            });
                        }
                    }
                }
            }
            SequenceTrack::AudioEvent {
                binding, events, ..
            } => {
                if !impulse_intervals.is_empty() {
                    for ev in events {
                        if crossed_forward(ev.time, impulse_intervals) {
                            out.impulses.push(SequenceImpulse::Audio {
                                binding: binding.clone(),
                                event: ev.clone(),
                            });
                        }
                    }
                }
            }
            SequenceTrack::EventMarker {
                binding, markers, ..
            } => {
                if !impulse_intervals.is_empty() {
                    for mk in markers {
                        if crossed_forward(mk.time, impulse_intervals) {
                            out.impulses.push(SequenceImpulse::EventMarker {
                                binding: binding.clone(),
                                marker: mk.clone(),
                            });
                        }
                    }
                }
            }
            SequenceTrack::SubSequence { segments, .. } => {
                for seg in segments {
                    if sample_t < seg.start || sample_t > seg.end {
                        continue;
                    }
                    let norm = normalize_uri(&seg.sequence_uri);
                    if !norm.is_empty() && uri_stack.contains(&norm) {
                        continue; // Cycle guard!
                    }
                    let child_opt = seg
                        .inline_sequence
                        .as_deref()
                        .cloned()
                        .or_else(|| resolver(&seg.sequence_uri));
                    let Some(child) = child_opt else {
                        continue;
                    };
                    let ts = seg.time_scale.max(0.01);
                    let child_dur = child.duration.max(0.05);
                    let raw_local = (sample_t - seg.start) * ts + seg.start_offset;
                    let child_t = if seg.loop_sub {
                        raw_local.rem_euclid(child_dur)
                    } else {
                        raw_local.clamp(0.0, child_dur)
                    };

                    // Map parent impulse intervals into child local time
                    let mut child_intervals = Vec::new();
                    for &(ia, ib) in impulse_intervals {
                        let ca = ia.max(seg.start);
                        let cb = ib.min(seg.end);
                        if cb > ca || (ia <= seg.start && ib >= seg.start) {
                            let la = ((ca - seg.start) * ts + seg.start_offset).max(0.0);
                            let lb = ((cb - seg.start) * ts + seg.start_offset).min(child_dur);
                            let la_adj = if ia < seg.start && seg.start_offset == 0.0 {
                                -1e-6
                            } else {
                                la
                            };
                            child_intervals.push((la_adj, lb));
                        }
                    }

                    uri_stack.push(norm);
                    evaluate_asset_recursive(
                        &child,
                        child_t,
                        &child_intervals,
                        depth + 1,
                        uri_stack,
                        resolver,
                        out,
                    );
                    uri_stack.pop();
                }
            }
        }
    }
}

fn eval_transform_keys(
    keys: &[TransformKey],
    t: f32,
) -> (Option<[f32; 3]>, Option<[f32; 3]>, Option<[f32; 3]>) {
    if keys.is_empty() {
        return (None, None, None);
    }
    if keys.len() == 1 || t <= keys[0].time {
        let k = &keys[0];
        return (k.pos, k.rot_deg, k.scale);
    }
    let last = &keys[keys.len() - 1];
    if t >= last.time {
        return (last.pos, last.rot_deg, last.scale);
    }
    for w in keys.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if t >= a.time && t <= b.time {
            let span = (b.time - a.time).max(1e-6);
            let u = b.easing.eval(((t - a.time) / span).clamp(0.0, 1.0));
            let pos = lerp_opt_vec3(a.pos, b.pos, u);
            let rot = slerp_opt_euler_deg(a.rot_deg, b.rot_deg, u);
            let scale = lerp_opt_vec3(a.scale, b.scale, u);
            return (pos, rot, scale);
        }
    }
    (last.pos, last.rot_deg, last.scale)
}

fn eval_lighting_keys(
    binding: Option<TrackBinding>,
    keys: &[LightingStyleKey],
    t: f32,
) -> Option<EvaluatedLightingStyle> {
    if keys.is_empty() {
        return None;
    }
    if keys.len() == 1 || t <= keys[0].time {
        let k = &keys[0];
        return Some(EvaluatedLightingStyle {
            binding,
            light_intensity: k.light_intensity,
            light_color: k.light_color,
            emissive_intensity: k.emissive_intensity,
            emissive_color: k.emissive_color,
            exposure_ev: k.exposure_ev,
            bloom_intensity: k.bloom_intensity,
            fog_density: k.fog_density,
            sun_azimuth_deg: k.sun_azimuth_deg,
            sun_elevation_deg: k.sun_elevation_deg,
        });
    }
    let last = &keys[keys.len() - 1];
    if t >= last.time {
        return Some(EvaluatedLightingStyle {
            binding,
            light_intensity: last.light_intensity,
            light_color: last.light_color,
            emissive_intensity: last.emissive_intensity,
            emissive_color: last.emissive_color,
            exposure_ev: last.exposure_ev,
            bloom_intensity: last.bloom_intensity,
            fog_density: last.fog_density,
            sun_azimuth_deg: last.sun_azimuth_deg,
            sun_elevation_deg: last.sun_elevation_deg,
        });
    }
    for w in keys.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if t >= a.time && t <= b.time {
            let span = (b.time - a.time).max(1e-6);
            let u = b.easing.eval(((t - a.time) / span).clamp(0.0, 1.0));
            return Some(EvaluatedLightingStyle {
                binding,
                light_intensity: lerp_opt_f32(a.light_intensity, b.light_intensity, u),
                light_color: lerp_opt_vec3(a.light_color, b.light_color, u),
                emissive_intensity: lerp_opt_f32(a.emissive_intensity, b.emissive_intensity, u),
                emissive_color: lerp_opt_vec3(a.emissive_color, b.emissive_color, u),
                exposure_ev: lerp_opt_f32(a.exposure_ev, b.exposure_ev, u),
                bloom_intensity: lerp_opt_f32(a.bloom_intensity, b.bloom_intensity, u),
                fog_density: lerp_opt_f32(a.fog_density, b.fog_density, u),
                sun_azimuth_deg: lerp_opt_f32(a.sun_azimuth_deg, b.sun_azimuth_deg, u),
                sun_elevation_deg: lerp_opt_f32(a.sun_elevation_deg, b.sun_elevation_deg, u),
            });
        }
    }
    None
}

fn lerp_opt_f32(a: Option<f32>, b: Option<f32>, u: f32) -> Option<f32> {
    match (a, b) {
        (Some(va), Some(vb)) => Some(va + (vb - va) * u),
        (Some(va), None) => Some(va),
        (None, Some(vb)) => Some(vb),
        (None, None) => None,
    }
}

fn lerp_opt_vec3(a: Option<[f32; 3]>, b: Option<[f32; 3]>, u: f32) -> Option<[f32; 3]> {
    match (a, b) {
        (Some(va), Some(vb)) => Some(Vec3::from(va).lerp(Vec3::from(vb), u).to_array()),
        (Some(va), None) => Some(va),
        (None, Some(vb)) => Some(vb),
        (None, None) => None,
    }
}

fn slerp_opt_euler_deg(a: Option<[f32; 3]>, b: Option<[f32; 3]>, u: f32) -> Option<[f32; 3]> {
    match (a, b) {
        (Some(va), Some(vb)) => {
            let qa = Quat::from_euler(
                EulerRot::YXZ,
                va[1].to_radians(),
                va[0].to_radians(),
                va[2].to_radians(),
            );
            let qb = Quat::from_euler(
                EulerRot::YXZ,
                vb[1].to_radians(),
                vb[0].to_radians(),
                vb[2].to_radians(),
            );
            let q = qa.slerp(qb, u);
            let (ry, rx, rz) = q.to_euler(EulerRot::YXZ);
            Some([rx.to_degrees(), ry.to_degrees(), rz.to_degrees()])
        }
        (Some(va), None) => Some(va),
        (None, Some(vb)) => Some(vb),
        (None, None) => None,
    }
}
