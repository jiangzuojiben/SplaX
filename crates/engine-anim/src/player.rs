use crate::blend::{BoneMask, LayerBlendMode, MotionLayer, blend_poses};
use crate::clip::{AnimClip, AnimNotifyEvent};
use crate::ik::{solve_aim_constraint_with_scratch, solve_two_bone_ik_with_scratch};
use crate::machine::{ActiveCrossfade, AnimParamValue, AnimStateMachine};
use crate::skeleton::{SkeletonComp, SkeletonRig, sanitize_clamp};
use crate::spring::{SquashStretchFx, step_spring_bones_with_scratch};
use glam::Mat4;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

/// Output of a single `AnimPlayerComp::evaluate_tick` call for downstream runtime reconciliation.
#[derive(Clone, Debug, Default)]
pub struct AnimTickOutput {
    pub fired_notifies: Vec<AnimNotifyEvent>,
}

/// Lightweight structured telemetry snapshot exposed to Studio Live Debugger & `splax anim inspect`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AnimInspectSnapshot {
    pub enabled: bool,
    pub playing: bool,
    pub speed: f32,
    pub quantize_fps: Option<f32>,
    pub smooth_root_motion: bool,
    pub current_state: String,
    pub current_clip: String,
    pub state_time: f32,
    pub clip_duration: f32,
    pub crossfading_from: Option<String>,
    pub crossfade_alpha: f32,
    pub params: BTreeMap<String, AnimParamValue>,
    pub active_layers: Vec<LayerSnapshot>,
    pub available_clips: Vec<String>,
    pub available_states: Vec<String>,
    pub bone_count: usize,
    pub socket_names: Vec<String>,
    pub skinned: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LayerSnapshot {
    pub name: String,
    pub clip_name: String,
    pub weight: f32,
    pub time: f32,
    pub blend_mode: LayerBlendMode,
}

/// First-class ECS Animation Player component combining Ink Studio's headless timeline,
/// layered motion blending, state machine, stepped pixel FPS, and squash-and-stretch FX.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AnimPlayerComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub playing: bool,
    #[serde(default = "default_one")]
    pub speed: f32,
    /// Optional global stepped pixel-art FPS quantization (e.g. `Some(12.0)` for crisp 12fps retro animation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantize_fps: Option<f32>,
    /// Keep root-bone translation smooth at 60fps while stepping limb rotations at `quantize_fps`.
    #[serde(default = "default_true")]
    pub smooth_root_motion: bool,
    #[serde(default)]
    pub clips: Vec<AnimClip>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_machine: Option<AnimStateMachine>,
    /// Fallback clip name when no `state_machine` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_clip: Option<String>,
    /// Authored motion layers (base overrides / masked upper-body / additive layers).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<MotionLayer>,

    // ── Transient runtime state (stripped on serde, isolated in Play snapshots) ──
    #[serde(skip)]
    #[schemars(skip)]
    pub current_state: String,
    #[serde(skip)]
    #[schemars(skip)]
    pub state_time: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub state_prev_time: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub just_started: bool,
    #[serde(skip)]
    #[schemars(skip)]
    pub crossfade: Option<ActiveCrossfade>,
    #[serde(skip)]
    #[schemars(skip)]
    pub params: BTreeMap<String, AnimParamValue>,
    #[serde(skip)]
    #[schemars(skip)]
    pub runtime_layers: Vec<MotionLayer>,
    #[serde(skip)]
    #[schemars(skip)]
    pub squash: Option<SquashStretchFx>,
    #[serde(skip)]
    #[schemars(skip)]
    pub runtime_initialized: bool,
}

impl Default for AnimPlayerComp {
    fn default() -> Self {
        Self {
            enabled: true,
            playing: true,
            speed: 1.0,
            quantize_fps: Some(12.0),
            smooth_root_motion: true,
            clips: Vec::new(),
            state_machine: None,
            default_clip: None,
            layers: Vec::new(),
            current_state: String::new(),
            state_time: 0.0,
            state_prev_time: 0.0,
            just_started: true,
            crossfade: None,
            params: BTreeMap::new(),
            runtime_layers: Vec::new(),
            squash: None,
            runtime_initialized: false,
        }
    }
}

impl AnimPlayerComp {
    pub fn find_clip(&self, name: &str) -> Option<&AnimClip> {
        self.clips
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name))
    }

    pub fn ensure_runtime_init(&mut self) {
        if self.runtime_initialized {
            return;
        }
        self.params.clear();
        if let Some(ref sm) = self.state_machine {
            self.params = sm.initial_params.clone();
            self.current_state = if !sm.entry_state.is_empty() {
                sm.entry_state.clone()
            } else {
                sm.states
                    .first()
                    .map(|s| s.name.clone())
                    .unwrap_or_default()
            };
        } else {
            self.current_state = self
                .default_clip
                .clone()
                .or_else(|| self.clips.first().map(|c| c.name.clone()))
                .unwrap_or_default();
        }
        self.state_time = 0.0;
        self.state_prev_time = 0.0;
        self.just_started = true;
        self.crossfade = None;
        self.runtime_layers = self
            .layers
            .iter()
            .cloned()
            .map(|mut l| {
                l.target_weight = sanitize_clamp(l.target_weight, 0.0, 1.0, 1.0);
                l.blend_in = sanitize_clamp(l.blend_in, 0.0, 60.0, 0.0);
                l.blend_out = sanitize_clamp(l.blend_out, 0.0, 60.0, 0.0);
                l.active = l.target_weight > 1e-4;
                l.weight = if l.active { l.target_weight } else { 0.0 };
                l.time = 0.0;
                l.prev_time = 0.0;
                l.just_started = true;
                l.fading_out = false;
                l
            })
            .collect();
        self.squash = None;
        self.runtime_initialized = true;
    }

    pub fn reset_runtime(&mut self) {
        self.current_state.clear();
        self.state_time = 0.0;
        self.state_prev_time = 0.0;
        self.just_started = true;
        self.crossfade = None;
        self.params.clear();
        self.runtime_layers.clear();
        self.squash = None;
        self.runtime_initialized = false;
    }

    pub fn set_float(&mut self, param: impl Into<String>, value: f32) {
        self.ensure_runtime_init();
        let v = if value.is_finite() { value } else { 0.0 };
        self.params.insert(param.into(), AnimParamValue::Float(v));
    }

    pub fn set_bool(&mut self, param: impl Into<String>, value: bool) {
        self.ensure_runtime_init();
        self.params.insert(param.into(), AnimParamValue::Bool(value));
    }

    pub fn set_int(&mut self, param: impl Into<String>, value: i32) {
        self.ensure_runtime_init();
        self.params.insert(param.into(), AnimParamValue::Int(value));
    }

    pub fn set_trigger(&mut self, param: impl Into<String>) {
        self.ensure_runtime_init();
        self.params
            .insert(param.into(), AnimParamValue::Trigger(true));
    }

    pub fn trigger_squash_stretch(&mut self, scale_y: f32, duration: f32) {
        self.ensure_runtime_init();
        self.squash = Some(SquashStretchFx::new(scale_y, duration));
    }

    fn transition_to_state(
        &mut self,
        state_or_clip: &str,
        crossfade_duration: f32,
    ) -> Result<(), String> {
        self.ensure_runtime_init();
        let valid = self
            .state_machine
            .as_ref()
            .and_then(|sm| sm.find_state(state_or_clip))
            .is_some()
            || self.find_clip(state_or_clip).is_some();
        if !valid {
            return Err(format!(
                "Animation state or clip '{state_or_clip}' not found"
            ));
        }

        let (prev_clip, prev_speed, prev_loop) = self.resolve_active_clip_meta();
        let clean_xf = sanitize_clamp(crossfade_duration, 0.0, 5.0, 0.0);
        if clean_xf > 1e-4 && !prev_clip.is_empty() {
            self.crossfade = Some(ActiveCrossfade {
                from_clip: prev_clip,
                from_time: self.state_time,
                from_speed: sanitize_clamp(prev_speed, 0.0, 10.0, 1.0),
                from_looping: prev_loop,
                elapsed: 0.0,
                duration: clean_xf.max(0.01),
            });
        } else {
            self.crossfade = None;
        }
        self.current_state = state_or_clip.to_string();
        self.state_time = 0.0;
        self.state_prev_time = 0.0;
        self.just_started = true;
        Ok(())
    }

    /// Immediately transition to a state name (or direct clip name) with optional crossfade duration,
    /// and resume playback (`playing = true`).
    pub fn play(&mut self, state_or_clip: &str, crossfade_duration: f32) -> Result<(), String> {
        self.transition_to_state(state_or_clip, crossfade_duration)?;
        self.playing = true;
        Ok(())
    }

    /// Activate or re-trigger a masked/additive `MotionLayer` on top of the base state machine.
    #[allow(clippy::too_many_arguments)]
    pub fn play_layer(
        &mut self,
        layer_name: &str,
        clip_name: &str,
        mask: Option<BoneMask>,
        mode: Option<LayerBlendMode>,
        blend_in: f32,
        blend_out: f32,
        looping: bool,
    ) -> Result<(), String> {
        self.ensure_runtime_init();
        if self.find_clip(clip_name).is_none() {
            return Err(format!("Animation clip '{clip_name}' not found"));
        }
        let clean_bi = sanitize_clamp(blend_in, 0.0, 60.0, 0.0);
        let clean_bo = sanitize_clamp(blend_out, 0.0, 60.0, 0.0);
        if let Some(layer) = self
            .runtime_layers
            .iter_mut()
            .find(|l| l.name.eq_ignore_ascii_case(layer_name))
        {
            layer.clip_name = clip_name.to_string();
            if let Some(m) = mask {
                layer.mask = m;
            }
            if let Some(bm) = mode {
                layer.blend_mode = bm;
            }
            layer.blend_in = clean_bi;
            layer.blend_out = clean_bo;
            layer.looping = looping;
            layer.target_weight = 1.0;
            layer.time = 0.0;
            layer.prev_time = 0.0;
            layer.just_started = true;
            layer.active = true;
            layer.fading_out = false;
            if layer.blend_in <= 1e-4 {
                layer.weight = 1.0;
            }
        } else {
            let mut l = MotionLayer::new(
                layer_name,
                clip_name,
                mask.unwrap_or_default(),
                mode.unwrap_or(LayerBlendMode::Override),
            );
            l.blend_in = clean_bi;
            l.blend_out = clean_bo;
            l.looping = looping;
            l.active = true;
            l.weight = if l.blend_in <= 1e-4 { 1.0 } else { 0.0 };
            self.runtime_layers.push(l);
        }
        Ok(())
    }

    pub fn stop_layer(&mut self, layer_name: &str) {
        self.ensure_runtime_init();
        if let Some(layer) = self
            .runtime_layers
            .iter_mut()
            .find(|l| l.name.eq_ignore_ascii_case(layer_name))
        {
            layer.fading_out = true;
            if layer.blend_out <= 1e-4 {
                layer.weight = 0.0;
                layer.active = false;
            }
        }
    }

    /// Deterministically scrub & evaluate `rig_comp` at exact timestamp `time` (headless CLI & Timeline UI).
    pub fn scrub_to(
        &mut self,
        clip_or_state: Option<&str>,
        time: f32,
        skel: &mut SkeletonComp,
        root_world: Mat4,
    ) -> Result<(), String> {
        self.ensure_runtime_init();
        skel.ensure_runtime_init(root_world);
        if let Some(target) = clip_or_state {
            let valid = self
                .state_machine
                .as_ref()
                .and_then(|sm| sm.find_state(target))
                .is_some()
                || self.find_clip(target).is_some();
            if !valid {
                return Err(format!("Animation clip or state '{target}' not found"));
            }
            self.current_state = target.to_string();
        }
        self.crossfade = None;
        let t = if time.is_finite() { time.max(0.0) } else { 0.0 };
        self.state_time = t;
        self.state_prev_time = t;
        self.just_started = false;
        self.evaluate_pose_into_skeleton(skel, root_world, 0.0);
        Ok(())
    }

    fn resolve_active_clip_meta_ref(&self) -> (Option<usize>, f32, bool) {
        if let Some(ref sm) = self.state_machine {
            if let Some(st) = sm.find_state(&self.current_state) {
                let idx = self
                    .clips
                    .iter()
                    .position(|c| c.name.eq_ignore_ascii_case(&st.clip_name));
                let looping = st
                    .looping
                    .unwrap_or_else(|| idx.map(|i| self.clips[i].looping).unwrap_or(true));
                return (idx, st.speed, looping);
            }
        }
        if let Some(idx) = self
            .clips
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(&self.current_state))
        {
            return (Some(idx), 1.0, self.clips[idx].looping);
        }
        if let Some(ref dc) = self.default_clip {
            if let Some(idx) = self
                .clips
                .iter()
                .position(|c| c.name.eq_ignore_ascii_case(dc))
            {
                return (Some(idx), 1.0, self.clips[idx].looping);
            }
        }
        if !self.clips.is_empty() {
            return (Some(0), 1.0, self.clips[0].looping);
        }
        (None, 1.0, true)
    }

    fn resolve_active_clip_meta(&self) -> (String, f32, bool) {
        if let Some(ref sm) = self.state_machine {
            if let Some(st) = sm.find_state(&self.current_state) {
                let looping = st
                    .looping
                    .unwrap_or_else(|| self.find_clip(&st.clip_name).map(|c| c.looping).unwrap_or(true));
                return (st.clip_name.clone(), st.speed, looping);
            }
        }
        if let Some(clip) = self.find_clip(&self.current_state) {
            return (clip.name.clone(), 1.0, clip.looping);
        }
        if let Some(ref dc) = self.default_clip {
            if let Some(clip) = self.find_clip(dc) {
                return (clip.name.clone(), 1.0, clip.looping);
            }
        }
        if let Some(clip) = self.clips.first() {
            return (clip.name.clone(), 1.0, clip.looping);
        }
        (String::new(), 1.0, true)
    }

    /// Advance animation clocks, evaluate state machine + crossfades + motion layers + IK + springs,
    /// and collect any `AnimNotifyEvent`s crossed during this tick.
    pub fn evaluate_tick(
        &mut self,
        skel: &mut SkeletonComp,
        root_world: Mat4,
        dt: f32,
    ) -> AnimTickOutput {
        self.ensure_runtime_init();
        skel.ensure_runtime_init(root_world);
        let mut out = AnimTickOutput::default();
        if !self.enabled || !dt.is_finite() || dt < 0.0 {
            return out;
        }

        let eff_dt = if self.playing {
            dt * sanitize_clamp(self.speed, 0.0, 10.0, 1.0)
        } else {
            0.0
        };

        // 1. Pre-step State Machine transition check (only while playing; triggers react on same frame!)
        if self.playing && eff_dt > 0.0 {
            let (clip_idx_pre, _, _) = self.resolve_active_clip_meta_ref();
            let dur_pre = clip_idx_pre
                .map(|i| sanitize_clamp(self.clips[i].duration, 1e-5, 3600.0, 1.0))
                .unwrap_or(1.0);
            let norm_t = (self.state_time / dur_pre).clamp(0.0, 1.0);
            self.try_apply_state_transition(norm_t);
        }

        // 2. Advance primary state time, collect AnimNotifies, and run post-step ExitTime transition check
        //    (Zero AnimClip cloning: borrow `self.clips[idx]` disjointly from scalar clock fields!)
        let (clip_idx, state_speed, looping) = self.resolve_active_clip_meta_ref();
        let mut post_exit_norm: Option<f32> = None;
        if let Some(idx) = clip_idx {
            let clip = &self.clips[idx];
            let dur = sanitize_clamp(clip.duration, 1e-5, 3600.0, 1.0);
            let step = eff_dt * sanitize_clamp(state_speed, 0.0, 10.0, 1.0);
            self.state_prev_time = self.state_time;
            let mut wrapped = false;
            if step > 0.0 {
                let next_t = self.state_time + step;
                if looping {
                    if next_t >= dur {
                        wrapped = true;
                        self.state_time = next_t.rem_euclid(dur);
                    } else {
                        self.state_time = next_t;
                    }
                } else {
                    self.state_time = next_t.min(dur);
                }
                let fired = clip.collect_notifies(
                    self.state_prev_time,
                    self.state_time,
                    wrapped,
                    self.just_started,
                );
                out.fired_notifies.extend(fired);
                self.just_started = false;

                post_exit_norm = Some(if wrapped {
                    1.0
                } else {
                    (self.state_time / dur).clamp(0.0, 1.0)
                });
            }
        }
        if let Some(post_norm) = post_exit_norm {
            self.try_apply_state_transition(post_norm);
        }

        // 3. Advance crossfade clock
        if let Some(mut xf) = self.crossfade.take() {
            xf.elapsed += eff_dt;
            let xf_dur = sanitize_clamp(xf.duration, 0.01, 5.0, 0.1);
            if let Some(from_clip) = self.find_clip(&xf.from_clip) {
                let fd = sanitize_clamp(from_clip.duration, 1e-5, 3600.0, 1.0);
                let nxt = xf.from_time + eff_dt * sanitize_clamp(xf.from_speed, 0.0, 10.0, 1.0);
                xf.from_time = if xf.from_looping {
                    nxt.rem_euclid(fd)
                } else {
                    nxt.min(fd)
                };
            }
            if xf.elapsed < xf_dur {
                self.crossfade = Some(xf);
            }
        }

        // 4. Advance runtime MotionLayers & collect layer AnimNotifies (zero clip cloning!)
        {
            let Self {
                clips,
                runtime_layers,
                ..
            } = self;
            for layer in runtime_layers.iter_mut() {
                if !layer.active {
                    continue;
                }
                let Some(clip) = clips
                    .iter()
                    .find(|c| c.name.eq_ignore_ascii_case(&layer.clip_name))
                else {
                    layer.active = false;
                    continue;
                };
                let dur = sanitize_clamp(clip.duration, 1e-5, 3600.0, 1.0);
                let step = eff_dt * sanitize_clamp(layer.speed, 0.0, 10.0, 1.0);
                let target_w = sanitize_clamp(layer.target_weight, 0.0, 1.0, 1.0);
                let eff_bi = sanitize_clamp(layer.blend_in, 0.0, dur * 0.5, 0.0);
                let max_bo = (dur - eff_bi).max(0.0) * 0.9;
                let eff_bo = sanitize_clamp(layer.blend_out, 0.0, max_bo, 0.0);
                let fade_start = (dur - eff_bo).max(eff_bi);

                layer.prev_time = layer.time;
                let mut wrapped = false;
                if step > 0.0 {
                    let next_t = layer.time + step;
                    if layer.looping {
                        if next_t >= dur {
                            wrapped = true;
                            layer.time = next_t.rem_euclid(dur);
                        } else {
                            layer.time = next_t;
                        }
                    } else {
                        layer.time = next_t.min(dur);
                    }
                    let fired = clip.collect_notifies(
                        layer.prev_time,
                        layer.time,
                        wrapped,
                        layer.just_started,
                    );
                    out.fired_notifies.extend(fired);
                    layer.just_started = false;
                }

                // Update weight envelope: blend in first, then handle auto-stop / fade-out
                let mut newly_fading = false;
                if !layer.fading_out {
                    if eff_bi <= 1e-4 {
                        layer.weight = target_w;
                    } else {
                        layer.weight = (layer.weight + eff_dt / eff_bi).min(target_w);
                    }
                    if !layer.looping && layer.auto_stop && step > 0.0 {
                        if eff_bo <= 1e-4 {
                            // Keep terminal t == dur pose alive for 1 frame; deactivate on the next tick.
                            if layer.prev_time >= dur - 1e-5 {
                                layer.weight = 0.0;
                                layer.active = false;
                                continue;
                            }
                        } else if layer.time >= fade_start {
                            layer.fading_out = true;
                            newly_fading = true;
                        }
                    }
                }

                if layer.fading_out {
                    let fade_denom = sanitize_clamp(layer.blend_out, 0.0, 60.0, 0.0);
                    let denom = if newly_fading {
                        eff_bo
                    } else if fade_denom > 1e-4 {
                        fade_denom
                    } else {
                        0.0
                    };
                    if denom <= 1e-4 {
                        layer.weight = 0.0;
                        layer.active = false;
                    } else {
                        let fade_dt = if newly_fading {
                            (layer.time - fade_start.max(layer.prev_time)).clamp(0.0, eff_dt)
                        } else {
                            eff_dt
                        };
                        layer.weight = (layer.weight - fade_dt / denom).max(0.0);
                        if layer.weight <= 1e-4 {
                            layer.weight = 0.0;
                            layer.active = false;
                        }
                    }
                }
            }
        }

        // 5. Advance Squash & Stretch FX (paused when player is paused)
        if self.playing && dt > 0.0 {
            if let Some(ref mut sq) = self.squash {
                sq.elapsed += dt;
                if sq.is_finished() {
                    self.squash = None;
                }
            }
        }

        // 6. Sample, blend, solve IK/Aim/Springs, and write matrices onto `SkeletonComp`
        let spring_dt = if self.playing { dt } else { 0.0 };
        self.evaluate_pose_into_skeleton(skel, root_world, spring_dt);
        out
    }

    fn try_apply_state_transition(&mut self, norm_t: f32) {
        let Some(ref sm) = self.state_machine else {
            return;
        };
        let Some(tr) = sm.pick_transition(&self.current_state, &self.params, norm_t) else {
            return;
        };
        let to_state = tr.to_state.clone();
        let xf_dur = tr.crossfade_duration;
        let consumed_triggers: Vec<String> = tr
            .conditions
            .iter()
            .filter_map(|c| match c {
                crate::machine::TransitionCondition::Trigger { param } => Some(param.clone()),
                _ => None,
            })
            .collect();
        if self.transition_to_state(&to_state, xf_dur).is_ok() {
            for trig in consumed_triggers {
                self.params.insert(trig, AnimParamValue::Trigger(false));
            }
        }
    }

    fn evaluate_pose_into_skeleton(&self, skel: &mut SkeletonComp, root_world: Mat4, dt: f32) {
        let SkeletonComp {
            rig,
            ik_targets,
            aim_constraints,
            inv_bind_poses,
            spring_states,
            local_poses,
            world_bones,
            skin_matrices,
            cached_topo_order,
            model_scratch,
            ..
        } = skel;
        if cached_topo_order.len() != rig.bones.len() {
            rig.topological_order_into(cached_topo_order);
        }

        let (clip_idx, _, state_looping) = self.resolve_active_clip_meta_ref();
        if let Some(idx) = clip_idx {
            self.clips[idx].sample_pose_with_looping_into(
                rig,
                self.state_time,
                self.quantize_fps,
                self.smooth_root_motion,
                state_looping,
                local_poses,
            );
        } else {
            rig.rest_poses_into(local_poses);
        }

        // Crossfade blend from previous state
        if let Some(ref xf) = self.crossfade {
            if let Some(from_clip) = self.find_clip(&xf.from_clip) {
                let from_poses = from_clip.sample_pose_with_looping(
                    rig,
                    xf.from_time,
                    self.quantize_fps,
                    self.smooth_root_motion,
                    xf.from_looping,
                );
                let alpha = xf.alpha();
                for (dst, src) in local_poses.iter_mut().zip(from_poses.iter()) {
                    *dst = src.lerp(*dst, alpha);
                }
            }
        }

        // Stack active MotionLayers (Masked Override / Additive)
        for layer in &self.runtime_layers {
            if !layer.active || layer.weight <= 1e-4 {
                continue;
            }
            let Some(clip) = self.find_clip(&layer.clip_name) else {
                continue;
            };
            let ov = clip.sample_pose_with_looping(
                rig,
                layer.time,
                self.quantize_fps,
                self.smooth_root_motion,
                layer.looping,
            );
            let mask = layer.mask.resolve(rig);
            *local_poses = blend_poses(local_poses, &ov, rig, &mask, layer.blend_mode, layer.weight);
        }

        // Apply volume-preserving Squash & Stretch on root bone
        if let Some(ref sq) = self.squash {
            if let Some(root_pose) = local_poses.first_mut() {
                root_pose.scale *= sq.sample_scale();
            }
        }

        // Solve Two-Bone IK & Aim constraints in world space (reusing cached topo order + model_scratch)
        for ik in ik_targets.iter() {
            solve_two_bone_ik_with_scratch(
                rig,
                local_poses,
                root_world,
                ik,
                cached_topo_order,
                model_scratch,
            );
        }
        for aim in aim_constraints.iter() {
            solve_aim_constraint_with_scratch(
                rig,
                local_poses,
                root_world,
                aim,
                cached_topo_order,
                model_scratch,
            );
        }

        // Step second-order SpringBones (capes, plumes, tails) in O(N) reusing scratch buffers
        if dt > 0.0 {
            step_spring_bones_with_scratch(
                rig,
                local_poses,
                spring_states,
                root_world,
                dt,
                cached_topo_order,
                model_scratch,
            );
        }

        // Finalize world & GPU skinning matrices in-place (zero Vec reallocations!)
        rig.compute_world_and_skin_matrices_with_order_into(
            local_poses,
            inv_bind_poses,
            root_world,
            cached_topo_order,
            model_scratch,
            world_bones,
            skin_matrices,
        );
    }

    pub fn inspect_snapshot(&self, skel: Option<&SkeletonComp>) -> AnimInspectSnapshot {
        if !self.runtime_initialized {
            let mut tmp = self.clone();
            tmp.ensure_runtime_init();
            return tmp.inspect_snapshot(skel);
        }
        let (clip_name, _, _) = self.resolve_active_clip_meta();
        let clip_duration = self
            .find_clip(&clip_name)
            .map(|c| c.duration)
            .unwrap_or(0.0);
        let active_layers = self
            .runtime_layers
            .iter()
            .filter(|l| l.active && l.weight > 1e-4)
            .map(|l| LayerSnapshot {
                name: l.name.clone(),
                clip_name: l.clip_name.clone(),
                weight: l.weight,
                time: l.time,
                blend_mode: l.blend_mode,
            })
            .collect();
        AnimInspectSnapshot {
            enabled: self.enabled,
            playing: self.playing,
            speed: self.speed,
            quantize_fps: self.quantize_fps,
            smooth_root_motion: self.smooth_root_motion,
            current_state: self.current_state.clone(),
            current_clip: clip_name,
            state_time: self.state_time,
            clip_duration,
            crossfading_from: self.crossfade.as_ref().map(|x| x.from_clip.clone()),
            crossfade_alpha: self.crossfade.as_ref().map(|x| x.alpha()).unwrap_or(1.0),
            params: self.params.clone(),
            active_layers,
            available_clips: self.clips.iter().map(|c| c.name.clone()).collect(),
            available_states: self
                .state_machine
                .as_ref()
                .map(|sm| sm.states.iter().map(|s| s.name.clone()).collect())
                .unwrap_or_default(),
            bone_count: skel.map(|s| s.rig.bones.len()).unwrap_or(0),
            socket_names: skel
                .map(|s| s.rig.sockets.iter().map(|k| k.name.clone()).collect())
                .unwrap_or_default(),
            skinned: skel.map(|s| s.skinned).unwrap_or(false),
        }
    }
}

/// Evaluate a single clip cleanly for an entity without mutating a `SkeletonComp` (utility for tests).
pub fn sample_clip_world_bones(
    rig: &SkeletonRig,
    clip: &AnimClip,
    time: f32,
    quantize_fps: Option<f32>,
    root_world: Mat4,
) -> Vec<glam::Mat4> {
    let poses = clip.sample_pose(rig, time, quantize_fps, true);
    let (_, inv_bind) = rig.compute_bind_and_inverse_bind();
    let (world, _) = rig.compute_world_and_skin_matrices(&poses, &inv_bind, root_world);
    world
}
