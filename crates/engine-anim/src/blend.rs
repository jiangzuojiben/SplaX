use crate::skeleton::{BonePose, SkeletonRig, sanitize_quat};
use glam::{Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

/// Bone mask restricting a `MotionLayer` to a subset of the skeleton (e.g. upper body / right arm).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoneMask {
    /// Included bone names; empty means ALL bones in the skeleton.
    #[serde(default)]
    pub bones: Vec<String>,
    /// When true, including a bone automatically includes all of its descendant bones.
    #[serde(default = "default_true")]
    pub include_descendants: bool,
}

impl BoneMask {
    pub fn full_body() -> Self {
        Self {
            bones: Vec::new(),
            include_descendants: true,
        }
    }

    pub fn from_roots(roots: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            bones: roots.into_iter().map(Into::into).collect(),
            include_descendants: true,
        }
    }

    /// Resolve mask into a per-bone boolean slice matching `rig.bones.len()`.
    pub fn resolve(&self, rig: &SkeletonRig) -> Vec<bool> {
        let n = rig.bones.len();
        if self.bones.is_empty() {
            return vec![true; n];
        }
        let mut mask = vec![false; n];
        for name in &self.bones {
            if let Some(idx) = rig.bone_index(name) {
                mask[idx] = true;
            }
        }
        if self.include_descendants {
            for idx in rig.topological_order() {
                if !mask[idx] {
                    if let Some(p) = rig.bones[idx].parent {
                        if p < n && mask[p] {
                            mask[idx] = true;
                        }
                    }
                }
            }
        }
        mask
    }
}

/// Blending mode for a `MotionLayer` stacked above the base locomotion state machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LayerBlendMode {
    /// Replaces masked bones via shortest-path TRS interpolation (`base.lerp(overlay, weight)`).
    #[default]
    Override,
    /// Applies delta from rest pose (`overlay - rest`) additively on top of `base` (hit flinch, recoil, breathing).
    Additive,
}

/// Layered motion override or additive track (aligned with Ink Studio `K.anim.motionLayers`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MotionLayer {
    pub name: String,
    pub clip_name: String,
    #[serde(default)]
    pub mask: BoneMask,
    #[serde(default)]
    pub blend_mode: LayerBlendMode,
    #[serde(default = "default_one")]
    pub target_weight: f32,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default)]
    pub looping: bool,
    /// Fade-in duration (seconds).
    #[serde(default)]
    pub blend_in: f32,
    /// Fade-out duration (seconds) triggered before non-looping clip end or on manual stop.
    #[serde(default)]
    pub blend_out: f32,
    /// When true, layer deactivates cleanly once a non-looping clip finishes and fades out.
    #[serde(default = "default_true")]
    pub auto_stop: bool,

    // ── Transient runtime playback fields ──
    #[serde(skip)]
    #[schemars(skip)]
    pub weight: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub time: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub prev_time: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub just_started: bool,
    #[serde(skip)]
    #[schemars(skip)]
    pub active: bool,
    #[serde(skip)]
    #[schemars(skip)]
    pub fading_out: bool,
}

impl MotionLayer {
    pub fn new(
        name: impl Into<String>,
        clip_name: impl Into<String>,
        mask: BoneMask,
        blend_mode: LayerBlendMode,
    ) -> Self {
        Self {
            name: name.into(),
            clip_name: clip_name.into(),
            mask,
            blend_mode,
            target_weight: 1.0,
            speed: 1.0,
            looping: false,
            blend_in: 0.08,
            blend_out: 0.12,
            auto_stop: true,
            weight: 0.0,
            time: 0.0,
            prev_time: 0.0,
            just_started: true,
            active: false,
            fading_out: false,
        }
    }
}

/// Blend an overlay pose array onto `base` according to `mask`, `mode`, and `weight`.
pub fn blend_poses(
    base: &[BonePose],
    overlay: &[BonePose],
    rig: &SkeletonRig,
    mask: &[bool],
    mode: LayerBlendMode,
    weight: f32,
) -> Vec<BonePose> {
    let w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut out = base.to_vec();
    if w <= 1e-5 {
        return out;
    }
    let rest = rig.rest_poses();
    let n = out.len().min(overlay.len()).min(mask.len()).min(rest.len());
    for i in 0..n {
        if !mask[i] {
            continue;
        }
        match mode {
            LayerBlendMode::Override => {
                out[i] = out[i].lerp(overlay[i], w);
            }
            LayerBlendMode::Additive => {
                let r = rest[i];
                let d_pos = (overlay[i].pos - r.pos) * w;
                let mut d_rot = sanitize_quat(overlay[i].rot * r.rot.inverse());
                if d_rot.w < 0.0 {
                    d_rot = -d_rot;
                }
                let scaled_rot = sanitize_quat(Quat::IDENTITY.slerp(d_rot, w));
                let ratio_axis = |o: f32, rv: f32| -> f32 {
                    if rv.abs() > 1e-4 && o.is_finite() && rv.is_finite() {
                        o / rv
                    } else {
                        1.0
                    }
                };
                let ratio = Vec3::new(
                    ratio_axis(overlay[i].scale.x, r.scale.x),
                    ratio_axis(overlay[i].scale.y, r.scale.y),
                    ratio_axis(overlay[i].scale.z, r.scale.z),
                );
                let scaled_s = Vec3::ONE.lerp(ratio, w);
                out[i] = BonePose {
                    pos: out[i].pos + d_pos,
                    rot: sanitize_quat(scaled_rot * out[i].rot),
                    scale: out[i].scale * scaled_s,
                };
            }
        }
    }
    out
}
