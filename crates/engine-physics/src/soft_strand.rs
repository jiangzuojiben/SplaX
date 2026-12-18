//! High-Speed Verlet/XPBD Soft Strand Solver (`SoftStrandRuntime`).
//!
//! Drives wind-whipped silk ribbons (Wind Carriers), flexible grass blades that part around
//! characters and writhe in thermal flame updrafts, and hanging cords at `< 0.15 ms` per tick!

use crate::types::{PhysicsDebugStrand, SoftStrandComp, SoftStrandKind};
use engine_ecs::components::EntityId;
use glam::{Quat, Vec3};
use std::collections::HashMap;

/// Live Verlet chain state for a single `SoftStrandComp` entity.
#[derive(Clone, Debug)]
pub struct StrandInstance {
    pub entity_id: EntityId,
    pub config: SoftStrandComp,
    pub root_pos: Vec3,
    pub rest_dir: Vec3,
    pub nodes: Vec<Vec3>,
    pub prev_nodes: Vec<Vec3>,
    pub phase_seed: f32,
}

/// Output tilt/sway computed for a strand entity (plus full polyline for multi-segment visuals).
#[derive(Clone, Debug)]
pub struct StrandTransformUpdate {
    pub entity_id: EntityId,
    pub root_pos: Vec3,
    pub tip_dir: Vec3,
    pub sway_quat: Quat,
    pub nodes: Vec<Vec3>,
}

/// Manages all live Verlet/XPBD strands during Play mode.
#[derive(Clone, Debug, Default)]
pub struct SoftStrandRuntime {
    pub strands: HashMap<EntityId, StrandInstance>,
    pub sim_time: f32,
}

impl SoftStrandRuntime {
    pub fn clear(&mut self) {
        self.strands.clear();
        self.sim_time = 0.0;
    }

    pub fn register_strand(
        &mut self,
        entity_id: EntityId,
        mut config: SoftStrandComp,
        root_pos: Vec3,
        rest_dir: Vec3,
    ) {
        config.sanitize();
        let dir = if rest_dir.length_squared() > 1e-4 {
            rest_dir.normalize()
        } else {
            match config.kind {
                SoftStrandKind::FlexibleGrass => Vec3::Y,
                SoftStrandKind::HangingChain => Vec3::NEG_Y,
                SoftStrandKind::SilkRibbon | SoftStrandKind::FlagStrip => Vec3::X,
            }
        };
        let n = (config.segments as usize).clamp(2, 16) + 1;
        let mut nodes = Vec::with_capacity(n);
        for i in 0..n {
            nodes.push(root_pos + dir * (i as f32 * config.segment_length));
        }
        let phase_seed =
            ((entity_id.0.wrapping_mul(2654435761) & 0xFFFF) as f32 / 65535.0) * std::f32::consts::TAU;
        self.strands.insert(
            entity_id,
            StrandInstance {
                entity_id,
                config,
                root_pos,
                rest_dir: dir,
                prev_nodes: nodes.clone(),
                nodes,
                phase_seed,
            },
        );
    }

    /// Step all Verlet soft strands against live 3D Wind, gravity, burning heat, and KCC pushers.
    pub fn step<W, B>(
        &mut self,
        dt: f32,
        gravity: Vec3,
        kcc_capsules: &[(EntityId, Vec3, Vec3, f32, f32)],
        mut wind_sampler: W,
        mut is_burning: B,
    ) -> Vec<StrandTransformUpdate>
    where
        W: FnMut(Vec3) -> Vec3,
        B: FnMut(EntityId) -> bool,
    {
        if self.strands.is_empty() || dt <= 0.0 {
            return Vec::new();
        }
        let dt_c = dt.clamp(1.0 / 240.0, 0.033);
        let dt2 = dt_c * dt_c;
        self.sim_time += dt_c;
        let t = self.sim_time;

        let mut updates = Vec::with_capacity(self.strands.len());

        for inst in self.strands.values_mut() {
            if !inst.config.enabled || inst.nodes.len() < 2 {
                continue;
            }
            let n = inst.nodes.len();
            let seg_len = inst.config.segment_length;
            let damp = (1.0 - inst.config.damping.clamp(0.01, 0.95) * dt_c * 8.0).clamp(0.65, 0.995);
            let burning = is_burning(inst.entity_id);
            let kind = inst.config.kind;
            let rest_dir = inst.rest_dir;
            let root = inst.root_pos;

            // 1. Verlet integration with live 3D Wind + curl flutter + thermal updrafts
            for i in 1..n {
                let p = inst.nodes[i];
                let vel = (p - inst.prev_nodes[i]) * damp;
                inst.prev_nodes[i] = p;

                let wind = wind_sampler(p);
                let wind_spd = wind.length();
                let frac = i as f32 / (n - 1) as f32;

                // Fluttering traveling wave orthogonal to wind (makes silk ribbons look genuinely alive!)
                let perp = wind.cross(Vec3::Y).normalize_or_zero();
                let perp = if perp.length_squared() < 1e-4 { Vec3::Z } else { perp };
                let wave_phase = t * (5.5 + wind_spd * 1.4) - frac * 5.2 + inst.phase_seed;
                let flutter = (perp * wave_phase.sin() + Vec3::Y * (wave_phase * 1.37).cos() * 0.45)
                    * ((0.6 + wind_spd * 0.42) * inst.config.wind_sensitivity * frac);

                let mut acc = gravity * inst.config.gravity_scale
                    + wind * (inst.config.wind_sensitivity * (1.2 + 0.8 * frac))
                    + flutter * 3.2;

                // Stiff spring restoration toward upright/rest posture for flexible grass stalks
                if kind == SoftStrandKind::FlexibleGrass {
                    let target = root + rest_dir * (i as f32 * seg_len);
                    acc += (target - p) * (inst.config.stiffness * 38.0);
                } else if kind == SoftStrandKind::SilkRibbon || kind == SoftStrandKind::FlagStrip {
                    // Subtle aerodynamic lift so ribbons float gracefully in breeze
                    acc.y += (wind_spd * 0.48 * inst.config.wind_sensitivity).min(11.0);
                }

                // Burning grass & embers shudder upward under flame convection!
                if burning && inst.config.thermal_flutter > 0.0 {
                    let heat_w = (t * 14.5 + i as f32 * 2.1 + inst.phase_seed).sin();
                    let heat_c = (t * 11.2 + i as f32 * 1.7 + inst.phase_seed).cos();
                    acc += Vec3::new(heat_w * 4.5, 9.5 + heat_c.abs() * 5.0, heat_c * 4.5)
                        * inst.config.thermal_flutter
                        * frac;
                }

                inst.nodes[i] = p + vel + acc * dt2;
            }

            // 2. XPBD distance constraints + KCC character capsule parting (4 fast iterations)
            let push_r = inst.config.player_push_radius;
            for _ in 0..4 {
                if inst.config.pin_root {
                    inst.nodes[0] = root;
                }
                for i in 0..(n - 1) {
                    let a = inst.nodes[i];
                    let b = inst.nodes[i + 1];
                    let delta = b - a;
                    let dist = delta.length();
                    if dist > 1e-5 {
                        let diff = (dist - seg_len) / dist;
                        if i == 0 && inst.config.pin_root {
                            inst.nodes[i + 1] -= delta * diff;
                        } else {
                            let corr = delta * (diff * 0.5);
                            inst.nodes[i] += corr;
                            inst.nodes[i + 1] -= corr;
                        }
                    }
                }
                // Character capsule brush-through separation
                if push_r > 0.05 {
                    for &(_, cpos, cvel, cr, ch) in kcc_capsules {
                        let c_mid = cpos + Vec3::new(0.0, (ch * 0.42).max(0.25), 0.0);
                        let min_d = cr + push_r * 0.55;
                        for node in inst.nodes.iter_mut().skip(1) {
                            let d = *node - c_mid;
                            let flat = Vec3::new(d.x, d.y * 0.5, d.z);
                            let dist = flat.length();
                            if dist < min_d && dist > 1e-4 {
                                let push_dir = flat / dist;
                                *node += push_dir * (min_d - dist) * 0.72 + cvel * (dt_c * 0.15);
                            }
                        }
                    }
                }
                // Floor clamp for grass/ribbons
                for node in inst.nodes.iter_mut().skip(1) {
                    if node.y < root.y - seg_len * (n as f32) {
                        node.y = root.y - seg_len * (n as f32);
                    }
                    if kind == SoftStrandKind::FlexibleGrass && node.y < root.y + 0.04 {
                        node.y = root.y + 0.04;
                    }
                }
            }

            let tip_vec = (*inst.nodes.last().unwrap() - root).normalize_or_zero();
            let tip_dir = if tip_vec.length_squared() > 1e-4 {
                tip_vec
            } else {
                rest_dir
            };
            let sway_quat = Quat::from_rotation_arc(rest_dir, tip_dir);
            updates.push(StrandTransformUpdate {
                entity_id: inst.entity_id,
                root_pos: root,
                tip_dir,
                sway_quat,
                nodes: inst.nodes.clone(),
            });
        }

        updates
    }

    pub fn debug_strands(&self) -> Vec<PhysicsDebugStrand> {
        self.strands
            .values()
            .map(|s| PhysicsDebugStrand {
                entity_id: s.entity_id,
                kind: s.config.kind,
                nodes: s.nodes.iter().map(|p| p.to_array()).collect(),
            })
            .collect()
    }
}
