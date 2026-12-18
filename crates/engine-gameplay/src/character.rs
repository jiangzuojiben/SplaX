//! Kinematic Character Controller (ECS Component #27: `CharacterControllerComp`).
//!
//! Pure-Rust, mesh-free KCC designed for Ink Studio / SplaX 3D Pixel-Art games:
//! - Vertical capsule (`foot_pos` at `local y = 0`) colliding uniformly against `TerrainComp`,
//!   `ProceduralSdfComp` / `CsgGroupComp`, and `DestructibleVoxelComp` (dynamic bridge collapses!).
//! - Collide-and-Slide (up to 4 iterations), automatic Step-Up (`step_height`), slope limiting
//!   (`max_slope_deg`), downhill ground snapping (`ground_snap_dist`), Coyote Time, Jump Buffer,
//!   variable jump release cut, smooth yaw turning, GAS `MoveSpeed`/`Stun`/`Rooted`/`Frozen`
//!   gating, chemistry hazard slowdown / ice friction, and `AnimPlayerComp` parameter outputs.

use crate::collision::{GameplayCollisionWorld, safe_f32};
use glam::{Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const KCC_VOID_FLOOR_Y: f32 = -50.0;
const MAX_SLIDE_ITERS: usize = 4;

fn default_true() -> bool {
    true
}
fn default_radius() -> f32 {
    0.32
}
fn default_height() -> f32 {
    1.35
}
fn default_move_speed() -> f32 {
    4.2
}
fn default_sprint_mult() -> f32 {
    1.55
}
fn default_accel() -> f32 {
    28.0
}
fn default_air_control() -> f32 {
    0.35
}
fn default_gravity() -> f32 {
    22.0
}
fn default_jump_speed() -> f32 {
    7.8
}
fn default_max_slope_deg() -> f32 {
    48.0
}
fn default_step_height() -> f32 {
    0.38
}
fn default_ground_snap() -> f32 {
    0.25
}
fn default_coyote() -> f32 {
    0.12
}
fn default_jump_buf() -> f32 {
    0.12
}
fn default_turn_speed() -> f32 {
    540.0
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CharacterControlMode {
    #[default]
    PlayerInput,
    NavAgent,
    ScriptOnly,
}

impl CharacterControlMode {
    pub const ALL: [Self; 3] = [Self::PlayerInput, Self::NavAgent, Self::ScriptOnly];

    pub fn label(self) -> &'static str {
        match self {
            Self::PlayerInput => "PlayerInput (WASD/Space)",
            Self::NavAgent => "NavAgent (AI Pathing)",
            Self::ScriptOnly => "ScriptOnly (Luau)",
        }
    }
}

/// Transient Play-mode simulation state for `CharacterControllerComp` (never persisted to Edit world).
#[derive(Clone, Debug)]
pub struct CharacterRuntimeState {
    pub velocity: [f32; 3],
    pub grounded: bool,
    pub ground_normal: [f32; 3],
    pub ground_entity: Option<u64>,
    pub coyote_timer: f32,
    pub jump_buffer_timer: f32,
    /// Optional 1-tick wish movement queued by Luau (`ctx:char_move`) or CLI (`splax char move`).
    pub scripted_wish_xz: [f32; 2],
    pub scripted_jump: bool,
    pub scripted_sprint: bool,
    /// Keeps programmatic jumps at full height while ascending (`vel.y > 0`) without short-hop trim.
    pub scripted_jump_rising: bool,
    pub step_count: u64,
    /// Live 3C Metrics tracking (takeoff origin, current air apex, last measured jump height/distance/airtime, peak speed).
    pub air_tracking_active: bool,
    pub air_start_pos: [f32; 3],
    pub air_peak_y: f32,
    pub cur_air_time: f32,
    pub last_jump_height: f32,
    pub last_jump_distance: f32,
    pub last_air_time: f32,
    pub peak_horizontal_speed: f32,
}

impl Default for CharacterRuntimeState {
    fn default() -> Self {
        Self {
            velocity: [0.0; 3],
            grounded: false,
            ground_normal: [0.0, 1.0, 0.0],
            ground_entity: None,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            scripted_wish_xz: [0.0; 2],
            scripted_jump: false,
            scripted_sprint: false,
            scripted_jump_rising: false,
            step_count: 0,
            air_tracking_active: false,
            air_start_pos: [0.0; 3],
            air_peak_y: 0.0,
            cur_air_time: 0.0,
            last_jump_height: 0.0,
            last_jump_distance: 0.0,
            last_air_time: 0.0,
            peak_horizontal_speed: 0.0,
        }
    }
}

/// Read-only diagnostics snapshot for Inspector / CLI / Luau (`ctx.char.state`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct CharacterInspectSnapshot {
    pub velocity: [f32; 3],
    pub horizontal_speed: f32,
    pub grounded: bool,
    pub ground_normal: [f32; 3],
    pub ground_entity: Option<u64>,
    pub coyote_timer: f32,
    pub jump_buffer_timer: f32,
    #[serde(default)]
    pub last_jump_height: f32,
    #[serde(default)]
    pub last_jump_distance: f32,
    #[serde(default)]
    pub last_air_time: f32,
    #[serde(default)]
    pub peak_horizontal_speed: f32,
}

/// ECS Component #27: Standard Kinematic Character Controller (KCC).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CharacterControllerComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub control_mode: CharacterControlMode,
    #[serde(default = "default_radius")]
    pub radius: f32,
    #[serde(default = "default_height")]
    pub height: f32,
    #[serde(default = "default_move_speed")]
    pub move_speed: f32,
    #[serde(default = "default_sprint_mult")]
    pub sprint_multiplier: f32,
    #[serde(default = "default_accel")]
    pub acceleration: f32,
    #[serde(default = "default_air_control")]
    pub air_control: f32,
    #[serde(default = "default_gravity")]
    pub gravity: f32,
    #[serde(default = "default_jump_speed")]
    pub jump_speed: f32,
    #[serde(default = "default_max_slope_deg")]
    pub max_slope_deg: f32,
    #[serde(default = "default_step_height")]
    pub step_height: f32,
    #[serde(default = "default_ground_snap")]
    pub ground_snap_dist: f32,
    #[serde(default = "default_coyote")]
    pub coyote_time: f32,
    #[serde(default = "default_jump_buf")]
    pub jump_buffer_time: f32,
    #[serde(default = "default_turn_speed")]
    pub turn_speed_deg: f32,
    #[serde(default = "default_true")]
    pub auto_drive_anim: bool,
    #[serde(default = "default_true")]
    pub interact_chemistry: bool,
    #[serde(default = "default_true")]
    pub emit_terrain_trails: bool,
    #[serde(skip)]
    pub runtime: CharacterRuntimeState,
}

impl Default for CharacterControllerComp {
    fn default() -> Self {
        Self {
            enabled: true,
            control_mode: CharacterControlMode::PlayerInput,
            radius: default_radius(),
            height: default_height(),
            move_speed: default_move_speed(),
            sprint_multiplier: default_sprint_mult(),
            acceleration: default_accel(),
            air_control: default_air_control(),
            gravity: default_gravity(),
            jump_speed: default_jump_speed(),
            max_slope_deg: default_max_slope_deg(),
            step_height: default_step_height(),
            ground_snap_dist: default_ground_snap(),
            coyote_time: default_coyote(),
            jump_buffer_time: default_jump_buf(),
            turn_speed_deg: default_turn_speed(),
            auto_drive_anim: true,
            interact_chemistry: true,
            emit_terrain_trails: true,
            runtime: CharacterRuntimeState::default(),
        }
    }
}

impl CharacterControllerComp {
    pub fn sanitize(&mut self) {
        self.radius = safe_f32(self.radius, default_radius()).clamp(0.08, 3.0);
        self.height = safe_f32(self.height, default_height()).clamp(self.radius * 2.0 + 0.05, 8.0);
        self.move_speed = safe_f32(self.move_speed, default_move_speed()).clamp(0.0, 40.0);
        self.sprint_multiplier =
            safe_f32(self.sprint_multiplier, default_sprint_mult()).clamp(1.0, 4.0);
        self.acceleration = safe_f32(self.acceleration, default_accel()).clamp(1.0, 200.0);
        self.air_control = safe_f32(self.air_control, default_air_control()).clamp(0.0, 1.0);
        self.gravity = safe_f32(self.gravity, default_gravity()).clamp(0.0, 120.0);
        self.jump_speed = safe_f32(self.jump_speed, default_jump_speed()).clamp(0.0, 40.0);
        self.max_slope_deg = safe_f32(self.max_slope_deg, default_max_slope_deg()).clamp(5.0, 80.0);
        self.step_height = safe_f32(self.step_height, default_step_height()).clamp(0.0, 1.5);
        self.ground_snap_dist =
            safe_f32(self.ground_snap_dist, default_ground_snap()).clamp(0.0, 1.5);
        self.coyote_time = safe_f32(self.coyote_time, default_coyote()).clamp(0.0, 1.0);
        self.jump_buffer_time =
            safe_f32(self.jump_buffer_time, default_jump_buf()).clamp(0.0, 1.0);
        self.turn_speed_deg = safe_f32(self.turn_speed_deg, default_turn_speed()).clamp(0.0, 3600.0);
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = CharacterRuntimeState::default();
    }

    pub fn reset_metrics(&mut self) {
        self.runtime.air_tracking_active = false;
        self.runtime.last_jump_height = 0.0;
        self.runtime.last_jump_distance = 0.0;
        self.runtime.last_air_time = 0.0;
        self.runtime.cur_air_time = 0.0;
        self.runtime.peak_horizontal_speed = 0.0;
    }

    pub fn inspect_snapshot(&self) -> CharacterInspectSnapshot {
        let v = self.runtime.velocity;
        CharacterInspectSnapshot {
            velocity: v,
            horizontal_speed: v[0].hypot(v[2]),
            grounded: self.runtime.grounded,
            ground_normal: self.runtime.ground_normal,
            ground_entity: self.runtime.ground_entity,
            coyote_timer: self.runtime.coyote_timer,
            jump_buffer_timer: self.runtime.jump_buffer_timer,
            last_jump_height: self.runtime.last_jump_height,
            last_jump_distance: self.runtime.last_jump_distance,
            last_air_time: self.runtime.last_air_time,
            peak_horizontal_speed: self.runtime.peak_horizontal_speed,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CharacterStepInput {
    pub dt: f32,
    pub wish_move_xz: [f32; 2],
    pub jump_pressed: bool,
    pub jump_held: bool,
    pub sprint: bool,
    /// GAS `MoveSpeed` multiplier (1.0 = baseline).
    pub gas_speed_mult: f32,
    /// True if GAS holds `State.Debuff.Stun` or `State.Movement.Rooted`.
    pub gas_movement_blocked: bool,
    /// True if GAS holds `State.Debuff.Frozen`.
    pub gas_frozen: bool,
    /// Root entity ID to exclude from collision queries (prevents self/child collision).
    pub ignore_entity_id: Option<u64>,
}

impl Default for CharacterStepInput {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            wish_move_xz: [0.0; 2],
            jump_pressed: false,
            jump_held: false,
            sprint: false,
            gas_speed_mult: 1.0,
            gas_movement_blocked: false,
            gas_frozen: false,
            ignore_entity_id: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CharacterStepOutput {
    pub new_pos: [f32; 3],
    pub new_yaw_deg: Option<f32>,
    pub grounded: bool,
    pub landed_this_tick: bool,
    pub jumped_this_tick: bool,
    pub horizontal_speed: f32,
    pub vertical_speed: f32,
    pub ground_entity: Option<u64>,
    pub emit_trail_xz: Option<[f32; 2]>,
}

/// Advance one `CharacterControllerComp` by `dt` seconds against the 3-source collision world.
pub fn step_character_controller(
    comp: &mut CharacterControllerComp,
    current_pos: [f32; 3],
    current_yaw_deg: f32,
    world: &GameplayCollisionWorld,
    input: &CharacterStepInput,
) -> CharacterStepOutput {
    comp.sanitize();
    let dt = if input.dt.is_finite() && input.dt > 0.0 {
        input.dt.clamp(1e-4, 0.1)
    } else {
        1.0 / 60.0
    };
    let start_pos = Vec3::new(
        safe_f32(current_pos[0], 0.0),
        safe_f32(current_pos[1], 0.0),
        safe_f32(current_pos[2], 0.0),
    );
    let mut pos = start_pos;
    let cur_yaw = safe_f32(current_yaw_deg, 0.0);

    if !comp.enabled {
        return CharacterStepOutput {
            new_pos: pos.to_array(),
            new_yaw_deg: None,
            grounded: comp.runtime.grounded,
            landed_this_tick: false,
            jumped_this_tick: false,
            horizontal_speed: 0.0,
            vertical_speed: 0.0,
            ground_entity: comp.runtime.ground_entity,
            emit_trail_xz: None,
        };
    }

    let r = comp.radius;
    let h = comp.height;
    let max_slope_cos = comp.max_slope_deg.to_radians().cos();
    let ignore = input.ignore_entity_id;
    let was_grounded = comp.runtime.grounded;

    // 1. Initial ground probe to verify current grounded status (detects sudden bridge collapses!)
    let mut grounded = false;
    let mut ground_normal = Vec3::Y;
    let mut ground_entity = None;
    if comp.runtime.velocity[1] <= 0.15 {
        if let Some(gh) = world.ground_probe(pos, r, 0.10, ignore) {
            if gh.normal.y >= max_slope_cos && (pos.y - gh.y).abs() <= 0.12 {
                grounded = true;
                ground_normal = gh.normal;
                ground_entity = Some(gh.entity_id);
                if gh.y > pos.y {
                    pos.y = gh.y;
                }
            }
        }
    }

    // 2. Coyote time & Jump Buffer timers
    if grounded {
        comp.runtime.coyote_timer = comp.coyote_time;
    } else {
        comp.runtime.coyote_timer = (comp.runtime.coyote_timer - dt).max(0.0);
    }
    if input.jump_pressed && !input.gas_movement_blocked {
        comp.runtime.jump_buffer_timer = comp.jump_buffer_time;
    } else {
        comp.runtime.jump_buffer_timer = (comp.runtime.jump_buffer_timer - dt).max(0.0);
    }

    // 3. Speed & friction modifiers from GAS + EnvironmentFieldComp chemistry
    let chem = if comp.interact_chemistry {
        world.sample_chem_hazard(pos.x, pos.z)
    } else {
        Default::default()
    };
    let gas_mult = if input.gas_movement_blocked {
        0.0
    } else {
        let base = safe_f32(input.gas_speed_mult, 1.0).clamp(0.0, 4.0);
        if input.gas_frozen { base * 0.45 } else { base }
    };
    let sprint_mult = if input.sprint {
        comp.sprint_multiplier
    } else {
        1.0
    };
    let max_speed = comp.move_speed * sprint_mult * gas_mult * chem.speed_mult;

    let mut wish = Vec2::new(
        safe_f32(input.wish_move_xz[0], 0.0),
        safe_f32(input.wish_move_xz[1], 0.0),
    );
    if input.gas_movement_blocked {
        wish = Vec2::ZERO;
    } else if wish.length_squared() > 1.0 {
        wish = wish.normalize();
    }

    let target_horiz = wish * max_speed;
    let mut vel = Vec3::new(
        safe_f32(comp.runtime.velocity[0], 0.0),
        safe_f32(comp.runtime.velocity[1], 0.0),
        safe_f32(comp.runtime.velocity[2], 0.0),
    );
    let cur_horiz = Vec2::new(vel.x, vel.z);
    let has_wish = wish.length_squared() > 1e-4;
    let eff_accel = if grounded {
        let base = comp.acceleration * chem.friction_mult;
        if !has_wish {
            // Decisive Genshin-style ground brake (respects ice/chemistry friction)
            base * 1.15
        } else {
            let cur_len = cur_horiz.length();
            if cur_len > 0.25 {
                let align = (cur_horiz / cur_len).dot(wish.normalize_or_zero());
                if align < 0.25 {
                    // Crisp carving / 180° pivot authority so direction changes never feel muddy
                    base * 1.35
                } else {
                    base
                }
            } else {
                base
            }
        }
    } else if has_wish {
        comp.acceleration * comp.air_control
    } else {
        // Preserve jump horizontal arc gracefully when releasing WASD mid-air
        comp.acceleration * comp.air_control * 0.25
    };
    let diff = target_horiz - cur_horiz;
    let max_delta = eff_accel * dt;
    let new_horiz = if diff.length_squared() <= max_delta * max_delta {
        target_horiz
    } else {
        cur_horiz + diff.normalize_or_zero() * max_delta
    };
    vel.x = new_horiz.x;
    vel.z = new_horiz.y;

    // 4. Jump execution (Coyote + Jump Buffer) + Variable Jump cut on early release
    let mut jumped_this_tick = false;
    if comp.runtime.jump_buffer_timer > 0.0 && comp.runtime.coyote_timer > 0.0 {
        vel.y = comp.jump_speed;
        grounded = false;
        comp.runtime.coyote_timer = 0.0;
        comp.runtime.jump_buffer_timer = 0.0;
        jumped_this_tick = true;
    } else {
        if !grounded {
            // Framerate-independent variable jump height trim on early Jump release
            if !input.jump_held && vel.y > comp.jump_speed * 0.45 {
                vel.y *= 0.65f32.powf((dt * 60.0).clamp(0.1, 4.0));
            }
            vel.y -= comp.gravity * dt;
        } else if vel.y < 0.0 {
            vel.y = 0.0;
        }
    }
    vel.y = vel.y.clamp(-45.0, 45.0);

    // 5. Horizontal Collide-and-Slide (exact TOI binary search + walkable slope climb + automatic Step-Up)
    let mut stepped_up_this_tick = false;
    let mut rem_horiz = Vec3::new(vel.x * dt, 0.0, vel.z * dt);
    if rem_horiz.length_squared() > 1e-10 {
        // When grounded on a walkable slope, pre-lift candidate along the ground tangent so uphill
        // walking glides smoothly at full speed without colliding head-on with the ramp!
        if grounded && ground_normal.y >= max_slope_cos && ground_normal.y < 0.999 {
            let slope_dy = -(rem_horiz.x * ground_normal.x + rem_horiz.z * ground_normal.z)
                / ground_normal.y.max(0.25);
            if slope_dy > 0.0 {
                rem_horiz.y = slope_dy.min(comp.step_height + 0.15);
            }
        }

        for _ in 0..MAX_SLIDE_ITERS {
            if rem_horiz.length_squared() <= 1e-10 {
                break;
            }
            let candidate = pos + rem_horiz;
            let Some(hit) = world.capsule_penetration(candidate, r, h, ignore) else {
                pos = candidate;
                break;
            };

            let is_wall = hit.normal.y < max_slope_cos;

            // Walkable floor/slope hit while moving horizontally: lift vertically onto the slope
            // WITHOUT killing horizontal speed (`cos^2(theta)` stall bug fixed)!
            if !is_wall {
                let lift_y = (hit.depth + 0.002) / hit.normal.y.max(0.5);
                let lifted = Vec3::new(candidate.x, candidate.y + lift_y, candidate.z);
                if world.capsule_penetration(lifted, r, h, ignore).is_none() {
                    pos = lifted;
                    ground_normal = hit.normal;
                    ground_entity = Some(hit.entity_id);
                    break;
                }
            }

            // If we hit a steep wall while grounded and have step_height > 0, try stepping up!
            if grounded && is_wall && comp.step_height > 0.02 {
                let horiz_rem = Vec3::new(rem_horiz.x, 0.0, rem_horiz.z);
                let move_dir = horiz_rem.normalize_or_zero();
                let raised_start = pos + Vec3::Y * comp.step_height;
                let step_advance = horiz_rem.length().max(r * 0.48);
                let raised_cand = pos + move_dir * step_advance + Vec3::Y * comp.step_height;
                let head_clear = world
                    .capsule_penetration(raised_start, r * 0.94, h, ignore)
                    .is_none();
                let forward_clear = head_clear
                    && world
                        .capsule_penetration(raised_cand, r * 0.94, h, ignore)
                        .is_none();
                if forward_clear {
                    // Probe the actual step deck past the capsule's leading edge (`r + step_advance`)
                    // using a tight probe radius so hemisphere curvature lift doesn't under-shoot the riser!
                    let deck_probe =
                        pos + move_dir * (r + step_advance) + Vec3::Y * comp.step_height;
                    let valid_step = |gh: &crate::collision::GroundHit| {
                        gh.normal.y >= max_slope_cos
                            && gh.y > pos.y + 0.01
                            && gh.y <= pos.y + comp.step_height + 0.04
                    };
                    let step_hit = world
                        .ground_probe(deck_probe, (r * 0.20).max(0.05), comp.step_height + 0.12, ignore)
                        .filter(valid_step)
                        .or_else(|| {
                            world
                                .ground_probe(
                                    raised_cand,
                                    (r * 0.25).max(0.06),
                                    comp.step_height + 0.12,
                                    ignore,
                                )
                                .filter(valid_step)
                        });
                    if let Some(step_gh) = step_hit {
                        let land_xz = pos + move_dir * step_advance;
                        let land_pos = Vec3::new(land_xz.x, step_gh.y, land_xz.z);
                        // Validate full-radius occupancy at the actual landing coordinate!
                        let land_clear = world
                            .capsule_penetration(land_pos + Vec3::Y * 0.02, r * 0.96, h, ignore)
                            .is_none();
                        if land_clear {
                            pos = land_pos;
                            ground_normal = step_gh.normal;
                            ground_entity = Some(step_gh.entity_id);
                            stepped_up_this_tick = true;
                            break;
                        }
                    }
                }
            }

            // Binary-search safe TOI fraction `lo` in [0, 1] before impact so remaining tangent slides cleanly
            let mut lo = 0.0f32;
            let mut hi = 1.0f32;
            let mut contact = hit;
            if world.capsule_penetration(pos, r, h, ignore).is_none() {
                for _ in 0..5 {
                    let mid = 0.5 * (lo + hi);
                    if let Some(hmid) = world.capsule_penetration(pos + rem_horiz * mid, r, h, ignore) {
                        hi = mid;
                        contact = hmid;
                    } else {
                        lo = mid;
                    }
                }
            }

            let push_n = if contact.normal.y < max_slope_cos {
                let hn = Vec3::new(contact.normal.x, 0.0, contact.normal.z).normalize_or_zero();
                if hn.length_squared() > 0.25 { hn } else { contact.normal }
            } else {
                contact.normal
            };

            if lo > 0.0 {
                pos += rem_horiz * lo;
                rem_horiz *= 1.0 - lo;
            } else if contact.normal.y < max_slope_cos {
                pos += push_n * (contact.depth.min(r * 0.5) + 0.001);
            } else {
                pos.y += (contact.depth + 0.002) / contact.normal.y.max(0.5);
            }

            // Keep horizontal slide purely horizontal on walls so we never climb cliffs
            rem_horiz.y = 0.0;
            let vn = rem_horiz.dot(push_n);
            if vn < 0.0 {
                rem_horiz -= push_n * vn;
            } else {
                break;
            }
            if contact.normal.y < max_slope_cos {
                let hvel = Vec3::new(vel.x, 0.0, vel.z);
                let hvn = hvel.dot(push_n);
                if hvn < 0.0 {
                    let slid = hvel - push_n * hvn;
                    vel.x = slid.x;
                    vel.z = slid.z;
                }
            }
        }
    }

    // 6. Vertical Movement + Landing + Downhill Ground Snap
    if stepped_up_this_tick {
        // Just stepped cleanly onto a higher riser this tick: hold the new elevation so
        // downward ground-snap cannot immediately pull the capsule back onto the lower floor!
        vel.y = 0.0;
    } else if !grounded || vel.y > 0.0 {
        let target_y = pos.y + vel.y * dt;
        if vel.y <= 0.0 {
            let fall_dist = (pos.y - target_y).max(0.0) + 0.08;
            if let Some(gh) = world.ground_probe(pos, r, fall_dist, ignore) {
                // Only land on surfaces at or below current feet (+4cm tolerance) — never snap up onto overhead ledges!
                if gh.y <= pos.y + 0.04 && gh.y >= target_y - 0.02 {
                    pos.y = gh.y;
                    if gh.normal.y >= max_slope_cos {
                        grounded = true;
                        ground_normal = gh.normal;
                        ground_entity = Some(gh.entity_id);
                        vel.y = 0.0;
                    } else {
                        // Landed on a too-steep slope: slide downhill with bounded speed
                        grounded = false;
                        let slide_dir =
                            Vec3::new(gh.normal.x, 0.0, gh.normal.z).normalize_or_zero();
                        vel.x = (vel.x + slide_dir.x * comp.gravity * dt * 0.65).clamp(-40.0, 40.0);
                        vel.z = (vel.z + slide_dir.z * comp.gravity * dt * 0.65).clamp(-40.0, 40.0);
                        vel.y = vel.y.max(-4.0);
                    }
                } else {
                    pos.y = target_y;
                }
            } else {
                pos.y = target_y;
            }
        } else {
            // Moving upward: check ceiling hit
            let up_cand = Vec3::new(pos.x, target_y, pos.z);
            if let Some(hit) = world.capsule_penetration(up_cand, r, h, ignore) {
                if hit.normal.y < -0.35 {
                    pos.y = (target_y - hit.depth - 0.002).max(pos.y);
                    vel.y = 0.0;
                } else {
                    pos.y = target_y;
                }
            } else {
                pos.y = target_y;
            }
        }
    } else {
        // Already grounded and not jumping: downhill ground snap keeps feet planted on slopes/stairs
        let snap_dist = comp.ground_snap_dist.max(0.06);
        if let Some(gh) = world.ground_probe(
            Vec3::new(pos.x, pos.y + comp.step_height * 0.5, pos.z),
            r,
            snap_dist + comp.step_height * 0.5,
            ignore,
        ) {
            if gh.normal.y >= max_slope_cos {
                pos.y = gh.y;
                grounded = true;
                ground_normal = gh.normal;
                ground_entity = Some(gh.entity_id);
                vel.y = 0.0;
            } else {
                grounded = false;
                ground_entity = None;
            }
        } else {
            grounded = false;
            ground_entity = None;
        }
    }

    // 7. Final 2-pass depenetration & void-floor guard
    // On walkable surfaces (`normal.y >= max_slope_cos`), resolve purely vertically so standing
    // idle on a 25-35 degree slope NEVER drifts downhill!
    for _ in 0..2 {
        if let Some(hit) = world.capsule_penetration(pos, r, h, ignore) {
            if hit.depth > 0.002 {
                if hit.normal.y >= max_slope_cos {
                    pos.y += (hit.depth + 0.001) / hit.normal.y.max(0.5);
                } else {
                    let hn = Vec3::new(hit.normal.x, 0.0, hit.normal.z).normalize_or_zero();
                    let push = if hn.length_squared() > 0.25 && hit.normal.y >= -0.35 {
                        hn
                    } else {
                        hit.normal
                    };
                    pos += push * (hit.depth + 0.001);
                }
            }
        } else {
            break;
        }
    }
    if !pos.is_finite() {
        pos = start_pos;
        vel = Vec3::ZERO;
    }
    if pos.y < KCC_VOID_FLOOR_Y {
        pos.y = KCC_VOID_FLOOR_Y;
        vel.y = vel.y.max(0.0);
        grounded = true;
    }

    // 8. Genshin-style smooth yaw turning toward intended travel direction (zero idle twist!)
    let horiz_speed = vel.x.hypot(vel.z);
    let desired_heading = if grounded && wish.length_squared() > 0.01 {
        // Follow player's camera-relative wish direction immediately on ground for crisp 180°/90° pivots
        Some(wish.x.atan2(wish.y).to_degrees())
    } else if horiz_speed > 0.12 {
        Some(vel.x.atan2(vel.z).to_degrees())
    } else {
        None
    };
    let new_yaw_deg = if comp.turn_speed_deg > 0.0 {
        desired_heading.map(|target_yaw| {
            let delta = (target_yaw - cur_yaw + 180.0).rem_euclid(360.0) - 180.0;
            if delta.abs() < 0.05 {
                target_yaw
            } else {
                let max_turn = comp.turn_speed_deg * dt;
                // Exponential angular ease-in/out capped by `turn_speed_deg` (snappy start, smooth settle)
                let smooth_rate = (comp.turn_speed_deg / 42.0).clamp(6.0, 26.0);
                let step = (delta * (1.0 - (-smooth_rate * dt).exp())).clamp(-max_turn, max_turn);
                cur_yaw + step
            }
        })
    } else {
        None
    };

    // Track live 3C jump height, horizontal jump distance, airtime & peak speed telemetry.
    comp.runtime.peak_horizontal_speed = comp.runtime.peak_horizontal_speed.max(horiz_speed);
    if jumped_this_tick || (was_grounded && !grounded) {
        comp.runtime.air_tracking_active = true;
        comp.runtime.air_start_pos = start_pos.to_array();
        comp.runtime.air_peak_y = pos.y.max(start_pos.y);
        comp.runtime.cur_air_time = dt;
        comp.runtime.last_jump_height = (comp.runtime.air_peak_y - start_pos.y).max(0.0);
        comp.runtime.last_jump_distance =
            (pos.x - start_pos.x).hypot(pos.z - start_pos.z);
        comp.runtime.last_air_time = dt;
    } else if comp.runtime.air_tracking_active {
        comp.runtime.air_peak_y = comp.runtime.air_peak_y.max(pos.y);
        comp.runtime.cur_air_time += dt;
        let sx = comp.runtime.air_start_pos[0];
        let sy = comp.runtime.air_start_pos[1];
        let sz = comp.runtime.air_start_pos[2];
        comp.runtime.last_jump_height = (comp.runtime.air_peak_y - sy).max(0.0);
        comp.runtime.last_jump_distance = (pos.x - sx).hypot(pos.z - sz);
        comp.runtime.last_air_time = comp.runtime.cur_air_time;
        if grounded {
            comp.runtime.air_tracking_active = false;
        }
    }

    comp.runtime.velocity = vel.to_array();
    comp.runtime.grounded = grounded;
    comp.runtime.ground_normal = ground_normal.to_array();
    comp.runtime.ground_entity = ground_entity;
    comp.runtime.step_count = comp.runtime.step_count.saturating_add(1);

    let emit_trail_xz = if comp.emit_terrain_trails && grounded && horiz_speed > 0.35 {
        Some([pos.x, pos.z])
    } else {
        None
    };

    CharacterStepOutput {
        new_pos: pos.to_array(),
        new_yaw_deg,
        grounded,
        landed_this_tick: !was_grounded && grounded,
        jumped_this_tick,
        horizontal_speed: horiz_speed,
        vertical_speed: vel.y,
        ground_entity,
        emit_trail_xz,
    }
}
