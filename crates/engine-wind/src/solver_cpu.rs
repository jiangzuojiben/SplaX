use crate::components::{WindFieldComp, WindMotorKind, WindMotorShape, WindSolverMode};
use glam::{Mat4, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Compact CPU advection grid resolution (covers the exact same world AABB as the GPU 32x16x32 volume).
pub const CPU_GRID_X: usize = 16;
pub const CPU_GRID_Y: usize = 8;
pub const CPU_GRID_Z: usize = 16;
const CPU_GRID_TOTAL: usize = CPU_GRID_X * CPU_GRID_Y * CPU_GRID_Z;

/// Instantaneous wind query result at a world position.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindSample {
    /// World-space wind velocity vector (m/s).
    pub velocity: [f32; 3],
    /// High-frequency turbulence / curl intensity (`0.0+`).
    pub turbulence: f32,
    /// Macro rolling gust wave factor (`0.0..=2.0`).
    pub gust: f32,
}

impl WindSample {
    #[inline]
    pub fn vel_vec3(&self) -> Vec3 {
        Vec3::from(self.velocity)
    }

    #[inline]
    pub fn speed(&self) -> f32 {
        self.vel_vec3().length()
    }
}

/// World-space runtime wind motor ready for CPU evaluation & GPU upload.
#[derive(Clone, Copy, Debug)]
pub struct WindMotorInstance {
    pub kind: WindMotorKind,
    pub shape: WindMotorShape,
    pub position: Vec3,
    pub direction: Vec3,
    /// Moving body velocity (for `Wake` motors or moving emitters).
    pub body_velocity: Vec3,
    pub strength: f32,
    pub falloff_exp: f32,
    pub vortex_inward_pull: f32,
    pub vortex_updraft: f32,
    pub turbulence_inject: f32,
    pub pulse_freq: f32,
    pub pulse_amp: f32,
}

impl WindMotorInstance {
    pub fn from_component(
        comp: &crate::components::WindMotorComp,
        global: Mat4,
        body_velocity: Vec3,
    ) -> Self {
        let mut c = comp.clone();
        c.sanitize();
        let position = global.w_axis.truncate();
        let world_dir = global.transform_vector3(Vec3::from(c.direction));
        let direction = if world_dir.length_squared() > 1e-6 {
            world_dir.normalize()
        } else {
            Vec3::from(c.direction).normalize_or_zero()
        };
        Self {
            kind: c.kind,
            shape: c.shape,
            position,
            direction,
            body_velocity,
            strength: c.strength,
            falloff_exp: c.falloff_exp,
            vortex_inward_pull: c.vortex_inward_pull,
            vortex_updraft: c.vortex_updraft,
            turbulence_inject: c.turbulence_inject,
            pulse_freq: c.pulse_freq,
            pulse_amp: c.pulse_amp,
        }
    }
}

/// One-shot decaying wind impulse (explosions, sword swings, Luau `ctx.wind.add_impulse`, CLI).
#[derive(Clone, Copy, Debug)]
pub struct TransientWindImpulse {
    pub position: Vec3,
    pub direction: Vec3,
    pub strength: f32,
    pub radius: f32,
    pub age: f32,
    pub ttl: f32,
}

/// Observable runtime snapshot exposed via OpenRPC `engine.wind_inspect`, CLI `splax wind inspect`, and Studio UI.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct WindFieldStats {
    pub enabled: bool,
    pub solver_mode: WindSolverMode,
    pub grid_dims: [u32; 3],
    pub voxel_size: f32,
    pub origin_min: [f32; 3],
    pub volume_extents: [f32; 3],
    pub global_direction: [f32; 3],
    pub global_speed: f32,
    pub active_motors: usize,
    pub transient_impulses: usize,
    pub thermal_updrafts: usize,
    pub max_speed: f32,
    pub avg_speed: f32,
    pub streak_count: usize,
    pub gpu_dispatches: u64,
    pub foliage_entity_count: u32,
    pub foliage_splat_count: u32,
}

#[inline]
fn hash31(x: i32, y: i32, z: i32) -> f32 {
    let mut n = (x.wrapping_mul(374_761_393))
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(z.wrapping_mul(2_147_483_647)) as u32;
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    (n & 0xFFFF) as f32 / 65535.0
}

fn value_noise_3d(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;

    let c000 = hash31(ix, iy, iz);
    let c100 = hash31(ix + 1, iy, iz);
    let c010 = hash31(ix, iy + 1, iz);
    let c110 = hash31(ix + 1, iy + 1, iz);
    let c001 = hash31(ix, iy, iz + 1);
    let c101 = hash31(ix + 1, iy, iz + 1);
    let c011 = hash31(ix, iy + 1, iz + 1);
    let c111 = hash31(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * u.x;
    let x10 = c010 + (c110 - c010) * u.x;
    let x01 = c001 + (c101 - c001) * u.x;
    let x11 = c011 + (c111 - c011) * u.x;
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    y0 + (y1 - y0) * u.z
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn eval_global_gust(cfg: &WindFieldComp, world_pos: Vec3, sim_time: f32) -> f32 {
    let mut dir = Vec3::from(cfg.global_direction).normalize_or_zero();
    if dir.length_squared() < 1e-6 {
        dir = Vec3::X;
    }
    if let Some(target) = cfg.guiding_target {
        if cfg.guiding_weight > 1e-4 {
            let to_target = Vec3::from(target) - world_pos;
            let flat = Vec3::new(to_target.x, to_target.y * 0.25, to_target.z);
            if flat.length_squared() > 0.04 {
                dir = dir
                    .lerp(flat.normalize(), cfg.guiding_weight.clamp(0.0, 1.0))
                    .normalize_or_zero();
            }
        }
    }
    let k = std::f32::consts::TAU / cfg.gust_wavelength.max(1.0);
    let proj = world_pos.dot(dir);
    let cross_proj = world_pos.x * -dir.z + world_pos.z * dir.x;
    let wave1 = (proj * k - sim_time * cfg.gust_frequency * std::f32::consts::TAU).sin();
    let wave2 =
        (proj * k * 0.47 + cross_proj * k * 0.31 - sim_time * cfg.gust_frequency * 3.7).cos();
    (0.5 + 0.35 * wave1 + 0.15 * wave2).clamp(0.0, 1.5)
}

/// Evaluate global ambient wind + traveling macro gust waves + Ghost-of-Tsushima guiding wind + curl turbulence.
/// Matches the WGSL formula in `wind_sim.wgsl` so GPU and CPU consumers stay tightly aligned.
pub fn eval_global_wind(cfg: &WindFieldComp, world_pos: Vec3, sim_time: f32) -> WindSample {
    if !cfg.enabled {
        return WindSample::default();
    }
    let mut dir = Vec3::from(cfg.global_direction).normalize_or_zero();
    if dir.length_squared() < 1e-6 {
        dir = Vec3::X;
    }

    // Ghost-of-Tsushima Guiding Wind blend toward objective
    if let Some(target) = cfg.guiding_target {
        if cfg.guiding_weight > 1e-4 {
            let to_target = Vec3::from(target) - world_pos;
            let flat = Vec3::new(to_target.x, to_target.y * 0.25, to_target.z);
            if flat.length_squared() > 0.04 {
                dir = dir
                    .lerp(flat.normalize(), cfg.guiding_weight.clamp(0.0, 1.0))
                    .normalize_or_zero();
            }
        }
    }

    // Traveling macro gust wave along prevailing direction
    let k = std::f32::consts::TAU / cfg.gust_wavelength.max(1.0);
    let proj = world_pos.dot(dir);
    let cross_proj = world_pos.x * -dir.z + world_pos.z * dir.x;
    let wave1 = (proj * k - sim_time * cfg.gust_frequency * std::f32::consts::TAU).sin();
    let wave2 =
        (proj * k * 0.47 + cross_proj * k * 0.31 - sim_time * cfg.gust_frequency * 3.7).cos();
    let gust_norm = (0.5 + 0.35 * wave1 + 0.15 * wave2).clamp(0.0, 1.5);
    let speed = cfg.global_speed + cfg.gust_strength * gust_norm;

    // Lightweight pseudo-curl 3D turbulence
    let turb_vec = if cfg.turbulence_strength > 1e-4 {
        let p = world_pos * cfg.turbulence_scale - dir * (sim_time * (cfg.global_speed * 0.35 + 0.6));
        let nx = value_noise_3d(p + Vec3::new(3.1, 7.3, 1.7)) * 2.0 - 1.0;
        let ny = value_noise_3d(p + Vec3::new(19.4, 2.9, 11.2)) * 2.0 - 1.0;
        let nz = value_noise_3d(p + Vec3::new(5.7, 15.1, 23.8)) * 2.0 - 1.0;
        Vec3::new(nx, ny * 0.45, nz) * cfg.turbulence_strength
    } else {
        Vec3::ZERO
    };

    let vel = dir * speed + turb_vec;
    let turbulence = (cfg.turbulence_strength * (0.4 + 0.6 * gust_norm)).max(0.0);
    WindSample {
        velocity: vel.to_array(),
        turbulence,
        gust: gust_norm,
    }
}

/// Signed/normalized radial distance `[0..1+]` into a `WindMotorShape`, plus effective radius for Renard anti-aliasing.
pub fn eval_motor_shape_falloff(
    shape: WindMotorShape,
    delta: Vec3,
    axis: Vec3,
    falloff_exp: f32,
    voxel_size: f32,
) -> f32 {
    let (norm_dist, eff_radius) = match shape {
        WindMotorShape::Sphere { radius } => {
            let r = radius.max(0.1);
            (delta.length() / r, r)
        }
        WindMotorShape::Box { half_extents } => {
            let he = Vec3::from(half_extents).max(Vec3::splat(0.1));
            let q = delta.abs() / he;
            (q.max_element(), he.min_element())
        }
        WindMotorShape::Cylinder { radius, height } => {
            let r = radius.max(0.1);
            let hh = (0.5 * height).max(0.1);
            let h_proj = delta.dot(axis);
            let radial = (delta - axis * h_proj).length();
            let nd = (radial / r).max(h_proj.abs() / hh);
            (nd, r.min(hh))
        }
        WindMotorShape::Capsule {
            radius,
            half_height,
        } => {
            let r = radius.max(0.1);
            let h_proj = delta.dot(axis).clamp(-half_height, half_height);
            let closest = axis * h_proj;
            ((delta - closest).length() / r, r)
        }
    };

    if norm_dist >= 1.0 {
        return 0.0;
    }

    // Rupert Renard (God of War GDC 2019) sub-voxel analytical coverage scaling:
    // Prevents aliasing/popping when a motor's radius is smaller than or comparable to a voxel.
    let coverage = if voxel_size > 1e-4 {
        smoothstep(0.0, voxel_size * 0.85, eff_radius).max(0.25)
    } else {
        1.0
    };
    let atten = (1.0 - norm_dist).clamp(0.0, 1.0).powf(falloff_exp.max(0.2));
    atten * coverage
}

/// Evaluate analytical velocity and turbulence contributed by a single `WindMotorInstance`.
pub fn eval_motor_at(
    motor: &WindMotorInstance,
    world_pos: Vec3,
    voxel_size: f32,
    sim_time: f32,
) -> (Vec3, f32) {
    let delta = world_pos - motor.position;
    let axis = if motor.direction.length_squared() > 1e-6 {
        motor.direction.normalize()
    } else {
        Vec3::Y
    };
    let w = eval_motor_shape_falloff(motor.shape, delta, axis, motor.falloff_exp, voxel_size);
    if w <= 1e-5 {
        return (Vec3::ZERO, 0.0);
    }

    let pulse = if motor.pulse_freq > 1e-4 && motor.pulse_amp > 1e-4 {
        (1.0 + motor.pulse_amp * (sim_time * motor.pulse_freq * std::f32::consts::TAU).sin())
            .max(0.0)
    } else {
        1.0
    };
    let s = motor.strength * w * pulse;

    let vel = match motor.kind {
        WindMotorKind::Directional | WindMotorKind::SplineFlow => axis * s,
        WindMotorKind::Omni => {
            let len = delta.length();
            let radial = if len > 1e-4 { delta / len } else { Vec3::Y };
            radial * s
        }
        WindMotorKind::Vortex => {
            let h_proj = delta.dot(axis);
            let radial_vec = delta - axis * h_proj;
            let r_len = radial_vec.length();
            let radial_dir = if r_len > 1e-4 {
                radial_vec / r_len
            } else {
                Vec3::X
            };
            let tang = axis.cross(radial_dir).normalize_or_zero();
            // Combine swirl + inward suction + vertical updraft
            (tang - radial_dir * motor.vortex_inward_pull + axis * motor.vortex_updraft) * s
        }
        WindMotorKind::Wake => {
            // Trailing wake pushes along body_velocity plus outward bow-wave spread
            let v_len = motor.body_velocity.length();
            if v_len < 0.05 {
                Vec3::ZERO
            } else {
                let fwd = motor.body_velocity / v_len;
                let side = delta - fwd * delta.dot(fwd);
                let side_dir = side.normalize_or_zero();
                (motor.body_velocity * 0.85 + side_dir * (v_len * 0.35)) * (w * (motor.strength * 0.15).clamp(0.1, 4.0))
            }
        }
        WindMotorKind::ThermalUpdraft => {
            let h_proj = delta.dot(axis);
            let radial_vec = delta - axis * h_proj;
            let radial_dir = radial_vec.normalize_or_zero();
            let swirl = axis.cross(radial_dir).normalize_or_zero();
            (axis + swirl * 0.22 - radial_dir * motor.vortex_inward_pull) * s
        }
    };

    (vel, motor.turbulence_inject * w * pulse)
}

/// Unified CPU Wind Field State: tracks focus-centered integer-snapped volume, compact 3D advected grid,
/// active motors, transient impulses, and provides fast deterministic `sample_world()` for VFX/Chemistry/Audio/Luau.
#[derive(Clone, Debug)]
pub struct WindFieldState {
    pub config: WindFieldComp,
    pub sim_time: f32,
    /// Integer voxel index of the GPU/CPU volume origin corner (`origin_min = origin_voxel * voxel_size`).
    pub origin_voxel: [i32; 3],
    /// Integer voxel shift applied on the most recent step (forwarded directly to `GpuWindField` scroll!).
    pub last_scroll_delta: [i32; 3],
    /// Compact 16x8x16 CPU velocity + turbulence mirror (`[vx, vy, vz, turb]`).
    grid: Vec<[f32; 4]>,
    grid_scratch: Vec<[f32; 4]>,
    /// Active world-space motors from the last step.
    pub active_motors: Vec<WindMotorInstance>,
    /// Decaying one-shot wind impulses.
    pub transient_impulses: Vec<TransientWindImpulse>,
    pub thermal_updraft_count: usize,
    pub max_speed: f32,
    pub avg_speed: f32,
    initialized: bool,
}

impl Default for WindFieldState {
    fn default() -> Self {
        Self::new()
    }
}

impl WindFieldState {
    pub fn new() -> Self {
        Self {
            config: WindFieldComp {
                enabled: false,
                ..Default::default()
            },
            sim_time: 0.0,
            origin_voxel: [-16, -4, -16],
            last_scroll_delta: [0, 0, 0],
            grid: vec![[0.0; 4]; CPU_GRID_TOTAL],
            grid_scratch: vec![[0.0; 4]; CPU_GRID_TOTAL],
            active_motors: Vec::new(),
            transient_impulses: Vec::new(),
            thermal_updraft_count: 0,
            max_speed: 0.0,
            avg_speed: 0.0,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.sim_time = 0.0;
        self.last_scroll_delta = [0, 0, 0];
        self.grid.fill([0.0; 4]);
        self.grid_scratch.fill([0.0; 4]);
        self.active_motors.clear();
        self.transient_impulses.clear();
        self.thermal_updraft_count = 0;
        self.max_speed = 0.0;
        self.avg_speed = 0.0;
        self.initialized = false;
    }

    pub fn volume_extents(&self) -> Vec3 {
        Vec3::new(
            self.config.grid_dims[0] as f32 * self.config.voxel_size,
            self.config.grid_dims[1] as f32 * self.config.voxel_size,
            self.config.grid_dims[2] as f32 * self.config.voxel_size,
        )
    }

    pub fn origin_min(&self) -> Vec3 {
        Vec3::new(
            self.origin_voxel[0] as f32 * self.config.voxel_size,
            self.origin_voxel[1] as f32 * self.config.voxel_size,
            self.origin_voxel[2] as f32 * self.config.voxel_size,
        )
    }

    pub fn add_transient_impulse(
        &mut self,
        position: Vec3,
        direction: Vec3,
        strength: f32,
        radius: f32,
        ttl: f32,
    ) {
        if !position.is_finite() || !strength.is_finite() {
            return;
        }
        let dir = if direction.length_squared() > 1e-6 {
            direction.normalize()
        } else {
            Vec3::Y
        };
        if self.transient_impulses.len() >= 24 {
            self.transient_impulses.remove(0);
        }
        self.transient_impulses.push(TransientWindImpulse {
            position,
            direction: dir,
            strength: strength.clamp(-80.0, 80.0),
            radius: radius.clamp(0.25, 30.0),
            age: 0.0,
            ttl: ttl.clamp(0.05, 10.0),
        });
    }

    #[inline]
    fn idx(x: usize, y: usize, z: usize) -> usize {
        x + y * CPU_GRID_X + z * (CPU_GRID_X * CPU_GRID_Y)
    }

    /// Step the CPU wind field state forward by `dt`, updating focus-centered integer scroll,
    /// transient impulses, and the compact 3D advected velocity mirror.
    pub fn step(
        &mut self,
        config: &WindFieldComp,
        focus_pos: Vec3,
        motors: Vec<WindMotorInstance>,
        thermal_updraft_count: usize,
        dt: f32,
    ) {
        self.config = config.sanitized();
        self.thermal_updraft_count = thermal_updraft_count;
        if !self.config.enabled {
            self.active_motors.clear();
            self.last_scroll_delta = [0, 0, 0];
            self.max_speed = 0.0;
            self.avg_speed = 0.0;
            return;
        }

        let dt = if dt.is_finite() { dt.clamp(0.0, 0.1) } else { 0.0 };
        self.sim_time += dt;

        // Age transient impulses
        for imp in &mut self.transient_impulses {
            imp.age += dt;
        }
        self.transient_impulses.retain(|imp| imp.age < imp.ttl);

        // Combine scene motors with active transient impulses
        self.active_motors = motors;
        for imp in &self.transient_impulses {
            let fade = (1.0 - (imp.age / imp.ttl).clamp(0.0, 1.0)).powf(1.5);
            self.active_motors.push(WindMotorInstance {
                kind: WindMotorKind::Directional,
                shape: WindMotorShape::Sphere { radius: imp.radius },
                position: imp.position,
                direction: imp.direction,
                body_velocity: Vec3::ZERO,
                strength: imp.strength * fade,
                falloff_exp: 1.4,
                vortex_inward_pull: 0.0,
                vortex_updraft: 0.0,
                turbulence_inject: 1.5 * fade,
                pulse_freq: 0.0,
                pulse_amp: 0.0,
            });
        }

        // Compute integer-snapped GPU voxel origin so moving focus never creates sub-voxel smear
        let vs = self.config.voxel_size;
        let half_x = (self.config.grid_dims[0] / 2) as i32;
        let half_y = (self.config.grid_dims[1] / 4) as i32; // bias volume slightly upward above ground
        let half_z = (self.config.grid_dims[2] / 2) as i32;
        let target_origin = if self.config.follow_focus && focus_pos.is_finite() {
            [
                (focus_pos.x / vs).floor() as i32 - half_x,
                (focus_pos.y / vs).floor() as i32 - half_y,
                (focus_pos.z / vs).floor() as i32 - half_z,
            ]
        } else {
            [-half_x, -half_y, -half_z]
        };

        if !self.initialized {
            self.origin_voxel = target_origin;
            self.last_scroll_delta = [0, 0, 0];
            self.initialized = true;
            // Seed grid with initial global wind
            let origin = self.origin_min();
            let ext = self.volume_extents();
            for z in 0..CPU_GRID_Z {
                for y in 0..CPU_GRID_Y {
                    for x in 0..CPU_GRID_X {
                        let uvw = Vec3::new(
                            (x as f32 + 0.5) / CPU_GRID_X as f32,
                            (y as f32 + 0.5) / CPU_GRID_Y as f32,
                            (z as f32 + 0.5) / CPU_GRID_Z as f32,
                        );
                        let wp = origin + uvw * ext;
                        let g = eval_global_wind(&self.config, wp, self.sim_time);
                        self.grid[Self::idx(x, y, z)] =
                            [g.velocity[0], g.velocity[1], g.velocity[2], g.turbulence];
                    }
                }
            }
        } else {
            self.last_scroll_delta = [
                target_origin[0] - self.origin_voxel[0],
                target_origin[1] - self.origin_voxel[1],
                target_origin[2] - self.origin_voxel[2],
            ];
            self.origin_voxel = target_origin;
        }

        // Fast analytical mode skips CPU grid advection
        if self.config.solver_mode == WindSolverMode::AnalyticalFast {
            let center_s = self.sample_analytical(self.origin_min() + self.volume_extents() * 0.5);
            self.max_speed = center_s.speed();
            self.avg_speed = center_s.speed();
            return;
        }

        // Step compact CPU 16x8x16 advected velocity mirror
        let origin = self.origin_min();
        let ext = self.volume_extents();
        let cell_sz = Vec3::new(
            ext.x / CPU_GRID_X as f32,
            ext.y / CPU_GRID_Y as f32,
            ext.z / CPU_GRID_Z as f32,
        );
        let shift_world = Vec3::new(
            self.last_scroll_delta[0] as f32 * vs,
            self.last_scroll_delta[1] as f32 * vs,
            self.last_scroll_delta[2] as f32 * vs,
        );

        let relax = (dt * 2.4).clamp(0.02, 0.45);
        let dissip = self.config.dissipation.powf((dt * 60.0).clamp(0.1, 4.0));
        let adv_scale = dt * self.config.advection_rate;
        let motor_dt = (dt * 3.2).clamp(0.05, 0.85);
        let inv_ext = Vec3::new(1.0 / ext.x, 1.0 / ext.y, 1.0 / ext.z);

        let mut max_spd = 0.0f32;
        let mut sum_spd = 0.0f32;

        for z in 0..CPU_GRID_Z {
            for y in 0..CPU_GRID_Y {
                for x in 0..CPU_GRID_X {
                    let uvw = Vec3::new(
                        (x as f32 + 0.5) / CPU_GRID_X as f32,
                        (y as f32 + 0.5) / CPU_GRID_Y as f32,
                        (z as f32 + 0.5) / CPU_GRID_Z as f32,
                    );
                    let wp = origin + uvw * ext;
                    let g = eval_global_wind(&self.config, wp, self.sim_time);

                    // Account for volume scroll + Semi-Lagrangian backtrace
                    let prev_idx = Self::idx(x, y, z);
                    let cur = self.grid[prev_idx];
                    let prev_v = Vec3::new(cur[0], cur[1], cur[2]);
                    let back_world = wp + shift_world - prev_v * adv_scale;
                    let back_uvw = (back_world - origin) * inv_ext;
                    let mut v = if back_uvw.x >= 0.0
                        && back_uvw.x <= 1.0
                        && back_uvw.y >= 0.0
                        && back_uvw.y <= 1.0
                        && back_uvw.z >= 0.0
                        && back_uvw.z <= 1.0
                    {
                        let s = self.sample_grid_trilinear(back_uvw);
                        Vec3::new(s[0], s[1], s[2]) * dissip
                    } else {
                        g.vel_vec3()
                    };
                    let mut turb = g.turbulence;

                    // Relax toward global ambient + gust target
                    v = v.lerp(g.vel_vec3(), relax);

                    // Inject all active motors with Renard coverage attenuation
                    for m in &self.active_motors {
                        let (mv, mt) = eval_motor_at(m, wp, cell_sz.x, self.sim_time);
                        v += mv * motor_dt;
                        turb += mt;
                    }

                    // Safety clamp
                    let spd = v.length();
                    let final_spd = if spd > 45.0 {
                        v *= 45.0 / spd;
                        45.0
                    } else {
                        spd
                    };
                    max_spd = max_spd.max(final_spd);
                    sum_spd += final_spd;

                    self.grid_scratch[prev_idx] = [v.x, v.y, v.z, turb.clamp(0.0, 20.0)];
                }
            }
        }
        std::mem::swap(&mut self.grid, &mut self.grid_scratch);
        self.max_speed = max_spd;
        self.avg_speed = sum_spd / CPU_GRID_TOTAL as f32;
    }

    fn sample_grid_trilinear(&self, uvw: Vec3) -> [f32; 4] {
        let fx = (uvw.x.clamp(0.0, 1.0) * (CPU_GRID_X as f32 - 1.0)).clamp(0.0, CPU_GRID_X as f32 - 1.0001);
        let fy = (uvw.y.clamp(0.0, 1.0) * (CPU_GRID_Y as f32 - 1.0)).clamp(0.0, CPU_GRID_Y as f32 - 1.0001);
        let fz = (uvw.z.clamp(0.0, 1.0) * (CPU_GRID_Z as f32 - 1.0)).clamp(0.0, CPU_GRID_Z as f32 - 1.0001);

        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(CPU_GRID_X - 1);
        let y1 = (y0 + 1).min(CPU_GRID_Y - 1);
        let z1 = (z0 + 1).min(CPU_GRID_Z - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let lerp4 = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ]
        };

        let c000 = self.grid[Self::idx(x0, y0, z0)];
        let c100 = self.grid[Self::idx(x1, y0, z0)];
        let c010 = self.grid[Self::idx(x0, y1, z0)];
        let c110 = self.grid[Self::idx(x1, y1, z0)];
        let c001 = self.grid[Self::idx(x0, y0, z1)];
        let c101 = self.grid[Self::idx(x1, y0, z1)];
        let c011 = self.grid[Self::idx(x0, y1, z1)];
        let c111 = self.grid[Self::idx(x1, y1, z1)];

        let x00 = lerp4(c000, c100, tx);
        let x10 = lerp4(c010, c110, tx);
        let x01 = lerp4(c001, c101, tx);
        let x11 = lerp4(c011, c111, tx);
        let y0v = lerp4(x00, x10, ty);
        let y1v = lerp4(x01, x11, ty);
        lerp4(y0v, y1v, tz)
    }

    fn sample_analytical(&self, world_pos: Vec3) -> WindSample {
        let mut s = eval_global_wind(&self.config, world_pos, self.sim_time);
        let mut v = s.vel_vec3();
        let mut turb = s.turbulence;
        for m in &self.active_motors {
            let (mv, mt) = eval_motor_at(m, world_pos, self.config.voxel_size, self.sim_time);
            v += mv;
            turb += mt;
        }
        s.velocity = v.to_array();
        s.turbulence = turb;
        s
    }

    /// Unified world-space wind sample: trilinear inside 3D volume, smoothly blended over outer 15% shell
    /// to global analytical wind + motors so there is never a hard seam at volume boundaries.
    pub fn sample_world(&self, world_pos: Vec3) -> WindSample {
        if !self.config.enabled || !world_pos.is_finite() {
            return WindSample::default();
        }
        if self.config.solver_mode == WindSolverMode::AnalyticalFast || !self.initialized {
            return self.sample_analytical(world_pos);
        }

        let origin = self.origin_min();
        let ext = self.volume_extents();
        let uvw = (world_pos - origin) / ext;
        if uvw.x < 0.0 || uvw.x > 1.0 || uvw.y < 0.0 || uvw.y > 1.0 || uvw.z < 0.0 || uvw.z > 1.0 {
            return self.sample_analytical(world_pos);
        }

        let edge = uvw
            .x
            .min(1.0 - uvw.x)
            .min(uvw.y.min(1.0 - uvw.y))
            .min(uvw.z.min(1.0 - uvw.z));
        let blend = smoothstep(0.0, 0.15, edge);

        let g = self.sample_grid_trilinear(uvw);
        if blend >= 0.999 {
            return WindSample {
                velocity: [g[0], g[1], g[2]],
                turbulence: g[3].max(0.0),
                gust: eval_global_gust(&self.config, world_pos, self.sim_time),
            };
        }

        let analytical = self.sample_analytical(world_pos);
        let gv = Vec3::new(g[0], g[1], g[2]);
        let av = analytical.vel_vec3();
        let vel = av.lerp(gv, blend);
        let turb = analytical.turbulence + (g[3] - analytical.turbulence) * blend;
        WindSample {
            velocity: vel.to_array(),
            turbulence: turb.max(0.0),
            gust: analytical.gust,
        }
    }

    pub fn stats(
        &self,
        streak_count: usize,
        gpu_dispatches: u64,
        foliage_entity_count: u32,
        foliage_splat_count: u32,
    ) -> WindFieldStats {
        WindFieldStats {
            enabled: self.config.enabled,
            solver_mode: self.config.solver_mode,
            grid_dims: self.config.grid_dims,
            voxel_size: self.config.voxel_size,
            origin_min: self.origin_min().to_array(),
            volume_extents: self.volume_extents().to_array(),
            global_direction: self.config.global_direction,
            global_speed: self.config.global_speed,
            active_motors: self.active_motors.len(),
            transient_impulses: self.transient_impulses.len(),
            thermal_updrafts: self.thermal_updraft_count,
            max_speed: self.max_speed,
            avg_speed: self.avg_speed,
            streak_count,
            gpu_dispatches,
            foliage_entity_count,
            foliage_splat_count,
        }
    }
}
