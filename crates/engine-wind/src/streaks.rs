use crate::solver_cpu::WindFieldState;
use glam::Vec3;

/// Stylized Ghost-of-Tsushima flowing air ribbon advected through the 3D Wind Field.
#[derive(Clone, Debug)]
pub struct WindStreakLine {
    pub points: Vec<Vec3>,
    pub age: f32,
    pub lifetime: f32,
    pub width: f32,
}

impl WindStreakLine {
    /// Smooth fade-in and fade-out alpha envelope `[0..1]`.
    pub fn alpha(&self) -> f32 {
        let t = (self.age / self.lifetime.max(0.1)).clamp(0.0, 1.0);
        let fade_in = (t / 0.18).clamp(0.0, 1.0);
        let fade_out = ((1.0 - t) / 0.25).clamp(0.0, 1.0);
        fade_in * fade_out
    }
}

#[derive(Clone, Copy, Debug)]
struct StreakRng(u32);

impl StreakRng {
    fn new(seed: u32) -> Self {
        Self(seed.max(1))
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

/// Manages stylized wind-streak ribbons flowing visibly through the active 3D wind volume.
#[derive(Clone, Debug)]
pub struct WindStreakTracker {
    pub lines: Vec<WindStreakLine>,
    rng: StreakRng,
    sample_accum: f32,
}

impl Default for WindStreakTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl WindStreakTracker {
    pub const MAX_POINTS_PER_STREAK: usize = 14;

    pub fn new() -> Self {
        Self {
            lines: Vec::new(),
            rng: StreakRng::new(0x5749_4E44),
            sample_accum: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.lines.clear();
        self.rng = StreakRng::new(0x5749_4E44);
        self.sample_accum = 0.0;
    }

    /// Advance all active wind streaks along `wind.sample_world(...)`, spawning & recycling up to `target_count`.
    pub fn step(&mut self, wind: &WindFieldState, focus_pos: Vec3, dt: f32) {
        if !wind.config.enabled || !wind.config.show_wind_streaks || wind.config.streak_count == 0 {
            self.lines.clear();
            return;
        }
        let dt = if dt.is_finite() { dt.clamp(0.0, 0.1) } else { 0.0 };
        if dt <= 0.0 {
            return;
        }

        let target_count = (wind.config.streak_count as usize).min(64);
        self.sample_accum += dt;
        let record_pt = self.sample_accum >= 0.035;
        if record_pt {
            self.sample_accum = 0.0;
        }

        // Advance existing streaks
        for line in &mut self.lines {
            line.age += dt;
            if let Some(&head) = line.points.last() {
                let s = wind.sample_world(head);
                let vel = s.vel_vec3();
                // Ensure subtle forward drift even in calm spots so streaks feel breezy
                let spd = vel.length();
                let step_v = if spd > 0.25 {
                    vel * 0.65
                } else {
                    Vec3::from(wind.config.global_direction).normalize_or_zero() * 1.2
                };
                let next_head = head + step_v * dt;
                if record_pt {
                    line.points.push(next_head);
                    if line.points.len() > Self::MAX_POINTS_PER_STREAK {
                        line.points.remove(0);
                    }
                } else if let Some(last) = line.points.last_mut() {
                    *last = next_head;
                }
            }
        }
        self.lines.retain(|l| l.age < l.lifetime);

        // Respawn up to target_count around focus_pos upwind hemisphere
        let spawn_radius = (wind.volume_extents().x.min(wind.volume_extents().z) * 0.42).clamp(3.0, 12.0);
        let upwind = -Vec3::from(wind.config.global_direction).normalize_or_zero();
        while self.lines.len() < target_count {
            let ox = self.rng.range(-spawn_radius, spawn_radius);
            let oy = self.rng.range(0.35, (wind.volume_extents().y * 0.55).clamp(1.5, 6.5));
            let oz = self.rng.range(-spawn_radius, spawn_radius);
            let base = if focus_pos.is_finite() {
                focus_pos
            } else {
                Vec3::ZERO
            };
            let start = base + Vec3::new(ox, oy, oz) + upwind * (spawn_radius * 0.35);
            let s0 = wind.sample_world(start).vel_vec3();
            let dir0 = if s0.length_squared() > 0.05 {
                s0.normalize()
            } else {
                Vec3::from(wind.config.global_direction).normalize_or_zero()
            };
            // Seed 3 initial points so newly spawned streaks appear immediately without popping
            let pts = vec![
                start - dir0 * 0.22,
                start - dir0 * 0.11,
                start,
            ];
            let lifetime = self.rng.range(1.4, 2.8);
            let width = self.rng.range(0.028, 0.055);
            self.lines.push(WindStreakLine {
                points: pts,
                age: self.rng.range(0.0, 0.35),
                lifetime,
                width,
            });
        }
        self.lines.truncate(target_count);
    }
}
