/// Result of advancing a `FixedTimestep` accumulator by one render frame.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AccumulateResult {
    pub ticks: u32,
    pub accepted_dt: f64,
    pub dropped_backlog: bool,
}

/// Fixed-timestep simulation accumulator decoupling physics/gameplay ticks from variable render FPS.
#[derive(Clone, Debug)]
pub struct FixedTimestep {
    pub fixed_dt: f32,
    pub max_ticks_per_frame: u32,
    pub accumulator: f32,
    pub tick_count: u64,
    pub sim_time: f32,
    /// Authoritative `f64` simulation time source (synced to `sim_time: f32`) so high-FPS camera
    /// time ledgers share the exact same monotonic clock without f32 drift.
    pub sim_time_f64: f64,
    /// Authoritative `f64` sub-tick remainder (synced to `accumulator: f32`).
    pub accumulator_f64: f64,
}

impl FixedTimestep {
    pub fn new(hz: f32) -> Self {
        Self {
            fixed_dt: 1.0 / hz.max(1.0),
            max_ticks_per_frame: 4,
            accumulator: 0.0,
            tick_count: 0,
            sim_time: 0.0,
            sim_time_f64: 0.0,
            accumulator_f64: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.accumulator = 0.0;
        self.tick_count = 0;
        self.sim_time = 0.0;
        self.sim_time_f64 = 0.0;
        self.accumulator_f64 = 0.0;
    }

    /// Authoritative continuous simulation time (`sim_time_f64 + accumulator_f64`) accepted so far.
    #[inline]
    pub fn continuous_time_f64(&self) -> f64 {
        self.sim_time_f64 + self.accumulator_f64
    }

    /// Accumulate clamped frame delta and return `(ticks, accepted_dt, dropped_backlog)`.
    pub fn accumulate_detailed(&mut self, frame_dt: f32) -> AccumulateResult {
        let clamped = if frame_dt.is_finite() {
            (frame_dt as f64).clamp(0.0, 0.1)
        } else {
            0.0
        };
        let fixed_dt = self.fixed_dt as f64;
        self.accumulator_f64 += clamped;
        let mut ticks = 0u32;
        while self.accumulator_f64 >= fixed_dt && ticks < self.max_ticks_per_frame {
            self.accumulator_f64 -= fixed_dt;
            self.tick_count += 1;
            self.sim_time_f64 += fixed_dt;
            ticks += 1;
        }
        let mut dropped_backlog = false;
        if ticks == self.max_ticks_per_frame && self.accumulator_f64 > fixed_dt {
            self.accumulator_f64 = 0.0;
            dropped_backlog = true;
        }
        self.accumulator = self.accumulator_f64 as f32;
        self.sim_time = self.sim_time_f64 as f32;
        AccumulateResult {
            ticks,
            accepted_dt: clamped,
            dropped_backlog,
        }
    }

    /// Accumulate clamped frame delta and return how many fixed ticks should run this frame.
    pub fn accumulate(&mut self, frame_dt: f32) -> u32 {
        self.accumulate_detailed(frame_dt).ticks
    }

    /// Advance exactly `n` deterministic ticks (for Pause+Step and headless Agent CLI).
    pub fn step_exact(&mut self, n: u32, dt_override: Option<f32>) -> f32 {
        let dt = dt_override.unwrap_or(self.fixed_dt).max(1e-5);
        self.tick_count += n as u64;
        self.sim_time_f64 += (dt as f64) * (n as f64);
        self.sim_time = self.sim_time_f64 as f32;
        dt
    }

    pub fn alpha(&self) -> f32 {
        ((self.accumulator_f64 / (self.fixed_dt as f64)) as f32).clamp(0.0, 1.0)
    }
}

impl Default for FixedTimestep {
    fn default() -> Self {
        Self::new(60.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_timestep_accumulates_and_clamps() {
        let mut clock = FixedTimestep::new(60.0);
        assert_eq!(clock.accumulate(0.010), 0);
        assert_eq!(clock.accumulate(0.010), 1);
        assert_eq!(clock.tick_count, 1);
        // Spiral of death clamp
        assert_eq!(clock.accumulate(5.0), 4);
    }

    #[test]
    fn fixed_timestep_f64_ledger_pause_dropped_backlog_and_144hz_curve() {
        // 1. 60Hz fixed + 240Hz render + time_scale=0.5: 8 frames accept exactly 16.6667ms total.
        let mut clk = FixedTimestep::new(60.0);
        let time_scale = 0.5f32;
        let mut total_ticks = 0;
        for _ in 0..8 {
            let r = clk.accumulate_detailed((1.0 / 240.0) * time_scale);
            total_ticks += r.ticks;
        }
        assert_eq!(total_ticks, 1);
        assert!(
            (clk.continuous_time_f64() - (1.0 / 60.0)).abs() < 1e-6,
            "continuous_time_f64={}",
            clk.continuous_time_f64()
        );

        // 2. Pause/resume 12ms + 5ms = 17ms total (accumulator preserved across pause/step_exact).
        let mut clk2 = FixedTimestep::new(60.0);
        let mut cam_clock = 0.0f64;
        let r0 = clk2.accumulate_detailed(0.012);
        assert_eq!(r0.ticks, 0);
        let dt0 = (clk2.continuous_time_f64() - cam_clock).max(0.0);
        cam_clock += dt0;
        // During pause no accumulate runs, accumulator_f64 stays 0.012
        assert!((clk2.accumulator_f64 - 0.012).abs() < 1e-6);
        let r1 = clk2.accumulate_detailed(0.005);
        assert_eq!(r1.ticks, 1);
        let step_end = clk2.sim_time_f64;
        let dt_step = (step_end - cam_clock).max(0.0);
        cam_clock = cam_clock.max(step_end);
        let dt_tail = (clk2.continuous_time_f64() - cam_clock).max(0.0);
        cam_clock += dt_tail;
        assert!(
            (cam_clock - 0.017).abs() < 1e-6 && ((dt0 + dt_step + dt_tail) - 0.017).abs() < 1e-6,
            "12+5ms total camera advancement must equal 17ms, got {}",
            cam_clock
        );

        // 3. Dropped surface scenario: 12ms (0 ticks) + 5ms (1 tick, dropped render) + 10ms (0 ticks) => 27ms total.
        let mut clk3 = FixedTimestep::new(60.0);
        let mut cc3 = 0.0f64;
        let _ = clk3.accumulate_detailed(0.012);
        let a0 = (clk3.continuous_time_f64() - cc3).max(0.0);
        cc3 += a0;
        let r_mid = clk3.accumulate_detailed(0.005);
        assert_eq!(r_mid.ticks, 1);
        // Surface dropped: fixed tick didn't render, next frame arrives with 10ms (total 27ms)
        let r_next = clk3.accumulate_detailed(0.010);
        assert_eq!(r_next.ticks, 0);
        let a1 = (clk3.continuous_time_f64() - cc3).max(0.0);
        cc3 += a1;
        assert!(
            (cc3 - 0.027).abs() < 1e-6 && ((a0 + a1) - 0.027).abs() < 1e-6,
            "12+5+10ms must advance camera by exactly 27ms, got {}",
            cc3
        );

        // 4. 144Hz first 3 frames => 3/144 ≈ 20.833ms monotonically.
        let mut clk4 = FixedTimestep::new(60.0);
        let mut cc4 = 0.0f64;
        let mut per_frame = Vec::new();
        for _ in 0..3 {
            let _ = clk4.accumulate_detailed(1.0 / 144.0);
            let d = (clk4.continuous_time_f64() - cc4).max(0.0);
            cc4 += d;
            per_frame.push(d);
        }
        assert!(per_frame.iter().all(|&d| (d - (1.0 / 144.0)).abs() < 1e-6));
        assert!((cc4 - (3.0 / 144.0)).abs() < 1e-6);

        // 5. Backlog drop sets dropped_backlog = true.
        let mut clk5 = FixedTimestep::new(60.0);
        let r5 = clk5.accumulate_detailed(5.0);
        assert_eq!(r5.ticks, 4);
        assert!(r5.dropped_backlog);
    }
}
