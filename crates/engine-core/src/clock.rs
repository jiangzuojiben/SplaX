/// Fixed-timestep simulation accumulator decoupling physics/gameplay ticks from variable render FPS.
#[derive(Clone, Debug)]
pub struct FixedTimestep {
    pub fixed_dt: f32,
    pub max_ticks_per_frame: u32,
    pub accumulator: f32,
    pub tick_count: u64,
    pub sim_time: f32,
}

impl FixedTimestep {
    pub fn new(hz: f32) -> Self {
        Self {
            fixed_dt: 1.0 / hz.max(1.0),
            max_ticks_per_frame: 4,
            accumulator: 0.0,
            tick_count: 0,
            sim_time: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.accumulator = 0.0;
        self.tick_count = 0;
        self.sim_time = 0.0;
    }

    /// Accumulate clamped frame delta and return how many fixed ticks should run this frame.
    pub fn accumulate(&mut self, frame_dt: f32) -> u32 {
        let clamped = frame_dt.clamp(0.0, 0.1);
        self.accumulator += clamped;
        let mut ticks = 0u32;
        while self.accumulator >= self.fixed_dt && ticks < self.max_ticks_per_frame {
            self.accumulator -= self.fixed_dt;
            self.tick_count += 1;
            self.sim_time += self.fixed_dt;
            ticks += 1;
        }
        if ticks == self.max_ticks_per_frame && self.accumulator > self.fixed_dt {
            self.accumulator = 0.0;
        }
        ticks
    }

    /// Advance exactly `n` deterministic ticks (for Pause+Step and headless Agent CLI).
    pub fn step_exact(&mut self, n: u32, dt_override: Option<f32>) -> f32 {
        let dt = dt_override.unwrap_or(self.fixed_dt).max(1e-5);
        self.tick_count += n as u64;
        self.sim_time += dt * n as f32;
        dt
    }

    pub fn alpha(&self) -> f32 {
        (self.accumulator / self.fixed_dt).clamp(0.0, 1.0)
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
}
