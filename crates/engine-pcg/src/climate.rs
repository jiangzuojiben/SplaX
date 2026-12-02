use engine_terrain::generator::{fbm_2d, smoothstep};
use engine_terrain::grid::{HeightfieldGrid, MIN_CELL_SIZE, sanitize_f32};
use glam::Vec2;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Minimum temperature (°C) corresponding to normalized `temperature = 0.0`.
pub const TEMP_MIN_C: f32 = -20.0;
/// Maximum temperature (°C) corresponding to normalized `temperature = 1.0`.
pub const TEMP_MAX_C: f32 = 40.0;

/// Map normalized `[0.0, 1.0]` temperature to Celsius (`-20°C .. +40°C`).
#[inline]
pub fn temp01_to_celsius(t01: f32) -> f32 {
    let t = sanitize_f32(t01, 0.5).clamp(0.0, 1.0);
    TEMP_MIN_C + t * (TEMP_MAX_C - TEMP_MIN_C)
}

/// Macroscopic climate & orographic rain-shadow configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ClimateConfig {
    /// Prevailing horizontal wind direction in local XZ (normalized internally during sweep).
    pub prevailing_wind_xz: [f32; 2],
    /// Baseline sea-level normalized temperature in `[0.0, 1.0]` (`0.58` ≈ `+14.8°C`).
    pub base_temperature: f32,
    /// Temperature drop per unit elevation above reference height (normalized units / world unit).
    pub altitude_lapse_rate: f32,
    /// North-south (`-Z` to `+Z`) normalized temperature gradient across the zone.
    pub latitude_gradient: f32,
    /// Baseline incoming air-mass moisture on the windward boundary (`[0.0, 1.0]`).
    pub moisture_bias: f32,
    /// Strength of orographic precipitation on windward slopes & rain-shadow drying on leeward slopes.
    pub rain_shadow_strength: f32,
    /// World-space radius around water bodies & flowing rivers that boosts soil moisture.
    pub water_moisture_radius: f32,
    /// Deterministic noise seed for macro climate warping.
    pub seed: u32,
}

impl Default for ClimateConfig {
    fn default() -> Self {
        Self {
            prevailing_wind_xz: [1.0, 0.25],
            base_temperature: 0.58,
            altitude_lapse_rate: 0.22,
            latitude_gradient: 0.14,
            moisture_bias: 0.56,
            rain_shadow_strength: 0.55,
            water_moisture_radius: 1.8,
            seed: 1337,
        }
    }
}

impl ClimateConfig {
    /// Return a sanitized copy with all NaN/Inf/degenerate values safely bounded.
    pub fn sanitized(&self) -> Self {
        let wx = sanitize_f32(self.prevailing_wind_xz[0], 1.0);
        let wz = sanitize_f32(self.prevailing_wind_xz[1], 0.0);
        let w = Vec2::new(wx, wz);
        let wind_dir = if w.length_squared() > 1e-6 && w.is_finite() {
            let n = w.normalize();
            [n.x, n.y]
        } else {
            [1.0, 0.0]
        };
        Self {
            prevailing_wind_xz: wind_dir,
            base_temperature: sanitize_f32(self.base_temperature, 0.58).clamp(0.0, 1.0),
            altitude_lapse_rate: sanitize_f32(self.altitude_lapse_rate, 0.22).clamp(0.0, 2.0),
            latitude_gradient: sanitize_f32(self.latitude_gradient, 0.14).clamp(-1.0, 1.0),
            moisture_bias: sanitize_f32(self.moisture_bias, 0.56).clamp(0.0, 1.0),
            rain_shadow_strength: sanitize_f32(self.rain_shadow_strength, 0.55).clamp(0.0, 2.0),
            water_moisture_radius: sanitize_f32(self.water_moisture_radius, 1.8).clamp(0.0, 32.0),
            seed: self.seed,
        }
    }
}

/// 2D row-major climate field aligned 1:1 with a `HeightfieldGrid`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClimateField {
    pub grid_x: u32,
    pub grid_z: u32,
    pub cell_size: f32,
    /// Normalized temperature in `[0.0, 1.0]`, mapping linearly to `-20°C .. +40°C`.
    pub temperature: Vec<f32>,
    /// Normalized moisture in `[0.0, 1.0]`.
    pub moisture: Vec<f32>,
}

impl ClimateField {
    #[inline]
    pub fn world_size_x(&self) -> f32 {
        (self.grid_x.saturating_sub(1) as f32) * sanitize_f32(self.cell_size, 0.16).max(MIN_CELL_SIZE)
    }

    #[inline]
    pub fn world_size_z(&self) -> f32 {
        (self.grid_z.saturating_sub(1) as f32) * sanitize_f32(self.cell_size, 0.16).max(MIN_CELL_SIZE)
    }

    #[inline]
    pub fn origin_x(&self) -> f32 {
        -0.5 * self.world_size_x()
    }

    #[inline]
    pub fn origin_z(&self) -> f32 {
        -0.5 * self.world_size_z()
    }

    #[inline]
    pub fn idx(&self, ix: u32, iz: u32) -> usize {
        if self.grid_x == 0 || self.grid_z == 0 {
            return 0;
        }
        let x = ix.min(self.grid_x - 1) as usize;
        let z = iz.min(self.grid_z - 1) as usize;
        z * (self.grid_x as usize) + x
    }

    /// Return cell temperature in Celsius (`-20°C .. +40°C`), clamped and bounds-safe.
    pub fn temp_celsius(&self, ix: u32, iz: u32) -> f32 {
        if self.grid_x == 0 || self.grid_z == 0 || self.temperature.is_empty() {
            return temp01_to_celsius(0.5);
        }
        let i = self.idx(ix, iz).min(self.temperature.len() - 1);
        temp01_to_celsius(self.temperature[i])
    }

    /// Bilinearly sample `(temperature01, moisture01)` in terrain-local XZ coordinates.
    /// Completely NaN/Inf/empty-slice safe; outputs are always finite and clamped to `[0.0, 1.0]`.
    pub fn sample(&self, lx: f32, lz: f32) -> (f32, f32) {
        let expected = (self.grid_x as usize).saturating_mul(self.grid_z as usize);
        if self.grid_x == 0
            || self.grid_z == 0
            || self.temperature.len() < expected
            || self.moisture.len() < expected
        {
            return (0.5, 0.5);
        }
        if self.grid_x == 1 || self.grid_z == 1 {
            let t = sanitize_f32(self.temperature[0], 0.5).clamp(0.0, 1.0);
            let m = sanitize_f32(self.moisture[0], 0.5).clamp(0.0, 1.0);
            return (t, m);
        }

        let cs = sanitize_f32(self.cell_size, 0.16).max(MIN_CELL_SIZE);
        let x = sanitize_f32(lx, 0.0);
        let z = sanitize_f32(lz, 0.0);
        let fx = ((x - self.origin_x()) / cs).clamp(0.0, (self.grid_x - 1) as f32);
        let fz = ((z - self.origin_z()) / cs).clamp(0.0, (self.grid_z - 1) as f32);

        let ix = (fx.floor() as u32).min(self.grid_x - 2);
        let iz = (fz.floor() as u32).min(self.grid_z - 2);
        let u = (fx - ix as f32).clamp(0.0, 1.0);
        let v = (fz - iz as f32).clamp(0.0, 1.0);

        let i00 = self.idx(ix, iz);
        let i10 = self.idx(ix + 1, iz);
        let i01 = self.idx(ix, iz + 1);
        let i11 = self.idx(ix + 1, iz + 1);

        let bilerp = |buf: &[f32]| -> f32 {
            let a00 = sanitize_f32(buf[i00], 0.5);
            let a10 = sanitize_f32(buf[i10], 0.5);
            let a01 = sanitize_f32(buf[i01], 0.5);
            let a11 = sanitize_f32(buf[i11], 0.5);
            let top = a00 + (a10 - a00) * u;
            let bot = a01 + (a11 - a01) * u;
            sanitize_f32(top + (bot - top) * v, 0.5).clamp(0.0, 1.0)
        };

        (bilerp(&self.temperature), bilerp(&self.moisture))
    }
}

/// Generate a deterministic macroscopic `ClimateField` from a `HeightfieldGrid` and `ClimateConfig`:
/// 1. Temperature: latitude gradient + low-frequency warp noise - altitude lapse rate;
/// 2. Moisture: upwind-to-downwind orographic rain-shadow sweep along `prevailing_wind_xz`;
/// 3. Riparian/coastal moisture boost via O(N) 2-pass Chamfer distance transform from water/rivers.
pub fn generate_climate_field(grid: &HeightfieldGrid, cfg: &ClimateConfig) -> ClimateField {
    let c = cfg.sanitized();
    let gx = grid.grid_x as usize;
    let gz = grid.grid_z as usize;
    let len = gx.saturating_mul(gz);
    if len == 0 {
        return ClimateField {
            grid_x: grid.grid_x,
            grid_z: grid.grid_z,
            cell_size: grid.cell_size,
            temperature: Vec::new(),
            moisture: Vec::new(),
        };
    }

    let ref_h = grid.water_level.filter(|w| w.is_finite()).unwrap_or(0.0);
    let mut temperature = vec![0.5f32; len];

    // 1. Temperature pass (latitude + warp noise - elevation lapse rate)
    for iz in 0..grid.grid_z {
        let lat_norm = if grid.grid_z > 1 {
            (iz as f32 / (grid.grid_z - 1) as f32) * 2.0 - 1.0
        } else {
            0.0
        };
        for ix in 0..grid.grid_x {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let h = grid.height_at_vertex(ix, iz);
            let elev = (h - ref_h).clamp(-4.0, 32.0);
            let warp = fbm_2d(
                lx * 0.14 + 3.1,
                lz * 0.14 - 5.7,
                3,
                c.seed.wrapping_add(313),
            ) * 0.06;
            let t01 = (c.base_temperature
                - lat_norm * c.latitude_gradient * 0.5
                - elev * c.altitude_lapse_rate
                + warp)
                .clamp(0.0, 1.0);
            temperature[grid.idx(ix, iz)] = t01;
        }
    }

    // 2. Moisture pass: upwind-to-downwind 1D/2D Rain Shadow sweep along prevailing wind
    let wind = Vec2::new(c.prevailing_wind_xz[0], c.prevailing_wind_xz[1]);
    let ax = wind.x.abs();
    let az = wind.y.abs();
    let wsum = (ax + az).max(1e-5);
    let px = ax / wsum;
    let pz = az / wsum;

    let step_x: i32 = if wind.x >= 0.0 { 1 } else { -1 };
    let step_z: i32 = if wind.y >= 0.0 { 1 } else { -1 };

    let mut air_moisture = vec![c.moisture_bias; len];
    let mut moisture = vec![c.moisture_bias; len];

    // Recharge rate gently recovers moisture over flat leeward plains without erasing rain shadow
    let recharge_rate = (0.014 * grid.cell_size).clamp(0.001, 0.04);

    for z_ord in 0..gz {
        let iz = if step_z > 0 { z_ord } else { gz - 1 - z_ord };
        let prev_iz = iz as i32 - step_z;
        let has_prev_z = prev_iz >= 0 && (prev_iz as usize) < gz;

        for x_ord in 0..gx {
            let ix = if step_x > 0 { x_ord } else { gx - 1 - x_ord };
            let prev_ix = ix as i32 - step_x;
            let has_prev_x = prev_ix >= 0 && (prev_ix as usize) < gx;

            let idx = iz * gx + ix;
            let h_here = grid.height_at_vertex(ix as u32, iz as u32);

            let (air_in, h_in) = match (has_prev_x, has_prev_z) {
                (true, true) => {
                    let ix_p = prev_ix as usize;
                    let iz_p = prev_iz as usize;
                    let i_px = iz * gx + ix_p;
                    let i_pz = iz_p * gx + ix;
                    let am = air_moisture[i_px] * px + air_moisture[i_pz] * pz;
                    let hm = grid.height_at_vertex(ix_p as u32, iz as u32) * px
                        + grid.height_at_vertex(ix as u32, iz_p as u32) * pz;
                    (am, hm)
                }
                (true, false) => {
                    let ix_p = prev_ix as usize;
                    let i_px = iz * gx + ix_p;
                    let am = air_moisture[i_px] * px + c.moisture_bias * pz;
                    let hm = grid.height_at_vertex(ix_p as u32, iz as u32) * px + h_here * pz;
                    (am, hm)
                }
                (false, true) => {
                    let iz_p = prev_iz as usize;
                    let i_pz = iz_p * gx + ix;
                    let am = c.moisture_bias * px + air_moisture[i_pz] * pz;
                    let hm = h_here * px + grid.height_at_vertex(ix as u32, iz_p as u32) * pz;
                    (am, hm)
                }
                (false, false) => (c.moisture_bias, h_here),
            };

            let dh = h_here - h_in;
            let (ground_m, air_out) = if dh > 0.0 {
                // Windward slope: rising air condenses proportionally to available moisture,
                // depositing orographic rain on the windward face while depleting downwind air.
                let condense_frac = 1.0 - (-dh * c.rain_shadow_strength * 0.48).exp();
                let condensed = (air_in * condense_frac).clamp(0.0, air_in);
                let orographic_boost = condensed * 1.45;
                let gm = (air_in + orographic_boost).clamp(0.0, 1.0);
                let ao = (air_in - condensed).clamp(0.04, 1.0);
                (gm, ao)
            } else {
                // Leeward slope / plain: dry descending Foehn air casts a rain shadow, slowly recharging.
                let descent = (-dh).min(4.0);
                let foehn_dry = (descent * c.rain_shadow_strength * 0.08).min(0.22);
                let gm = (air_in - foehn_dry).clamp(0.0, 1.0);
                let target_air = c.moisture_bias * 0.72;
                let ao = (air_in + (target_air - air_in).max(0.0) * recharge_rate).clamp(0.04, 1.0);
                (gm, ao)
            };

            let (lx, lz) = grid.vertex_local_xz(ix as u32, iz as u32);
            let subtle_noise = fbm_2d(
                lx * 0.18 - 11.4,
                lz * 0.18 + 7.2,
                2,
                c.seed.wrapping_add(907),
            ) * 0.04;

            air_moisture[idx] = air_out;
            moisture[idx] = (ground_m + subtle_noise).clamp(0.0, 1.0);
        }
    }

    // 3. Water & river proximity moisture boost via fast O(N) 2-pass Euclidean/Chamfer distance transform
    let mut dist = vec![f32::INFINITY; len];
    let mut has_any_wet = false;
    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let idx = grid.idx(ix, iz);
            let h = grid.height_at_vertex(ix, iz);
            let f = grid.flow[idx];
            let has_flow = f[0].is_finite() && f[1].is_finite() && (f[0] * f[0] + f[1] * f[1]) > 1e-4;
            let below_water = grid
                .water_level
                .filter(|w| w.is_finite())
                .is_some_and(|wl| h <= wl + 0.02);
            if has_flow || below_water {
                dist[idx] = 0.0;
                has_any_wet = true;
            }
        }
    }

    if has_any_wet && c.water_moisture_radius > 1e-3 {
        const DIAG: f32 = std::f32::consts::SQRT_2;
        // Forward pass
        for iz in 0..gz {
            for ix in 0..gx {
                let idx = iz * gx + ix;
                let mut d = dist[idx];
                if ix > 0 {
                    d = d.min(dist[idx - 1] + 1.0);
                }
                if iz > 0 {
                    d = d.min(dist[idx - gx] + 1.0);
                    if ix > 0 {
                        d = d.min(dist[idx - gx - 1] + DIAG);
                    }
                    if ix + 1 < gx {
                        d = d.min(dist[idx - gx + 1] + DIAG);
                    }
                }
                dist[idx] = d;
            }
        }
        // Backward pass
        for iz in (0..gz).rev() {
            for ix in (0..gx).rev() {
                let idx = iz * gx + ix;
                let mut d = dist[idx];
                if ix + 1 < gx {
                    d = d.min(dist[idx + 1] + 1.0);
                }
                if iz + 1 < gz {
                    d = d.min(dist[idx + gx] + 1.0);
                    if ix + 1 < gx {
                        d = d.min(dist[idx + gx + 1] + DIAG);
                    }
                    if ix > 0 {
                        d = d.min(dist[idx + gx - 1] + DIAG);
                    }
                }
                dist[idx] = d;
            }
        }

        let radius = c.water_moisture_radius;
        for i in 0..len {
            let dw = dist[i] * grid.cell_size;
            if dw <= 1e-5 {
                moisture[i] = moisture[i].max(0.94);
            } else if dw < radius {
                let boost = (1.0 - smoothstep(0.0, radius, dw)) * 0.55;
                moisture[i] = (moisture[i] + boost).clamp(0.0, 1.0);
            }
        }
    }

    ClimateField {
        grid_x: grid.grid_x,
        grid_z: grid.grid_z,
        cell_size: grid.cell_size,
        temperature,
        moisture,
    }
}
