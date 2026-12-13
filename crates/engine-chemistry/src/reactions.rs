use crate::events::{ChemistryEvent, ChemistryEventKind};
use crate::field::{ChemCell, EnvironmentFieldGrid, MAX_TEMP_C, sanitize_f32};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// Maximum deduplicated reaction events emitted by a single `step_environment_field` call.
pub const MAX_EVENTS_PER_STEP: usize = 64;
/// Upper bound on total simulated delta time processed in a single step (prevents stalls on huge `dt`).
const MAX_STEP_DT: f32 = 4.0;
/// Hard cap on substeps per call.
const MAX_SUBSTEPS: u32 = 128;
/// Multi-hop wave iterations per substep for rapid electrical conduction across wet/metal bridges.
const CHARGE_WAVE_ITERS: u32 = 4;

const NEIGHBORS_8: [(i32, i32, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::FRAC_1_SQRT_2),
    (1, -1, std::f32::consts::FRAC_1_SQRT_2),
    (-1, 1, std::f32::consts::FRAC_1_SQRT_2),
    (1, 1, std::f32::consts::FRAC_1_SQRT_2),
];

/// Summary output returned by `step_environment_field`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StepChemistryOutput {
    pub events: Vec<ChemistryEvent>,
    pub active_burn_cells: u32,
    pub active_frost_cells: u32,
    pub active_charge_cells: u32,
    pub max_temp_c: f32,
    pub total_updraft: f32,
    /// True if any cell state changed during this step (allows callers to skip idle GPU uploads).
    #[serde(default)]
    pub changed: bool,
}

/// Advance the persistent 8-channel environment field by `dt` seconds using fixed-substep
/// double-buffered cellular diffusion and BotW/Noita/Ink Studio elemental reactions.
pub fn step_environment_field(grid: &mut EnvironmentFieldGrid, dt: f32) -> StepChemistryOutput {
    // Sanitize config & internal buffers in case callers mutated public fields directly.
    grid.config = grid.config.sanitized();
    let expected_len = grid.cell_count();
    if grid.cells.len() != expected_len {
        let ambient = ChemCell::ambient(grid.config.ambient_temp_c);
        grid.cells.resize(expected_len, ambient);
    }
    if grid.conductive_mask.len() != expected_len {
        grid.conductive_mask.resize(expected_len, 0);
    }
    if grid.updraft_y.len() != expected_len {
        grid.updraft_y.resize(expected_len, 0.0);
    }
    if grid.local_wind_xz.len() != expected_len {
        grid.local_wind_xz.resize(expected_len, [0.0, 0.0]);
    }

    if !dt.is_finite() || dt <= 0.0 {
        return finalize_and_summarize(grid, Vec::new(), false);
    }

    let clamped_dt = dt.min(MAX_STEP_DT);
    let max_sub = grid.config.max_substep_dt.max(1.0 / 240.0);
    let substeps = ((clamped_dt / max_sub).ceil() as u32).clamp(1, MAX_SUBSTEPS);
    let h = clamped_dt / (substeps as f32);

    // Reuse persistent scratch buffers owned by `EnvironmentFieldGrid` (zero allocations per tick!).
    let mut scratch = std::mem::take(&mut grid.scratch);
    if scratch.prev_cells.len() != expected_len {
        scratch.prev_cells.resize(expected_len, ChemCell::default());
    }
    if scratch.next_cells.len() != expected_len {
        scratch.next_cells.resize(expected_len, ChemCell::default());
    }
    let mut raw_events: Vec<ChemistryEvent> = Vec::new();
    let mut any_changed = false;

    for _ in 0..substeps {
        let sub_changed = step_substep(
            grid,
            h,
            &mut scratch.prev_cells,
            &mut scratch.next_cells,
            &mut scratch.charge_a,
            &mut scratch.charge_b,
            &mut raw_events,
        );
        any_changed |= sub_changed;
    }

    grid.scratch = scratch;
    grid.sim_time = sanitize_f32(grid.sim_time + clamped_dt, 0.0);
    grid.step_count = grid.step_count.saturating_add(1);

    let min_sep = (grid.config.cell_size * 2.5).max(0.5);
    let events = deduplicate_events(raw_events, min_sep, MAX_EVENTS_PER_STEP);
    finalize_and_summarize(grid, events, any_changed)
}

fn step_substep(
    grid: &mut EnvironmentFieldGrid,
    h: f32,
    prev_cells: &mut [ChemCell],
    next_cells: &mut Vec<ChemCell>,
    charge_a: &mut Vec<f32>,
    charge_b: &mut Vec<f32>,
    raw_events: &mut Vec<ChemistryEvent>,
) -> bool {
    let cfg = grid.config.clone();
    let gx = cfg.grid_x as i32;
    let gz = cfg.grid_z as i32;
    let gxu = cfg.grid_x as usize;
    let cs = cfg.cell_size;
    let ox = grid.origin_x();
    let oz = grid.origin_z();

    // Sanitize incoming state into double-buffer snapshot `prev_cells`.
    for (dst, src) in prev_cells.iter_mut().zip(grid.cells.iter()) {
        *dst = src.sanitized();
    }

    let wind_damp = (-1.8 * h).exp();
    let mut any_active_charge = false;
    let mut any_propagatable_charge = false;
    let mut any_changed = false;

    // ── Pass 1: Heat Diffusion, Wind-Advected Fire, Combustion, Water/Steam, Frost/Melt, Ecology ──
    for iz in 0..gz {
        for ix in 0..gx {
            let i = (iz as usize) * gxu + (ix as usize);
            let p = prev_cells[i];
            let mut c = p;
            let pos_xz = [ox + (ix as f32) * cs, oz + (iz as f32) * cs];

            // Effective wind at this cell = global base wind + transient local gust
            let lw = grid.local_wind_xz[i];
            let wx = sanitize_f32(cfg.base_wind_xz[0] + lw[0], 0.0);
            let wz = sanitize_f32(cfg.base_wind_xz[1] + lw[1], 0.0);
            let w_mag = wx.hypot(wz);
            let (w_dir_x, w_dir_z, wind_factor) = if w_mag > 1e-4 {
                (wx / w_mag, wz / w_mag, (w_mag / 2.0).clamp(0.0, 1.5))
            } else {
                (0.0, 0.0, 0.0)
            };

            // 1. 8-Neighbor Heat Conduction & Wind-Advected Fire Spread
            // Note: flow_dir = (-dx, -dz) points FROM neighbor TO current cell `i`,
            // so downwind cells receive boosted heat/fire flux when dot(flow_dir, wind_dir) > 0!
            let mut temp_w_sum = 0.0f32;
            let mut temp_val_sum = 0.0f32;
            let mut fire_flux = 0.0f32;

            for &(dx, dz, inv_dist) in &NEIGHBORS_8 {
                let nx = ix + dx;
                let nz = iz + dz;
                if nx < 0 || nx >= gx || nz < 0 || nz >= gz {
                    continue;
                }
                let ni = (nz as usize) * gxu + (nx as usize);
                let nb = prev_cells[ni];

                let flow_x = -(dx as f32) * inv_dist;
                let flow_z = -(dz as f32) * inv_dist;
                let align = flow_x * w_dir_x + flow_z * w_dir_z;
                let dir_w = (1.0 + cfg.wind_advection * wind_factor * align).clamp(0.05, 3.5);
                let w = inv_dist * dir_w;

                temp_w_sum += w;
                temp_val_sum += w * nb.temperature;

                if nb.burn > 0.01 {
                    fire_flux += w * nb.burn * (1.0 + 0.8 * nb.oil);
                }
            }

            if temp_w_sum > 1e-6 {
                let t_avg = temp_val_sum / temp_w_sum;
                // Convex blend guarantees maximum-principle stability (zero overshoot)
                c.temperature += (t_avg - p.temperature) * (0.45 * h).clamp(0.0, 0.45);
            }

            let norm_fire_flux = fire_flux / 6.0;
            if norm_fire_flux > 0.0 {
                c.temperature += norm_fire_flux * cfg.fire_spread_rate * 260.0 * h;
                c.moisture = (c.moisture - norm_fire_flux * 0.22 * h).max(0.0);
            }

            // Ambient thermal relaxation (ice/frost has latent thermal inertia; active fire cools slowly)
            let cool_scale = if c.burn > 0.05 {
                0.15
            } else if c.frost > 0.20 {
                0.30
            } else {
                1.0
            };
            let cool_alpha = (cfg.cooling_rate * cool_scale * h).clamp(0.0, 0.90);
            c.temperature += (cfg.ambient_temp_c - c.temperature) * cool_alpha;

            // 2. Combustion & Oil Flash
            let combustible = c.fuel + c.oil * 1.4;
            if c.temperature >= cfg.ignition_temp_c && c.moisture < 0.45 && combustible > 0.04 {
                if c.oil > 0.15 {
                    c.burn = (c.burn + 2.8 * h).min(1.0);
                    c.temperature = c.temperature.max(520.0).min(MAX_TEMP_C);
                    if p.burn <= 0.08 || p.temperature < 480.0 {
                        raw_events.push(ChemistryEvent::new(
                            ChemistryEventKind::OilFlash,
                            pos_xz,
                            cs * 2.5,
                            (0.65 + 0.35 * c.oil).min(1.0),
                        ));
                    }
                } else {
                    c.burn = (c.burn + 1.4 * h).min(1.0);
                    let target_t = 340.0 + 180.0 * c.burn;
                    if c.temperature < target_t {
                        c.temperature += (target_t - c.temperature) * (1.8 * h).clamp(0.0, 0.85);
                    }
                    if p.burn <= 0.08 && c.burn >= 0.08 {
                        raw_events.push(ChemistryEvent::new(
                            ChemistryEventKind::Ignited,
                            pos_xz,
                            cs * 1.5,
                            c.burn.max(0.3),
                        ));
                    }
                }
            }

            // Active combustion consumption & char accumulation
            let can_sustain_fire = combustible > 0.001 && c.moisture < 0.45;
            if c.burn > 0.0 {
                if can_sustain_fire && c.burn > 0.01 {
                    let oil_burn = c.oil.min(0.45 * c.burn * h);
                    c.oil = (c.oil - oil_burn).max(0.0);

                    let fuel_burn = c.fuel.min(0.18 * c.burn * h);
                    c.fuel = (c.fuel - fuel_burn).max(0.0);

                    let ash_gain = fuel_burn * 1.35 + oil_burn * 0.65;
                    let prev_char = c.char_ash;
                    c.char_ash = (c.char_ash + ash_gain).min(1.0);
                    if prev_char < 0.50 && c.char_ash >= 0.50 {
                        raw_events.push(ChemistryEvent::new(
                            ChemistryEventKind::Charred,
                            pos_xz,
                            cs * 1.2,
                            c.char_ash,
                        ));
                    }

                    let flame_temp = if c.oil > 0.05 { 520.0 } else { 320.0 };
                    if c.temperature < flame_temp {
                        c.temperature +=
                            (flame_temp - c.temperature) * (1.2 * h).clamp(0.0, 0.60);
                    }
                    c.moisture = (c.moisture - 0.35 * c.burn * h).max(0.0);
                } else if c.moisture < 0.35 {
                    // Fuel exhausted or sub-threshold ember: decay cleanly to exact 0.0
                    c.burn = (c.burn - 1.6 * h).max(0.0);
                    if c.burn < 0.005 {
                        c.burn = 0.0;
                    }
                    if p.burn >= 0.08 && c.burn < 0.08 {
                        raw_events.push(ChemistryEvent::new(
                            ChemistryEventKind::Extinguished,
                            pos_xz,
                            cs * 1.2,
                            0.5,
                        ));
                    }
                }
            }

            // 3. Water Extinguishes Fire -> SteamBurst (+ evaporative boiling on superheated wet ground)
            if c.burn > 0.0 && c.moisture >= 0.35 && !can_sustain_fire {
                let steam_intensity = c.burn.min(c.moisture).clamp(0.0, 1.0);
                let prev_burn = c.burn;
                c.burn = (c.burn - (3.5 + 4.5 * c.moisture) * h).max(0.0);
                if c.burn < 0.005 {
                    c.burn = 0.0;
                }
                if prev_burn > 0.05 {
                    let quench_target = cfg.ambient_temp_c.max(45.0);
                    c.temperature += (quench_target - c.temperature)
                        * (7.5 * c.moisture * h).clamp(0.0, 0.90);
                    c.moisture = (c.moisture - 0.65 * steam_intensity * h).max(0.0);
                    grid.updraft_y[i] = (grid.updraft_y[i]
                        + steam_intensity * cfg.updraft_strength * 0.5)
                        .min(cfg.updraft_strength * 2.0);

                    raw_events.push(ChemistryEvent::new(
                        ChemistryEventKind::SteamBurst,
                        pos_xz,
                        cs * 2.0,
                        steam_intensity.max(0.25),
                    ));

                    if c.burn <= 0.05 {
                        raw_events.push(ChemistryEvent::new(
                            ChemistryEventKind::Extinguished,
                            pos_xz,
                            cs * 1.5,
                            steam_intensity.max(0.4),
                        ));
                    }
                }
            } else if c.burn > 0.05 && c.moisture > 0.35 {
                let steam_intensity = c.burn.min(c.moisture).clamp(0.0, 1.0);
                let prev_burn = c.burn;
                c.burn = (c.burn - (3.5 + 4.5 * c.moisture) * h).max(0.0);
                if c.burn < 0.005 {
                    c.burn = 0.0;
                }
                let quench_target = cfg.ambient_temp_c.max(45.0);
                c.temperature += (quench_target - c.temperature)
                    * (7.5 * c.moisture * h).clamp(0.0, 0.90);
                c.moisture = (c.moisture - 0.65 * steam_intensity * h).max(0.0);
                grid.updraft_y[i] = (grid.updraft_y[i]
                    + steam_intensity * cfg.updraft_strength * 0.5)
                    .min(cfg.updraft_strength * 2.0);

                raw_events.push(ChemistryEvent::new(
                    ChemistryEventKind::SteamBurst,
                    pos_xz,
                    cs * 2.0,
                    steam_intensity.max(0.25),
                ));

                if prev_burn > 0.05 && c.burn <= 0.05 {
                    raw_events.push(ChemistryEvent::new(
                        ChemistryEventKind::Extinguished,
                        pos_xz,
                        cs * 1.5,
                        steam_intensity.max(0.4),
                    ));
                }
            } else if c.moisture > 0.15 && c.temperature > 95.0 {
                // Latent heat of vaporization: water on superheated scorched ground rapidly
                // boils off excess heat below the boiling/ignition threshold.
                let boil_excess = ((c.temperature - 95.0) / 250.0).clamp(0.1, 1.0);
                let boil_alpha = (6.5 * c.moisture * h).clamp(0.0, 0.85);
                c.temperature += (65.0 - c.temperature) * boil_alpha;
                c.moisture = (c.moisture - 0.25 * boil_excess * h).max(0.0);
                if p.temperature > 150.0 {
                    raw_events.push(ChemistryEvent::new(
                        ChemistryEventKind::SteamBurst,
                        pos_xz,
                        cs * 1.5,
                        (boil_excess * c.moisture).clamp(0.2, 0.85),
                    ));
                }
            }
            if c.burn > 0.0 && c.burn < 0.005 && !can_sustain_fire {
                c.burn = 0.0;
            }

            // 4. Frost <-> Water <-> Fire
            if c.temperature <= cfg.freeze_temp_c && c.moisture > 0.20 && c.burn < 0.05 {
                let cold_drive = ((cfg.freeze_temp_c - c.temperature) / 15.0 + 0.4).clamp(0.4, 2.5);
                let freeze_amt = c.moisture.min(1.4 * cold_drive * h);
                let prev_frost = c.frost;
                c.moisture = (c.moisture - freeze_amt).max(0.0);
                c.frost = (c.frost + freeze_amt * 1.15).min(1.0);
                if prev_frost < 0.35 && c.frost >= 0.35 {
                    raw_events.push(ChemistryEvent::new(
                        ChemistryEventKind::Frozen,
                        pos_xz,
                        cs * 1.5,
                        c.frost,
                    ));
                }
            } else if c.frost > 0.0 && (c.temperature > 15.0 || c.burn > 0.05) {
                let heat_drive =
                    ((c.temperature - 15.0).max(0.0) / 40.0 + c.burn * 3.0).clamp(0.15, 6.0);
                let melt_amt = c.frost.min(1.2 * heat_drive * h);
                let prev_frost = c.frost;
                c.frost = (c.frost - melt_amt).max(0.0);
                if c.frost < 0.005 {
                    c.frost = 0.0;
                }
                c.moisture = (c.moisture + melt_amt * 0.90).min(1.0);
                // Latent heat absorption
                c.temperature = (c.temperature - melt_amt * 35.0).max(0.0);
                if (prev_frost >= 0.20 && c.frost < 0.20) || melt_amt >= 0.04 {
                    raw_events.push(ChemistryEvent::new(
                        ChemistryEventKind::IceMelted,
                        pos_xz,
                        cs * 1.5,
                        (melt_amt * 4.0).clamp(0.25, 1.0),
                    ));
                }
            }

            // 5. Thermal Updraft (BotW fire lift)
            let excess_t = ((c.temperature - cfg.ambient_temp_c) / 300.0).clamp(0.0, 2.0);
            let target_updraft = (c.burn * 0.8 + excess_t * 0.35) * cfg.updraft_strength;
            let prev_updraft = sanitize_f32(grid.updraft_y[i], 0.0).max(0.0);
            let new_updraft = (prev_updraft
                + (target_updraft - prev_updraft) * (4.0 * h).clamp(0.0, 1.0))
            .clamp(0.0, cfg.updraft_strength * 2.0);
            grid.updraft_y[i] = new_updraft;
            if cfg.updraft_strength > 0.1
                && prev_updraft < cfg.updraft_strength * 0.45
                && new_updraft >= cfg.updraft_strength * 0.45
            {
                raw_events.push(ChemistryEvent::new(
                    ChemistryEventKind::ThermalUpdraft,
                    pos_xz,
                    cs * 2.0,
                    (new_updraft / cfg.updraft_strength).clamp(0.2, 1.0),
                ));
            }

            // 6. Ink Studio `K.ecology` Regrowth (char decays & biomass recovers on damp quiet cells)
            if cfg.ecology_regrowth_rate > 0.0
                && c.burn < 0.01
                && c.oil < 0.05
                && c.frost < 0.05
                && c.moisture > 0.15
                && c.temperature >= 5.0
                && c.temperature <= 55.0
            {
                let m_factor = ((c.moisture - 0.15) / 0.55).clamp(0.15, 1.5);
                c.char_ash = (c.char_ash - cfg.ecology_regrowth_rate * 1.4 * m_factor * h).max(0.0);
                if c.fuel < 0.70 {
                    let prev_fuel = c.fuel;
                    c.fuel = (c.fuel + cfg.ecology_regrowth_rate * m_factor * h).min(0.70);
                    if prev_fuel < 0.35 && c.fuel >= 0.35 {
                        raw_events.push(ChemistryEvent::new(
                            ChemistryEventKind::Regrown,
                            pos_xz,
                            cs * 1.2,
                            c.fuel,
                        ));
                    }
                }
            }

            // Decay transient local wind impulse smoothly
            grid.local_wind_xz[i] = [
                sanitize_f32(lw[0] * wind_damp, 0.0),
                sanitize_f32(lw[1] * wind_damp, 0.0),
            ];

            let clean = c.sanitized();
            if clean.charge > 0.0 {
                any_active_charge = true;
                if clean.charge > 0.12 {
                    any_propagatable_charge = true;
                }
            }
            if !any_changed && clean != p {
                any_changed = true;
            }
            next_cells[i] = clean;
        }
    }

    // ── Pass 2: Electricity Conduction Multi-Wave across Wet / Conductive Bridges ──
    // Skip completely when zero cells carry electrical charge!
    if any_active_charge {
        let charge_decay = (-cfg.charge_decay_rate * h).exp();
        if any_propagatable_charge {
            let expected_len = next_cells.len();
            if charge_a.len() != expected_len {
                charge_a.resize(expected_len, 0.0);
            }
            if charge_b.len() != expected_len {
                charge_b.resize(expected_len, 0.0);
            }
            for (dst, c) in charge_a.iter_mut().zip(next_cells.iter()) {
                *dst = c.charge;
            }

            for _ in 0..CHARGE_WAVE_ITERS {
                charge_b.copy_from_slice(charge_a);
                for iz in 0..gz {
                    for ix in 0..gx {
                        let i = (iz as usize) * gxu + (ix as usize);
                        let is_metal = grid.conductive_mask[i] != 0;
                        let is_wet = next_cells[i].moisture >= cfg.charge_conductivity_threshold;
                        // Dry non-conductive cells act strictly as electrical insulators!
                        if !is_metal && !is_wet {
                            continue;
                        }

                        let mut max_in = charge_a[i];
                        for &(dx, dz, inv_dist) in &NEIGHBORS_8 {
                            let nx = ix + dx;
                            let nz = iz + dz;
                            if nx < 0 || nx >= gx || nz < 0 || nz >= gz {
                                continue;
                            }
                            let ni = (nz as usize) * gxu + (nx as usize);
                            let nb_charge = charge_a[ni];
                            if nb_charge <= 0.12 {
                                continue;
                            }
                            let base_atten = if is_metal {
                                0.94
                            } else {
                                (0.84 + 0.10 * next_cells[i].moisture).min(0.94)
                            };
                            let atten = if inv_dist < 0.9 {
                                base_atten * 0.95
                            } else {
                                base_atten
                            };
                            let incoming = nb_charge * atten;
                            if incoming > max_in {
                                max_in = incoming;
                            }
                        }

                        if max_in > charge_b[i] {
                            let was_low = charge_b[i] < 0.15;
                            charge_b[i] = max_in.min(1.0);
                            if was_low && charge_b[i] >= 0.15 {
                                let pos_xz = [ox + (ix as f32) * cs, oz + (iz as f32) * cs];
                                raw_events.push(ChemistryEvent::new(
                                    ChemistryEventKind::ElectricArc,
                                    pos_xz,
                                    cs * 1.5,
                                    charge_b[i],
                                ));
                            }
                        }
                    }
                }
                std::mem::swap(charge_a, charge_b);
            }

            // Apply clean charge decay and optional ohmic spark on dry oiled metal
            for (i, c) in next_cells.iter_mut().enumerate() {
                let mut ch = sanitize_f32(charge_a[i], 0.0).clamp(0.0, 1.0);
                if ch > 0.35 && c.oil > 0.25 && c.moisture < 0.30 {
                    c.temperature = (c.temperature + 120.0 * ch * h).min(MAX_TEMP_C);
                }
                ch *= charge_decay;
                if ch < 0.005 {
                    ch = 0.0;
                }
                if ch != c.charge {
                    any_changed = true;
                }
                c.charge = ch;
                *c = c.sanitized();
            }
        } else {
            // Sub-threshold charge (<= 0.12) cannot propagate across neighbors: decay directly in-place.
            for c in next_cells.iter_mut() {
                if c.charge > 0.0 {
                    let mut ch = c.charge * charge_decay;
                    if ch < 0.005 {
                        ch = 0.0;
                    }
                    if ch != c.charge {
                        any_changed = true;
                    }
                    c.charge = ch;
                }
            }
        }
    }

    std::mem::swap(&mut grid.cells, next_cells);
    any_changed
}

/// Deterministically keep at most `max_events` highest-intensity spatially separated events.
fn deduplicate_events(
    mut events: Vec<ChemistryEvent>,
    min_separation: f32,
    max_events: usize,
) -> Vec<ChemistryEvent> {
    if events.is_empty() || max_events == 0 {
        return Vec::new();
    }

    events.sort_by(|a, b| {
        b.intensity
            .partial_cmp(&a.intensity)
            .unwrap_or(Ordering::Equal)
            .then_with(|| (a.kind as u8).cmp(&(b.kind as u8)))
            .then_with(|| a.pos_xz[0].to_bits().cmp(&b.pos_xz[0].to_bits()))
            .then_with(|| a.pos_xz[1].to_bits().cmp(&b.pos_xz[1].to_bits()))
    });

    let min_sep_sq = min_separation * min_separation;
    let mut kept: Vec<ChemistryEvent> = Vec::with_capacity(events.len().min(max_events));

    for ev in events {
        let too_close = kept.iter().any(|existing| {
            if existing.kind != ev.kind {
                return false;
            }
            let dx = existing.pos_xz[0] - ev.pos_xz[0];
            let dz = existing.pos_xz[1] - ev.pos_xz[1];
            dx * dx + dz * dz < min_sep_sq
        });
        if !too_close {
            kept.push(ev);
            if kept.len() >= max_events {
                break;
            }
        }
    }

    kept
}

fn finalize_and_summarize(
    grid: &mut EnvironmentFieldGrid,
    events: Vec<ChemistryEvent>,
    changed: bool,
) -> StepChemistryOutput {
    let mut active_burn_cells = 0u32;
    let mut active_frost_cells = 0u32;
    let mut active_charge_cells = 0u32;
    let mut max_temp_c = f32::NEG_INFINITY;
    let mut total_updraft = 0.0f32;

    for (i, cell) in grid.cells.iter_mut().enumerate() {
        *cell = cell.sanitized();
        if cell.burn > 0.05 {
            active_burn_cells += 1;
        }
        if cell.frost > 0.25 {
            active_frost_cells += 1;
        }
        if cell.charge > 0.12 {
            active_charge_cells += 1;
        }
        if cell.temperature > max_temp_c {
            max_temp_c = cell.temperature;
        }
        let u = sanitize_f32(grid.updraft_y[i], 0.0).clamp(0.0, grid.config.updraft_strength * 2.0);
        grid.updraft_y[i] = u;
        total_updraft += u;
    }

    if !max_temp_c.is_finite() {
        max_temp_c = grid.config.ambient_temp_c;
    }

    StepChemistryOutput {
        events,
        active_burn_cells,
        active_frost_cells,
        active_charge_cells,
        max_temp_c,
        total_updraft: sanitize_f32(total_updraft, 0.0),
        changed,
    }
}
