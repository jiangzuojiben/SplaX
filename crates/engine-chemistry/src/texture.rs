use crate::field::{EnvironmentFieldGrid, sanitize_f32};

/// Pack the persistent environment field into a caller-owned `Rgba32Float`-compatible buffer
/// (`[burn, char_ash, frost, charge]`, length = `grid_x * grid_z`) with zero per-tick allocation.
/// Returns `true` if any texel changed relative to `out`'s previous contents (or if `out` resized).
pub fn pack_chemistry_rgba32f_into(
    grid: &EnvironmentFieldGrid,
    out: &mut Vec<[f32; 4]>,
) -> bool {
    let expected = grid.cell_count();
    let mut changed = out.len() != expected;
    if out.len() != expected {
        out.resize(expected, [0.0; 4]);
    }
    for i in 0..expected {
        let c = grid.cells.get(i).copied().unwrap_or_default().sanitized();
        let px = [
            c.burn.clamp(0.0, 1.0),
            c.char_ash.clamp(0.0, 1.0),
            c.frost.clamp(0.0, 1.0),
            c.charge.clamp(0.0, 1.0),
        ];
        if out[i] != px {
            out[i] = px;
            changed = true;
        }
    }
    changed
}

/// Pack the persistent environment field into a dense row-major `Rgba32Float`-compatible buffer
/// (`[burn, char_ash, frost, charge]`, length = `grid_x * grid_z`) for zero-storage-buffer GPU
/// sampling in `chemistry_surface.wgsl`.
pub fn pack_chemistry_rgba32f(grid: &EnvironmentFieldGrid) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(grid.cell_count());
    let _ = pack_chemistry_rgba32f_into(grid, &mut out);
    out
}

/// Render a vivid, PNG-ready RGBA8 diagnostic heatmap `(width, height, rgba_bytes)` summarizing
/// all elemental layers:
/// - Soft green = dry biomass fuel
/// - Dark indigo = flammable oil slick
/// - Deep blue = wet / standing water
/// - Dark charcoal = scorched char/ash
/// - Cyan-white = frozen frost / ice crust
/// - Orange-yellow = active fire & intense heat
/// - Electric violet-cyan = live electrical charge
pub fn render_heatmap_rgba8(grid: &EnvironmentFieldGrid) -> (u32, u32, Vec<u8>) {
    let w = grid.grid_x();
    let h = grid.grid_z();
    let expected = (w as usize) * (h as usize);
    let mut rgba = Vec::with_capacity(expected * 4);

    for i in 0..expected {
        let c = grid.cells.get(i).copied().unwrap_or_default().sanitized();
        let is_metal = grid.conductive_mask.get(i).copied().unwrap_or(0) != 0;

        // Neutral dry ground base
        let mut r = 56.0f32;
        let mut g = 54.0f32;
        let mut b = 50.0f32;

        // Metal conductive substrate subtle steel tint
        if is_metal {
            r = lerp(r, 112.0, 0.45);
            g = lerp(g, 122.0, 0.45);
            b = lerp(b, 136.0, 0.45);
        }

        // Soft green = dry biomass fuel
        if c.fuel > 0.01 {
            let t = c.fuel.clamp(0.0, 1.0);
            r = lerp(r, 76.0, t * 0.85);
            g = lerp(g, 168.0, t * 0.85);
            b = lerp(b, 82.0, t * 0.85);
        }

        // Oil slick dark iridescent violet-black
        if c.oil > 0.01 {
            let t = c.oil.clamp(0.0, 1.0);
            r = lerp(r, 64.0, t * 0.80);
            g = lerp(g, 38.0, t * 0.80);
            b = lerp(b, 78.0, t * 0.80);
        }

        // Deep blue = moisture / standing water
        if c.moisture > 0.05 {
            let t = ((c.moisture - 0.05) / 0.95).clamp(0.0, 1.0);
            r = lerp(r, 28.0, t * 0.90);
            g = lerp(g, 108.0, t * 0.90);
            b = lerp(b, 218.0, t * 0.90);
        }

        // Dark charcoal = persistent char / ash
        if c.char_ash > 0.01 {
            let t = c.char_ash.clamp(0.0, 1.0);
            r = lerp(r, 24.0, t * 0.88);
            g = lerp(g, 22.0, t * 0.88);
            b = lerp(b, 24.0, t * 0.88);
        }

        // Cyan-white = frozen frost / ice crust
        if c.frost > 0.02 {
            let t = c.frost.clamp(0.0, 1.0);
            r = lerp(r, 182.0, t * 0.92);
            g = lerp(g, 244.0, t * 0.92);
            b = lerp(b, 255.0, t * 0.92);
        }

        // Subtle ember glow from high temperature before/after flame
        if c.temperature > 90.0 {
            let ht = ((c.temperature - 90.0) / 300.0).clamp(0.0, 1.0);
            r = lerp(r, 235.0, ht * 0.45);
            g = lerp(g, 82.0, ht * 0.30);
            b = lerp(b, 24.0, ht * 0.25);
        }

        // Vivid orange-yellow = active fire
        if c.burn > 0.02 {
            let t = c.burn.clamp(0.0, 1.0);
            let fr = 255.0;
            let fg = lerp(112.0, 244.0, t);
            let fb = lerp(18.0, 132.0, t * t);
            let blend = (0.35 + 0.65 * t).clamp(0.0, 1.0);
            r = lerp(r, fr, blend);
            g = lerp(g, fg, blend);
            b = lerp(b, fb, blend);
        }

        // Electric violet-cyan = live voltage / shock arc
        if c.charge > 0.02 {
            let t = c.charge.clamp(0.0, 1.0);
            let er = lerp(176.0, 148.0, t);
            let eg = lerp(110.0, 236.0, t);
            let eb = 255.0;
            let blend = (0.30 + 0.70 * t).clamp(0.0, 1.0);
            r = lerp(r, er, blend);
            g = lerp(g, eg, blend);
            b = lerp(b, eb, blend);
        }

        rgba.push(to_u8(r));
        rgba.push(to_u8(g));
        rgba.push(to_u8(b));
        rgba.push(255u8);
    }

    (w, h, rgba)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn to_u8(v: f32) -> u8 {
    sanitize_f32(v, 0.0).clamp(0.0, 255.0).round() as u8
}
