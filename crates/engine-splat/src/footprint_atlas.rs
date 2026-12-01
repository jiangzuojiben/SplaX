use glam::Vec2;

pub const ATLAS_COLS: u32 = 8; // 8 FootprintShapes
pub const ATLAS_ROWS: u32 = 4; // 4 per-splat seed variations
pub const TILE_SIZE: u32 = 64;
pub const ATLAS_WIDTH: u32 = ATLAS_COLS * TILE_SIZE; // 512
pub const ATLAS_HEIGHT: u32 = ATLAS_ROWS * TILE_SIZE; // 256

/// Generate an 8x4 tile 2D Signed Distance Field atlas (R8Unorm, 128 = edge d=0,
/// < 128 = inside, > 128 = outside) inspired by Ink Studio's `splatFootprints`.
pub fn generate_footprint_atlas() -> Vec<u8> {
    let mut data = vec![255u8; (ATLAS_WIDTH * ATLAS_HEIGHT) as usize];

    for row in 0..ATLAS_ROWS {
        for col in 0..ATLAS_COLS {
            for ty in 0..TILE_SIZE {
                for tx in 0..TILE_SIZE {
                    // Map texel center to local UV in [-1.25, 1.25] so border padding never bleeds
                    let u = ((tx as f32 + 0.5) / TILE_SIZE as f32 * 2.0 - 1.0) * 1.25;
                    let v = ((ty as f32 + 0.5) / TILE_SIZE as f32 * 2.0 - 1.0) * 1.25;
                    let p = Vec2::new(u, v);

                    let d = eval_footprint_sdf(col, row, p);
                    // Encode d in [-1.0, 1.0] -> [0, 255] with 0.0 -> 128
                    let enc = (0.5 + 0.5 * d).clamp(0.0, 1.0);
                    let ax = col * TILE_SIZE + tx;
                    let ay = row * TILE_SIZE + ty;
                    data[(ay * ATLAS_WIDTH + ax) as usize] = (enc * 255.0).round() as u8;
                }
            }
        }
    }

    data
}

fn rotate2d(p: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    Vec2::new(c * p.x - s * p.y, s * p.x + c * p.y)
}

fn sd_box(p: Vec2, b: Vec2) -> f32 {
    let q = p.abs() - b;
    q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0)
}

fn sd_star5(mut p: Vec2, r: f32, rf: f32) -> f32 {
    let k1 = Vec2::new(0.809016994375, -0.587785252292);
    let k2 = Vec2::new(-k1.x, k1.y);
    p.x = p.x.abs();
    p -= 2.0 * k1.dot(p).max(0.0) * k1;
    p -= 2.0 * k2.dot(p).max(0.0) * k2;
    p.x = p.x.abs();
    p.y -= r;
    let ba = rf * Vec2::new(-k1.y, k1.x) - Vec2::new(0.0, 1.0);
    let h = (p.dot(ba) / ba.dot(ba)).clamp(0.0, r);
    (p - ba * h).length() * (p.y * ba.x - p.x * ba.y).signum()
}

fn sd_chip(p: Vec2, variant: u32) -> f32 {
    // Organic irregular chipped stone / brush polygon via intersecting tilted half-planes
    let angle_off = variant as f32 * 0.78 + 0.22;
    let pr = rotate2d(p, angle_off);
    let stretch = match variant {
        0 => Vec2::new(1.12, 0.86),
        1 => Vec2::new(0.88, 1.10),
        2 => Vec2::new(1.18, 0.80),
        _ => Vec2::new(0.95, 1.04),
    };
    let q = pr / stretch;

    // 6-sided asymmetric rock chip
    let planes: [(Vec2, f32); 6] = [
        (Vec2::new(1.0, 0.15).normalize(), 0.78),
        (Vec2::new(-0.92, 0.38).normalize(), 0.76),
        (Vec2::new(0.25, 0.96).normalize(), 0.82),
        (Vec2::new(-0.18, -0.98).normalize(), 0.74),
        (Vec2::new(0.72, -0.69).normalize(), 0.80),
        (Vec2::new(-0.68, -0.73).normalize(), 0.84),
    ];

    let mut d = f32::NEG_INFINITY;
    for (n, dist) in planes {
        let wobble = 0.05 * ((variant as f32 * 2.1 + n.x * 3.7).sin());
        d = d.max(q.dot(n) - (dist + wobble));
    }
    d - 0.06
}

fn eval_footprint_sdf(col: u32, row: u32, p: Vec2) -> f32 {
    let jitter_rot = (row as f32 - 1.5) * 0.16;
    match col {
        // 0: Soft Gaussian (smooth circle SDF)
        0 => p.length() - 0.92,
        // 1: Hard Disc
        1 => p.length() - 0.88,
        // 2: Square Pixel Brick (subtle bevel)
        2 => sd_box(rotate2d(p, jitter_rot * 0.25), Vec2::splat(0.74)) - 0.07,
        // 3: Diamond
        3 => (p.x.abs() + p.y.abs()) * 0.70710678 - 0.68,
        // 4: Chipped Stone / Brush (4 distinct irregular rock chips)
        4 => sd_chip(p, row),
        // 5: Cross
        5 => {
            let pr = rotate2d(p, jitter_rot * 0.3);
            let h = sd_box(pr, Vec2::new(0.84, 0.27)) - 0.04;
            let v = sd_box(pr, Vec2::new(0.27, 0.84)) - 0.04;
            h.min(v)
        }
        // 6: 5-Point Star
        6 => sd_star5(rotate2d(p, jitter_rot), 0.88, 0.46) - 0.03,
        // 7: Wedge / Leaf Brush
        _ => {
            let pr = rotate2d(p, jitter_rot * 1.4);
            let a = pr.x.abs() * 0.95 + pr.y * 0.55 - 0.42;
            let b = -pr.y - 0.72;
            let c = pr.length() - 0.92;
            a.max(b).max(c)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_atlas_center_is_inside_and_corners_outside() {
        let atlas = generate_footprint_atlas();
        assert_eq!(atlas.len(), (ATLAS_WIDTH * ATLAS_HEIGHT) as usize);
        for col in 0..ATLAS_COLS {
            let cx = col * TILE_SIZE + TILE_SIZE / 2;
            let cy = TILE_SIZE / 2;
            let center_val = atlas[(cy * ATLAS_WIDTH + cx) as usize];
            assert!(center_val < 128, "footprint {col} center should be inside (<128), got {center_val}");

            let ex = col * TILE_SIZE;
            let ey = 0;
            let corner_val = atlas[(ey * ATLAS_WIDTH + ex) as usize];
            assert!(corner_val > 128, "footprint {col} corner should be outside (>128), got {corner_val}");
        }
    }
}
