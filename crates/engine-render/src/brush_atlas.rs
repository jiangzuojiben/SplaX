//! Procedural multi-medium 2D brush stamp array and tileable paper/canvas substrate array
//! for Painterly 4.0.
//!
//! All textures are deterministically baked on CPU at startup with zero external asset
//! dependencies, targeting `wgpu::TextureFormat::Rgba8Unorm` (`D2Array`) with 5 mip levels.

use std::f32::consts::TAU;

pub const BRUSH_ATLAS_SIZE: u32 = 128;
pub const BRUSH_ATLAS_LAYERS: u32 = 32; // 4 mediums * 8 variants: 0..8 Oil, 8..16 Impasto, 16..24 Watercolor, 24..32 AnimeCel
pub const BRUSH_ATLAS_MIPS: u32 = 5; // 128, 64, 32, 16, 8

pub const PAPER_ATLAS_SIZE: u32 = 256;
pub const PAPER_ATLAS_LAYERS: u32 = 4; // 0=FineLinen(Oil), 1=CoarseLinen(Impasto), 2=ColdPressRag(Watercolor), 3=AnimeBristol(AnimeCel)
pub const PAPER_ATLAS_MIPS: u32 = 5; // 256, 128, 64, 32, 16

/// Generate all 5 mip levels (`128 -> 8`) of the `128x128x32` `Rgba8Unorm` brush stamp array.
///
/// Returned `Vec` has length `BRUSH_ATLAS_MIPS`. Mip `m` has dimension `s = BRUSH_ATLAS_SIZE >> m`
/// and byte length `(s * s * 4 * BRUSH_ATLAS_LAYERS) as usize` in layer-major order.
pub fn generate_brush_atlas_mips() -> Vec<Vec<u8>> {
    let size = BRUSH_ATLAS_SIZE as usize;
    let layer_bytes = size * size * 4;
    let mut mip0 = vec![0u8; layer_bytes * BRUSH_ATLAS_LAYERS as usize];

    for layer in 0..BRUSH_ATLAS_LAYERS {
        let base = layer as usize * layer_bytes;
        let medium = layer / 8;
        let variant = layer % 8;

        for y in 0..size {
            let v = ((y as f32 + 0.5) / size as f32) * 2.0 - 1.0;
            for x in 0..size {
                let u = ((x as f32 + 0.5) / size as f32) * 2.0 - 1.0;

                let mut rgba = match medium {
                    0 => eval_oil_stamp(variant, u, v),
                    1 => eval_impasto_stamp(variant, u, v),
                    2 => eval_watercolor_stamp(variant, u, v),
                    _ => eval_anime_cel_stamp(variant, u, v),
                };

                // Enforce strict zero-alpha outer border so hardware ClampToEdge never smears.
                let guard = border_guard(u, v);
                rgba[0] *= guard;
                if x == 0 || x == size - 1 || y == 0 || y == size - 1 {
                    rgba[0] = 0.0;
                }

                let idx = base + (y * size + x) * 4;
                mip0[idx] = to_u8(rgba[0]);
                mip0[idx + 1] = to_u8(rgba[1]);
                mip0[idx + 2] = to_u8(rgba[2]);
                mip0[idx + 3] = to_u8(rgba[3]);
            }
        }
    }

    let mut mips = Vec::with_capacity(BRUSH_ATLAS_MIPS as usize);
    mips.push(mip0);

    for m in 1..BRUSH_ATLAS_MIPS {
        let src_s = (BRUSH_ATLAS_SIZE >> (m - 1)) as usize;
        let prev = mips.last().expect("mip chain non-empty");
        mips.push(downsample_array_box(prev, src_s, BRUSH_ATLAS_LAYERS as usize, false));
    }

    mips
}

/// Generate all 5 mip levels (`256 -> 16`) of the `256x256x4` `Rgba8Unorm` tileable substrate array.
///
/// Channels per layer:
/// - `R`: histogram-normalized height (`[0.02, 0.98]`, `sigma ~= 0.22..0.28` for layers `0..=2`,
///        `sigma ~= 0.08` for layer `3`)
/// - `G`: valley / granulation pit mask `[0..1]`
/// - `BA`: periodic finite-difference micro-normal `(nx * 0.5 + 0.5, ny * 0.5 + 0.5)`
///
/// Returned `Vec` has length `PAPER_ATLAS_MIPS`. Mip `m` has dimension `s = PAPER_ATLAS_SIZE >> m`
/// and byte length `(s * s * 4 * PAPER_ATLAS_LAYERS) as usize` in layer-major order.
pub fn generate_paper_atlas_mips() -> Vec<Vec<u8>> {
    let size = PAPER_ATLAS_SIZE as usize;
    let layer_bytes = size * size * 4;
    let mut mip0 = vec![0u8; layer_bytes * PAPER_ATLAS_LAYERS as usize];

    for layer in 0..PAPER_ATLAS_LAYERS {
        let (height, valley, normal_strength) = match layer {
            0 => build_fine_linen_layer(size),
            1 => build_coarse_linen_layer(size),
            2 => build_cold_press_rag_layer(size),
            _ => build_anime_bristol_layer(size),
        };

        let base = layer as usize * layer_bytes;
        for y in 0..size {
            let ym = (y + size - 1) % size;
            let yp = (y + 1) % size;
            for x in 0..size {
                let xm = (x + size - 1) % size;
                let xp = (x + 1) % size;

                // Strictly periodic 3x3 Sobel gradient for alias-free micro-normals.
                let h_tl = height[ym * size + xm];
                let h_tc = height[ym * size + x];
                let h_tr = height[ym * size + xp];
                let h_ml = height[y * size + xm];
                let h_mr = height[y * size + xp];
                let h_bl = height[yp * size + xm];
                let h_bc = height[yp * size + x];
                let h_br = height[yp * size + xp];

                let dh_dx = ((h_tr + 2.0 * h_mr + h_br) - (h_tl + 2.0 * h_ml + h_bl)) * 0.125;
                let dh_dy = ((h_bl + 2.0 * h_bc + h_br) - (h_tl + 2.0 * h_tc + h_tr)) * 0.125;

                let nx_raw = -dh_dx * normal_strength;
                let ny_raw = -dh_dy * normal_strength;
                let inv_len = 1.0 / (nx_raw * nx_raw + ny_raw * ny_raw + 1.0).sqrt();
                let nx = nx_raw * inv_len;
                let ny = ny_raw * inv_len;

                let idx = base + (y * size + x) * 4;
                mip0[idx] = to_u8(height[y * size + x]);
                mip0[idx + 1] = to_u8(valley[y * size + x]);
                mip0[idx + 2] = to_u8(nx * 0.5 + 0.5);
                mip0[idx + 3] = to_u8(ny * 0.5 + 0.5);
            }
        }
    }

    let mut mips = Vec::with_capacity(PAPER_ATLAS_MIPS as usize);
    mips.push(mip0);

    for m in 1..PAPER_ATLAS_MIPS {
        let src_s = (PAPER_ATLAS_SIZE >> (m - 1)) as usize;
        let prev = mips.last().expect("mip chain non-empty");
        mips.push(downsample_array_box(prev, src_s, PAPER_ATLAS_LAYERS as usize, true));
    }

    mips
}

// ============================================================================
// Mipmap Downsampling (Layer-Major)
// ============================================================================

fn downsample_array_box(src: &[u8], src_s: usize, layers: usize, renormalize_ba: bool) -> Vec<u8> {
    let dst_s = src_s / 2;
    let src_layer_stride = src_s * src_s * 4;
    let dst_layer_stride = dst_s * dst_s * 4;
    let mut dst = vec![0u8; dst_layer_stride * layers];

    for layer in 0..layers {
        let s_base = layer * src_layer_stride;
        let d_base = layer * dst_layer_stride;
        for y in 0..dst_s {
            let sy = y * 2;
            for x in 0..dst_s {
                let sx = x * 2;
                let i00 = s_base + (sy * src_s + sx) * 4;
                let i10 = s_base + (sy * src_s + sx + 1) * 4;
                let i01 = s_base + ((sy + 1) * src_s + sx) * 4;
                let i11 = s_base + ((sy + 1) * src_s + sx + 1) * 4;

                let o = d_base + (y * dst_s + x) * 4;
                dst[o] = ((src[i00] as u32 + src[i10] as u32 + src[i01] as u32 + src[i11] as u32 + 2) >> 2) as u8;
                dst[o + 1] = ((src[i00 + 1] as u32 + src[i10 + 1] as u32 + src[i01 + 1] as u32 + src[i11 + 1] as u32 + 2) >> 2) as u8;

                if renormalize_ba {
                    let mut nx_sum = 0.0f32;
                    let mut ny_sum = 0.0f32;
                    let mut nz_sum = 0.0f32;
                    for idx in [i00, i10, i01, i11] {
                        let nx = (src[idx + 2] as f32 / 255.0) * 2.0 - 1.0;
                        let ny = (src[idx + 3] as f32 / 255.0) * 2.0 - 1.0;
                        let nz = (1.0 - (nx * nx + ny * ny)).max(0.0).sqrt();
                        nx_sum += nx;
                        ny_sum += ny;
                        nz_sum += nz;
                    }
                    let len = (nx_sum * nx_sum + ny_sum * ny_sum + nz_sum * nz_sum).sqrt().max(1e-5);
                    dst[o + 2] = to_u8((nx_sum / len) * 0.5 + 0.5);
                    dst[o + 3] = to_u8((ny_sum / len) * 0.5 + 0.5);
                } else {
                    dst[o + 2] = ((src[i00 + 2] as u32 + src[i10 + 2] as u32 + src[i01 + 2] as u32 + src[i11 + 2] as u32 + 2) >> 2) as u8;
                    dst[o + 3] = ((src[i00 + 3] as u32 + src[i10 + 3] as u32 + src[i01 + 3] as u32 + src[i11 + 3] as u32 + 2) >> 2) as u8;
                }
            }
        }
    }

    dst
}

// ============================================================================
// Medium 0: Oil (Sculpted / Fortiche) — Layers 0..7
// R = chisel/filbert alpha, G = shallow bristle [0.15..0.38],
// B = dry-brush scumble threshold, A = pigment load along u
// ============================================================================

fn eval_oil_stamp(variant: u32, u: f32, v: f32) -> [f32; 4] {
    let seed = 1001u32 + variant * 137;
    let along01 = ((u + 0.90) / 1.80).clamp(0.0, 1.0);

    match variant {
        // 0..3: Flat Chisel & Filbert brushes
        0..=3 => {
            let (half_w, head_round, head_skew, bristle_freq, bow) = match variant {
                0 => (0.76f32, 0.11f32, 0.00f32, 17.0f32, 0.03f32), // Square flat chisel
                1 => (0.78f32, 0.12f32, 0.14f32, 21.0f32, -0.04f32), // Angled chisel flat
                2 => (0.74f32, 0.44f32, 0.02f32, 15.0f32, 0.02f32), // Classic filbert
                _ => (0.83f32, 0.16f32, -0.07f32, 24.0f32, 0.05f32), // Broad block-in bright
            };

            // Gentle organic stroke curve across length
            let vc = v - bow * (u * u - 0.35);
            let u_head = -0.86 + head_skew * vc;

            // Parallel bristle profile with slight phase warp along u
            let bristle_warp = (fbm2(u * 2.2 + 3.1, vc * 4.5, 2, seed) - 0.5) * 0.22;
            let b_phase = vc * bristle_freq + bristle_warp * 3.0;
            let b_fine = 0.5 + 0.5 * (b_phase * TAU * 0.5).sin();
            let b_mid = value_noise2(u * 1.6 + 7.3, vc * (bristle_freq * 0.55), seed + 19);
            let bristle = (0.55 * b_fine + 0.45 * b_mid).clamp(0.0, 1.0);

            // Split-bristle feathered tail at u -> +1
            let tail_rake = value_noise2(2.5, vc * (bristle_freq * 0.42) + 11.0, seed + 37);
            let tail_splits = smoothstep(0.28, 0.85, tail_rake);
            let tail_end = 0.62 + 0.28 * tail_splits + 0.07 * (bristle - 0.5);

            // Rounded-box head + feathered bristle tail silhouette
            let side_wobble = (fbm2(u * 3.4, vc * 1.2 + 5.0, 2, seed + 53) - 0.5) * 0.07;
            let eff_hw = half_w * (1.0 - 0.12 * smoothstep(0.45, 0.95, along01)) + side_wobble;

            let d_side = vc.abs() - eff_hw;
            let d_head = u_head - u;
            let d_tail = u - tail_end;

            // Smooth corner rounding only at loaded head
            let corner_x = (d_head + head_round).max(0.0);
            let corner_y = (d_side + head_round).max(0.0);
            let d_head_box = (corner_x * corner_x + corner_y * corner_y).sqrt() - head_round;
            let d_front = d_head_box.max(d_head).max(d_side);

            let front_alpha = smoothstep(0.055, -0.025, d_front);
            let tail_soft = 0.08 + 0.12 * (1.0 - tail_splits);
            let tail_alpha = smoothstep(tail_soft, -0.08, d_tail);

            // Dry bristle gaps opening up toward the tail
            let tail_dry = smoothstep(0.50, 0.96, along01);
            let split_gap = smoothstep(tail_dry * 0.70 - 0.15, tail_dry * 0.70 + 0.15, bristle * 0.70 + tail_rake * 0.45);
            let alpha = (front_alpha * tail_alpha * mix(1.0, split_gap, tail_dry * 0.85)).clamp(0.0, 1.0);

            // Shallow parallel bristle tracks strictly within [0.15..0.38]
            let load_h = mix(1.0, 0.68, smoothstep(0.35, 1.0, along01));
            let height_g = (0.16 + 0.21 * (0.65 * bristle + 0.35 * load_h)).clamp(0.15, 0.38);

            // Scumble threshold: higher in solid interior & bristle ridges, lower in gaps/edges
            let edge_prox = smoothstep(eff_hw * 0.55, eff_hw * 1.02, vc.abs());
            let scumble_b = (0.25 + 0.55 * bristle + 0.25 * (1.0 - edge_prox) - 0.22 * tail_dry).clamp(0.0, 1.0);

            // Along-stroke pigment load (loaded at u=-1, depleting smoothly with bristle streakiness)
            let load_a = (mix(0.96, 0.24, along01.powf(1.25)) * (0.78 + 0.26 * bristle)).clamp(0.0, 1.0);

            [alpha, height_g, scumble_b, load_a]
        }

        // 4..5: Dry Scumble (broken bristle clusters)
        4..=5 => {
            let is_scrub = variant == 5;
            let half_w = if is_scrub { 0.80 } else { 0.84 };
            let splay = if is_scrub { 1.0 } else { 1.0 + 0.22 * smoothstep(-0.2, 0.9, u) };
            let vc = v / splay;

            // Multiple irregular bristle clumps with dry gaps
            let clump_a = value_noise2(u * 1.4, vc * 9.5 + 2.3, seed + 7);
            let clump_b = value_noise2(u * 3.8 + 4.1, vc * 22.0, seed + 29);
            let skip = fbm2(u * 4.5 + 1.7, vc * 6.5, 3, seed + 61);
            let strands = 0.50 * clump_a + 0.32 * clump_b + 0.18 * skip;

            // Keep cohesive core around (0,0) while aggressively breaking into tufts radially
            let r_core = ((u * 1.06).powi(2) + (vc / half_w).powi(2)).sqrt();
            let env = smoothstep(1.02, 0.52, r_core);
            let center_boost = smoothstep(0.42, 0.05, r_core) * 0.48;
            let thresh = if is_scrub { 0.42 } else { 0.38 } + 0.28 * smoothstep(0.25, 0.95, r_core);
            let alpha = (env * smoothstep(thresh - 0.14, thresh + 0.12, strands + center_boost)).clamp(0.0, 1.0);

            let height_g = (0.15 + 0.20 * strands).clamp(0.15, 0.36);
            let scumble_b = smoothstep(0.24, 0.82, strands * 0.82 + 0.25 * (1.0 - along01)).clamp(0.0, 1.0);
            let load_a = (mix(0.84, 0.18, along01) * (0.55 + 0.55 * strands)).clamp(0.0, 1.0);

            [alpha, height_g, scumble_b, load_a]
        }

        // 6..7: Crisp Tapered Liners
        _ => {
            let is_flat_rigger = variant == 7;
            let base_w = if is_flat_rigger { 0.42 } else { 0.44 };
            let taper = if is_flat_rigger {
                smoothstep(-0.92, -0.62, u) * smoothstep(0.92, 0.20, u).powf(0.65)
            } else {
                // Pointed sable liner
                (1.0 - (u * 1.06).powi(2)).max(0.0).powf(0.70)
            };
            let curve = (if is_flat_rigger { -0.06 } else { 0.08 }) * (u * u - 0.3);
            let vc = v - curve;
            let local_w = (base_w * taper).max(0.015);
            let d = vc.abs() - local_w;

            let fine_hair = 0.5 + 0.5 * ((vc * 30.0 + fbm2(u * 2.0, vc * 6.0, 2, seed) * 2.0) * TAU * 0.5).sin();
            let u_mask = smoothstep(-0.92, -0.78, u) * smoothstep(0.92, 0.68, u);
            let alpha = (smoothstep(0.045, -0.02, d) * u_mask).clamp(0.0, 1.0);

            let height_g = (0.16 + 0.18 * (0.6 * fine_hair + 0.4 * taper)).clamp(0.15, 0.35);
            let scumble_b = (0.55 + 0.35 * taper + 0.10 * fine_hair).clamp(0.0, 1.0);
            let load_a = (mix(0.98, 0.35, along01.powf(1.3)) * (0.85 + 0.15 * fine_hair)).clamp(0.0, 1.0);

            [alpha, height_g, scumble_b, load_a]
        }
    }
}

// ============================================================================
// Medium 1: Thick Impasto (Heavy-Body / Palette Knife) — Layers 8..15
// 0..4 (layers 8..12): Heavy Hog-Bristle Ribbons
// 5..7 (layers 13..15): Palette-Knife Slabs
// R = viscous hard-edge alpha, G = 3D physical height [0..1],
// B = varnish gloss & ridge-crest mask, A = dry-scrape void mask
// ============================================================================

fn eval_impasto_stamp(variant: u32, u: f32, v: f32) -> [f32; 4] {
    let seed = 2003u32 + variant * 193;
    let along01 = ((u + 0.90) / 1.80).clamp(0.0, 1.0);

    if variant < 5 {
        // 5 Heavy Hog-Bristle Ribbons
        let (half_w, trenches, wave_amp, splay, bead_u) = match variant {
            0 => (0.78f32, 7.0f32, 0.03f32, 0.04f32, 0.80f32),
            1 => (0.80f32, 8.0f32, 0.09f32, 0.08f32, 0.82f32), // Swirling Van Gogh ribbon
            2 => (0.83f32, 5.0f32, -0.04f32, 0.02f32, 0.78f32), // Extra chunky 5-trench hog brush
            3 => (0.75f32, 9.0f32, 0.06f32, 0.14f32, 0.81f32), // Fine-heavy 9-trench splayed ribbon
            _ => (0.82f32, 6.0f32, -0.07f32, -0.06f32, 0.76f32), // Thick loaded comma/pat
        };

        let vc_raw = v - wave_amp * (u * 3.14159).sin();
        let width_scale = 1.0 + splay * (along01 - 0.5);
        let eff_hw = (half_w * width_scale).clamp(0.55, 0.88);
        let vn = vc_raw / eff_hw; // normalized width [-1, +1] inside ribbon

        // Scalloped viscous hog-bristle front/back ends
        let end_tooth = (value_noise2(1.5, vn * trenches * 0.9 + 3.0, seed + 11) - 0.5) * 0.10;
        let u_start = -0.86 + end_tooth * 0.7;
        let u_end = bead_u + 0.09 + end_tooth;

        let side_bump = (fbm2(u * 4.0, vn * 2.0 + 7.0, 2, seed + 23) - 0.5) * 0.045;
        let d_side = vn.abs() - (1.0 + side_bump);
        let d_u = (u_start - u).max(u - u_end);

        // Rounded buttery corners
        let corner_r = 0.14;
        let cx = (d_u + corner_r).max(0.0);
        let cy = (d_side * eff_hw + corner_r).max(0.0);
        let d_ribbon = (cx * cx + cy * cy).sqrt() - corner_r;
        let d_shape = d_ribbon.max(d_u).max(d_side * eff_hw);

        // Viscous crisp hard edge (softness 0.035..0.05)
        let alpha = smoothstep(0.035, -0.015, d_shape);

        // 5-9 deep incised parallel hog-bristle trenches
        let groove_warp = (fbm2(u * 2.4, vn * 3.5 + 1.3, 2, seed + 41) - 0.5) * 0.18;
        let groove_wave = ((vn + groove_warp) * trenches * TAU * 0.5).cos();
        // Sharpen trenches (V-shaped carved grooves with rounded paint ridges between them)
        let ridge_primary = (0.5 + 0.5 * groove_wave).powf(0.72);
        let ridge_secondary = 0.5 + 0.5 * ((vn * trenches * 2.0 + 1.1) * TAU * 0.5).sin();
        let bristle_profile = 0.78 * ridge_primary + 0.22 * ridge_secondary;

        // Base thick paint body with deep carved trenches [0.22..0.76]
        let mut h = 0.20 + 0.56 * bristle_profile;

        // Heavy squeezed-out lateral rims peaking sharply around |vn| ~= 0.85
        let rim_profile = (-(vn.abs() - 0.85).powi(2) / (2.0 * 0.085 * 0.085)).exp();
        let rim_u_env = smoothstep(u_start - 0.02, u_start + 0.22, u) * smoothstep(u_end + 0.04, bead_u - 0.06, u);
        let lateral_rim = rim_profile * rim_u_env * (0.85 + 0.15 * value_noise2(u * 5.0, vn * 4.0, seed + 59));

        // Terminal pushed-up paint bead around u ~= +0.80..0.82
        let bead_dist = (u - bead_u) / 0.09;
        let bead_v_env = smoothstep(1.04, 0.72, vn.abs());
        let term_bead = (-bead_dist * bead_dist).exp() * bead_v_env;

        // Combine sculpted 3D paint height
        h = (h + 0.42 * lateral_rim + 0.46 * term_bead).clamp(0.0, 1.0);
        // Slightly taper very front entry ramp
        h *= mix(0.68, 1.0, smoothstep(u_start, u_start + 0.16, u));

        // B = wet oil varnish gloss & extruded ridge-crest mask
        let ridge_crest = smoothstep(0.62, 0.94, h).max(lateral_rim * 0.95).max(term_bead);
        let gloss_b = (0.18 + 0.36 * ridge_primary + 0.54 * ridge_crest).clamp(0.0, 1.0);

        // A = dry-scrape void mask (solid in head/ridges, partial bristle-skip voids in deep tail trenches)
        let tail_scrape = smoothstep(0.38, 0.95, along01);
        let skip_noise = fbm2(u * 6.0, vn * trenches * 0.8, 2, seed + 83);
        let void_a = (1.0 - tail_scrape * (1.0 - bristle_profile) * smoothstep(0.32, 0.76, skip_noise) * 0.82)
            .max(lateral_rim * 0.9)
            .max(term_bead * 0.95)
            .clamp(0.0, 1.0);

        [alpha, h.clamp(0.0, 1.0), gloss_b, void_a]
    } else {
        // 3 Palette-Knife Slabs (variants 5, 6, 7 -> layers 13, 14, 15)
        let knife_id = variant - 5;
        let (half_w, skew, curve, cliff_side) = match knife_id {
            0 => (0.78f32, 0.10f32, 0.02f32, 1.0f32),  // Wide trowel slab, cliff on +v
            1 => (0.72f32, -0.22f32, -0.04f32, -1.0f32), // Angled painting-knife wedge, cliff on -v
            _ => (0.80f32, 0.16f32, 0.09f32, 1.0f32),  // Curved buttering-knife sweep
        };

        let vc = v - curve * (u * u - 0.25);
        let u_start = -0.84 + skew * vc;
        let u_stop = 0.78 - skew * 0.55 * vc;

        // Crisp geometric-organic blade boundary
        let edge_chip = (value_noise2(u * 5.0 + 2.0, vc * 4.0, seed + 17) - 0.5) * 0.03;
        let taper_head = if knife_id == 1 {
            mix(0.68, 1.04, smoothstep(-0.85, 0.25, u))
        } else {
            1.0
        };
        let eff_hw = half_w * taper_head + edge_chip;
        let d_side = vc.abs() - eff_hw;
        let d_u = (u_start - u).max(u - u_stop);

        // Razor-crisp palette knife edges (softness ~0.03)
        let corner_r = 0.06;
        let cx = (d_u + corner_r).max(0.0);
        let cy = (d_side + corner_r).max(0.0);
        let d_slab = (cx * cx + cy * cy).sqrt() - corner_r;
        let d_shape = d_slab.max(d_u).max(d_side);
        let alpha = smoothstep(0.030, -0.012, d_shape);

        // Flat sheared plateau (~0.65) with subtle perpendicular metal blade chatter
        let chatter_fine = (value_noise2(u * 26.0, vc * 1.8 + 4.0, seed + 31) - 0.5) * 0.07;
        let chatter_broad = (fbm2(u * 7.0, vc * 3.0, 2, seed + 47) - 0.5) * 0.06;
        // Slight bevel tilt toward the cliff side
        let vn_signed = (vc / eff_hw.max(0.1)) * cliff_side; // +1 at cliff edge, -1 at thin scraped edge
        let plateau = 0.63 + 0.05 * vn_signed + chatter_fine + chatter_broad;

        // Tall razor-sharp extruded 1.0 cliff ridge along one lateral edge & the stop end!
        let cliff_lat_d = (vn_signed - 0.87) / 0.075;
        let cliff_lat = (-cliff_lat_d * cliff_lat_d).exp() * smoothstep(u_start, u_start + 0.14, u);

        let cliff_end_d = (u - (u_stop - 0.055)) / 0.055;
        let cliff_end = (-cliff_end_d * cliff_end_d).exp() * smoothstep(1.02, 0.80, (vc / eff_hw.max(0.1)).abs());

        let cliff = cliff_lat.max(cliff_end);
        let h = (plateau + 0.42 * cliff).clamp(0.0, 1.0);

        // Glossy sheared knife face (~0.65) + blazing 1.0 extruded ridge-crest lip
        let gloss_b = (0.65 + chatter_fine * 1.1 + 0.35 * cliff).clamp(0.0, 1.0);

        // Dramatic dry-scrape voids on the thin / trailing half of the knife drag
        let scrape_zone = smoothstep(0.35, -0.85, vn_signed) * 0.65 + smoothstep(0.15, 0.85, along01) * 0.45;
        let scrape_chatter = fbm2(u * 11.0 + 3.0, vc * 9.0, 3, seed + 71);
        let dry_void = smoothstep(0.30, 0.72, scrape_chatter + 0.15 * (1.0 - scrape_zone));
        let void_a = mix(1.0, dry_void, scrape_zone.clamp(0.0, 0.92)).max(cliff).clamp(0.0, 1.0);

        [alpha, h, gloss_b, void_a]
    }
}

// ============================================================================
// Medium 2: Watercolor (Cold-Press Wash) — Layers 16..23
// 0..3: Organic Wet Blooms (fBm + Worley capillary lobes)
// 4..5: Cauliflower Backruns
// 6..7: Dry-Brush Calligraphic Tails
// R = capillary lobe alpha, G = internal bloom turbulence [0.45..1.0],
// B = jagged coffee-ring rim (outer 12..18%), A = dry-brush tooth mask
// ============================================================================

fn eval_watercolor_stamp(variant: u32, u: f32, v: f32) -> [f32; 4] {
    let seed = 3007u32 + variant * 251;
    let along01 = ((u + 0.90) / 1.80).clamp(0.0, 1.0);

    match variant {
        // 0..3: 4 Organic Wet Blooms
        0..=3 => {
            let (sx, sy, lobe_freq, lobe_amp) = match variant {
                0 => (1.12f32, 1.15f32, 5.0f32, 0.16f32), // Broad 5-lobe wet bloom
                1 => (1.04f32, 1.32f32, 4.0f32, 0.18f32), // Elongated swept wash blob
                2 => (1.18f32, 1.10f32, 6.0f32, 0.20f32), // Asymmetric multi-lobe splatter
                _ => (1.08f32, 1.20f32, 3.0f32, 0.17f32), // Twin-pool coalesced bloom
            };

            // Domain warp coordinates with smooth fBm for organic liquid flow
            let wx = (fbm2(u * 2.1 + 1.3, v * 2.1 + 4.7, 3, seed) - 0.5) * 0.34;
            let wy = (fbm2(u * 2.1 + 8.2, v * 2.1 + 2.1, 3, seed + 17) - 0.5) * 0.34;
            let pu = (u + wx) * sx;
            let pv = (v + wy) * sy;

            // Radial distance modulated by angular capillary lobes + cellular Worley edges
            let r_base = if variant == 3 {
                // Twin-pool coalesced distance field
                let d1 = ((pu + 0.24).powi(2) + (pv - 0.08).powi(2)).sqrt();
                let d2 = ((pu - 0.24).powi(2) + (pv + 0.08).powi(2)).sqrt();
                smin(d1, d2, 0.34) * 1.15
            } else {
                (pu * pu + pv * pv).sqrt()
            };

            let angle = pv.atan2(pu);
            let lobe_wave = (angle * lobe_freq + variant as f32 * 1.4).sin() * 0.55
                + (angle * (lobe_freq * 1.7 + 1.0) - 0.8).cos() * 0.45;
            let (w_f1, _) = worley2(pu * 2.8 + 5.0, pv * 2.8 + 3.0, seed + 43);
            let capillary_jit = (fbm2(pu * 5.2, pv * 5.2, 3, seed + 71) - 0.5) * 0.16;

            // Normalized organic radius: 0 at center, 1.0 at liquid boundary
            let radius_limit = (0.76 + lobe_amp * lobe_wave + 0.10 * (0.5 - w_f1) + capillary_jit).clamp(0.46, 0.90);
            let d_norm = r_base / radius_limit;

            let alpha = smoothstep(1.03, 0.89, d_norm);

            // Internal wet-on-wet cauliflower turbulence strictly in [0.45..1.0]
            let turb_a = fbm2(pu * 3.6 + 2.0, pv * 3.6 + 6.0, 3, seed + 97);
            let (w_int_f1, w_int_f2) = worley2(pu * 4.0 + 1.7, pv * 4.0 + 9.1, seed + 113);
            let cell_cloud = (w_int_f2 - w_int_f1).clamp(0.0, 1.0);
            let center_lift = smoothstep(0.0, 0.75, d_norm) * 0.14; // slightly paler diluted center
            let bloom_g = (0.46 + 0.32 * turb_a + 0.14 * cell_cloud + center_lift).clamp(0.45, 1.0);

            // Jagged coffee-ring rim peaking sharply in outer 12..18% (d_norm in [0.80..1.00])
            let rim_band = smoothstep(0.76, 0.88, d_norm) * smoothstep(1.06, 0.98, d_norm);
            let rim_jagged = 0.58 + 0.42 * fbm2(pu * 10.5, pv * 10.5, 2, seed + 139);
            let coffee_b = (rim_band * rim_jagged * 1.15).clamp(0.0, 1.0);

            // Subtle dry-brush/granulation tooth
            let tooth_a = (0.45 + 0.40 * turb_a + 0.15 * (1.0 - rim_band)).clamp(0.0, 1.0);

            [alpha, bloom_g, coffee_b, tooth_a]
        }

        // 4..5: 2 Cauliflower Backruns (dendritic pushed-pigment tide lines)
        4..=5 => {
            let is_tide = variant == 5;
            let wx = (fbm2(u * 2.6 + 3.0, v * 2.6 + 1.0, 3, seed + 11) - 0.5) * 0.36;
            let wy = (fbm2(u * 2.6 + 7.5, v * 2.6 + 5.2, 3, seed + 29) - 0.5) * 0.36;
            let pu = u + wx;
            let pv = v + wy;

            let r = (pu * pu + pv * pv).sqrt();
            let angle = pv.atan2(pu);

            // Radiating dendritic frond fingers
            let frond_n = fbm2(angle.cos() * 3.5 + pu * 2.0, angle.sin() * 3.5 + pv * 2.0, 3, seed + 53);
            let (wf1, wf2) = worley2(pu * 4.8 + 4.0, pv * 4.8 + 2.0, seed + 79);
            let veins = smoothstep(0.02, 0.24, wf2 - wf1);

            let rad_lim = (0.72 + 0.22 * (frond_n - 0.5) + 0.08 * (0.5 - wf1)).clamp(0.45, 0.90);
            let d_norm = r / rad_lim;
            let alpha = smoothstep(1.02, 0.90, d_norm);

            // Pushed-out pale core surging into dense backrun walls & radiating veins
            let surge = if is_tide {
                // Directional backrun pushing from -u toward a curved tide ridge at u ~= +0.25
                let tide_d = (pu - 0.22 + 0.18 * (pv * 3.2).cos()).abs();
                let internal_tide = (-tide_d * tide_d / (2.0 * 0.11 * 0.11)).exp();
                (0.45 + 0.48 * internal_tide + 0.22 * (1.0 - veins)).clamp(0.45, 1.0)
            } else {
                (0.45 + 0.26 * smoothstep(0.18, 0.85, d_norm) + 0.28 * (1.0 - veins)).clamp(0.45, 1.0)
            };

            // Sharp dendritic coffee-ring perimeter + internal backrun tide rim
            let outer_rim = smoothstep(0.77, 0.90, d_norm) * smoothstep(1.03, 0.94, d_norm);
            let inner_backrun = if is_tide {
                let tide_d = (pu - 0.24 + 0.18 * (pv * 3.2).cos()).abs();
                smoothstep(0.13, 0.02, tide_d) * 0.72 * smoothstep(0.95, 0.65, d_norm)
            } else {
                (1.0 - veins) * smoothstep(0.35, 0.85, d_norm) * 0.55
            };
            let coffee_b = (outer_rim * (0.75 + 0.35 * frond_n) + inner_backrun).clamp(0.0, 1.0);

            let tooth_a = (0.35 + 0.50 * veins + 0.15 * frond_n).clamp(0.0, 1.0);
            [alpha, surge, coffee_b, tooth_a]
        }

        // 6..7: 2 Dry-Brush Calligraphic Tails (strong dry-brush tooth in A)
        _ => {
            let is_flat_drag = variant == 7;
            let curve = if is_flat_drag { -0.06 } else { 0.09 } * (u * u - 0.3);
            let vc = v - curve;

            // Expressive loaded calligraphic belly tapering into splayed dry-brush tail
            let belly = if is_flat_drag {
                0.66 * smoothstep(-0.92, -0.68, u) * mix(1.0, 0.72, smoothstep(0.2, 0.92, u))
            } else {
                0.56 * smoothstep(-0.92, -0.52, u) * smoothstep(0.94, -0.10, u).powf(0.55)
            };

            let bristle_freq = if is_flat_drag { 20.0 } else { 14.0 };
            let streak_a = value_noise2(u * 2.2 + 1.5, vc * bristle_freq, seed + 13);
            let streak_b = fbm2(u * 7.5 + 4.0, vc * (bristle_freq * 0.7), 3, seed + 47);
            let streaks = 0.60 * streak_a + 0.40 * streak_b;

            let tail_dry = smoothstep(0.28, 0.95, along01);
            let d_side = vc.abs() - belly.max(0.04);
            let solid_env = smoothstep(0.06, -0.03, d_side) * smoothstep(-0.92, -0.78, u) * smoothstep(0.93, 0.65, u);

            // Strong dry-brush tooth skipping along the tail and outer edges
            let edge_dry = smoothstep(belly * 0.45, belly * 1.02, vc.abs());
            let dry_factor = (tail_dry * 0.85 + edge_dry * 0.55).clamp(0.0, 1.0);
            let tooth_break = smoothstep(dry_factor * 0.65 - 0.16, dry_factor * 0.65 + 0.12, streaks + 0.15);
            let alpha = (solid_env * mix(1.0, tooth_break, dry_factor * 0.92)).clamp(0.0, 1.0);

            // Internal pigment density [0.48..0.98]
            let bloom_g = (0.50 + 0.45 * (1.0 - tail_dry * 0.55) * (0.65 + 0.35 * streaks)).clamp(0.45, 1.0);

            // Subtle coffee-ring edge concentrated around the wetter loaded head
            let wet_head = 1.0 - smoothstep(0.0, 0.55, along01);
            let rim = smoothstep(belly * 0.70, belly * 0.98, vc.abs()) * wet_head;
            let coffee_b = (rim * (0.65 + 0.35 * streak_b)).clamp(0.0, 1.0);

            // Strong high-contrast dry-brush tooth mask in A
            let tooth_a = (mix(0.92, 0.18, dry_factor) * (0.35 + 0.85 * streaks)).clamp(0.0, 1.0);

            [alpha, bloom_g, coffee_b, tooth_a]
        }
    }
}

// ============================================================================
// Medium 3: Anime Cel (Hand-Painted NPR / Ghibli / Shinkai) — Layers 24..31
// 0..3: Chisel/Gouache Terminator Strokes
// 4..5: Ghibli Leaf Cluster Stamps (Kazuo Oga style canopies)
// 6..7: Tapered G-Pen Flicks
// R = crisp hard-edge silhouette, G = flat matte gouache body,
// B = dry-tooth terminator fringe, A = tapered flick tail
// ============================================================================

fn eval_anime_cel_stamp(variant: u32, u: f32, v: f32) -> [f32; 4] {
    let seed = 4009u32 + variant * 283;
    let along01 = ((u + 0.90) / 1.80).clamp(0.0, 1.0);

    match variant {
        // 0..3: 4 Chisel / Gouache Terminator Strokes
        0..=3 => {
            let (d_shape, fringe_tooth) = match variant {
                // 0: Crisp lenticular almond gouache dab
                0 => {
                    let w = 0.62 * (1.0 - (u / 0.88).powi(2)).max(0.0).powf(0.75);
                    let jitter = (fbm2(u * 4.5, v * 4.5, 2, seed) - 0.5) * 0.03;
                    let d = (v.abs() - (w + jitter)).max(u.abs() - 0.88);
                    let teeth = value_noise2(u * 14.0, v * 16.0, seed + 19);
                    (d, teeth)
                }
                // 1: Angled chisel-marker stroke
                1 => {
                    let skew = 0.22 * v;
                    let d_u = (u - skew).abs() - 0.78;
                    let d_v = v.abs() - 0.58;
                    let corner = 0.07;
                    let cx = (d_u + corner).max(0.0);
                    let cy = (d_v + corner).max(0.0);
                    let d = ((cx * cx + cy * cy).sqrt() - corner).max(d_u).max(d_v);
                    let teeth = value_noise2(u * 4.0, v * 26.0, seed + 37);
                    (d, teeth)
                }
                // 2: Curved crescent terminator swipe
                2 => {
                    let arc_v = v - 0.16 * (u * u - 0.35);
                    let w = 0.56 * (1.0 - (u / 0.89).powi(2)).max(0.0).powf(0.60);
                    let d = (arc_v.abs() - w).max(u.abs() - 0.89);
                    let teeth = value_noise2(u * 10.0, arc_v * 20.0, seed + 59);
                    (d, teeth)
                }
                // 3: Blunt poster-color gouache block
                _ => {
                    let wobble = (fbm2(u * 3.5 + 2.0, v * 3.5, 2, seed + 7) - 0.5) * 0.04;
                    let d_u = u.abs() - (0.82 + wobble);
                    let d_v = v.abs() - (0.68 + wobble);
                    let corner = 0.11;
                    let cx = (d_u + corner).max(0.0);
                    let cy = (d_v + corner).max(0.0);
                    let d = ((cx * cx + cy * cy).sqrt() - corner).max(d_u).max(d_v);
                    let teeth = value_noise2(u * 6.0, v * 22.0, seed + 73);
                    (d, teeth)
                }
            };

            // Razor-crisp hard edge with tiny dry-tooth notch along perimeter
            let edge_zone = smoothstep(-0.16, 0.02, d_shape) * smoothstep(0.06, -0.02, d_shape);
            let notch = (fringe_tooth - 0.5) * 0.035 * smoothstep(0.30, 0.95, along01);
            let alpha = smoothstep(0.024, -0.014, d_shape + notch);

            // Flat matte gouache body (~0.90..0.97)
            let matte_grain = (value_noise2(u * 12.0, v * 12.0, seed + 91) - 0.5) * 0.04;
            let gouache_g = (0.93 + matte_grain).clamp(0.86, 0.98);

            // Dry-tooth terminator fringe peaking sharply along outer rim and trailing edge
            let fringe_b = ((edge_zone * 0.85 + smoothstep(0.62, 0.96, along01) * 0.45) * (0.45 + 0.65 * fringe_tooth))
                .clamp(0.0, 1.0);

            // Tapered flick tail in A
            let tail_a = smoothstep(0.96, 0.15, along01).powf(0.45).clamp(0.0, 1.0);

            [alpha, gouache_g, fringe_b, tail_a]
        }

        // 4..5: 2 Ghibli Leaf Cluster Stamps (Kazuo Oga painted foliage canopies)
        4..=5 => {
            // Each leaf: (cx, cy, angle_rad, half_len, half_wid, layer_shade)
            const OGA_BROAD: [(f32, f32, f32, f32, f32, f32); 9] = [
                (0.00, 0.00, 0.18, 0.34, 0.21, 0.96),   // Center anchor leaf (guarantees solid center!)
                (-0.34, -0.18, -0.45, 0.33, 0.19, 0.86),
                (0.32, -0.22, 0.52, 0.32, 0.18, 0.94),
                (-0.26, 0.28, 0.65, 0.31, 0.19, 0.80),
                (0.28, 0.26, -0.58, 0.33, 0.18, 0.88),
                (-0.56, 0.06, -0.12, 0.28, 0.16, 0.76),
                (0.54, 0.02, 0.24, 0.29, 0.16, 0.92),
                (0.02, -0.46, 0.05, 0.30, 0.17, 0.98),
                (-0.04, 0.48, -0.20, 0.29, 0.17, 0.74),
            ];
            const OGA_SWEPT: [(f32, f32, f32, f32, f32, f32); 11] = [
                (0.00, 0.00, 0.14, 0.36, 0.16, 0.96),   // Center anchor leaf
                (-0.36, -0.12, 0.28, 0.34, 0.14, 0.90),
                (0.36, -0.10, 0.05, 0.33, 0.14, 0.95),
                (-0.22, -0.34, 0.42, 0.31, 0.13, 0.98),
                (0.18, -0.38, 0.22, 0.30, 0.13, 0.97),
                (-0.24, 0.28, -0.05, 0.32, 0.14, 0.80),
                (0.24, 0.26, -0.18, 0.32, 0.14, 0.84),
                (-0.58, 0.10, 0.35, 0.26, 0.12, 0.78),
                (0.56, 0.08, -0.12, 0.27, 0.12, 0.88),
                (-0.02, 0.48, 0.08, 0.28, 0.13, 0.74),
                (0.42, -0.32, 0.18, 0.25, 0.11, 0.96),
            ];

            let leaves: &[(f32, f32, f32, f32, f32, f32)] = if variant == 4 {
                &OGA_BROAD
            } else {
                &OGA_SWEPT
            };

            let mut best_d = 10.0f32;
            let mut best_shade = 0.88f32;
            let mut best_tip = 0.0f32;
            let mut best_taper = 0.8f32;

            for &(cx, cy, ang, hl, hw, shade) in leaves {
                let dx = u - cx;
                let dy = v - cy;
                let (s, c) = ang.sin_cos();
                let lu = (c * dx + s * dy) / hl;
                let lv = (-s * dx + c * dy) / hw;

                // Painted almond/teardrop leaf profile: rounder base at lu=-1, crisp point at lu=+1
                let leaf_w = (1.0 - lu * lu).max(0.0).powf(0.62) * (1.0 - 0.22 * lu);
                let d_leaf = (lv.abs() - leaf_w) * hw;
                let d_end = (lu.abs() - 1.0) * hl;
                let d = d_leaf.max(d_end);

                if d < best_d {
                    best_d = d;
                    best_shade = shade;
                    best_tip = smoothstep(0.15, 0.95, lu) * smoothstep(0.04, -0.02, d);
                    best_taper = smoothstep(1.05, -0.45, lu);
                }
            }

            // Subtle hand-painted brush edge wobble
            let brush_jit = (fbm2(u * 8.0, v * 8.0, 2, seed + 23) - 0.5) * 0.022;
            let alpha = smoothstep(0.022, -0.012, best_d + brush_jit);

            // Layered matte gouache body (rich Oga depth between overlapping leaves)
            let gouache_g = (best_shade + (value_noise2(u * 14.0, v * 14.0, seed + 61) - 0.5) * 0.04)
                .clamp(0.70, 0.99);

            // Leaf-tip & sunlit-edge gouache fringe in B
            let sunlit = smoothstep(0.45, -0.55, v) * 0.35;
            let fringe_b = (0.20 + 0.65 * best_tip + sunlit).clamp(0.0, 1.0);

            // Per-leaf stroke taper in A
            let taper_a = (0.35 + 0.65 * best_taper).clamp(0.0, 1.0);

            [alpha, gouache_g, fringe_b, taper_a]
        }

        // 6..7: 2 Tapered G-Pen Flicks
        _ => {
            let is_slash = variant == 7;
            let curve = if is_slash { 0.14 } else { -0.08 } * (u * u - 0.30);
            let vc = v - curve;

            // Sharp pressure belly near u = -0.35, whipping to a razor point at u = +0.90
            let pressure = if is_slash {
                let head = smoothstep(-0.88, -0.35, u).powf(0.80);
                let whip = smoothstep(0.90, -0.35, u).powf(1.35);
                0.36 * head * whip
            } else {
                let head = smoothstep(-0.88, -0.25, u).powf(0.70);
                let whip = smoothstep(0.90, -0.25, u).powf(1.25);
                0.32 * head * whip
            };

            let d = (vc.abs() - pressure).max(u.abs() - 0.90);
            let alpha = smoothstep(0.020, -0.010, d);

            let gouache_g = 0.96;
            let tip_glint = smoothstep(0.15, 0.88, along01);
            let fringe_b = (0.20 + 0.68 * tip_glint).clamp(0.0, 1.0);
            let flick_a = (pressure / 0.34).clamp(0.0, 1.0);

            [alpha, gouache_g, fringe_b, flick_a]
        }
    }
}

// ============================================================================
// Tileable Paper / Canvas Substrate Layers (256x256x4, Strictly Periodic)
// ============================================================================

/// Layer 0: Fine Primed Linen Weave (Oil) — crisp orthogonal warp/weft + subtle fiber twist.
fn build_fine_linen_layer(size: usize) -> (Vec<f32>, Vec<f32>, f32) {
    let n_threads = 32.0f32; // 32 full over-under pairs per 256px (8px cycle)
    let mut raw = vec![0.0f32; size * size];
    let mut pore = vec![0.0f32; size * size];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;

            // Periodic per-thread slight width/height irregularity
            let warp_id = (u * n_threads * 2.0).floor() as i32;
            let weft_id = (v * n_threads * 2.0).floor() as i32;
            let warp_var = 0.90 + 0.20 * hash1_periodic(warp_id, (n_threads * 2.0) as i32, 101);
            let weft_var = 0.90 + 0.20 * hash1_periodic(weft_id, (n_threads * 2.0) as i32, 211);

            let pu = u * n_threads * TAU;
            let pv = v * n_threads * TAU;

            // Cylindrical thread cross-sections (abs(sin) rounded arches)
            let warp_arch = (pu.sin().abs()).powf(0.55) * warp_var;
            let weft_arch = (pv.sin().abs()).powf(0.55) * weft_var;

            // Plain weave over-under alternation: positive where warp is over, negative where weft is over
            let over_under = pu.sin() * pv.sin();
            let warp_lift = 0.5 + 0.5 * (over_under * 2.5).tanh();

            // Subtle helical fiber twist along each yarn
            let warp_twist = 0.5 + 0.5 * ((u * n_threads * 4.0 + v * n_threads * 6.0) * TAU).sin();
            let weft_twist = 0.5 + 0.5 * ((v * n_threads * 4.0 - u * n_threads * 6.0) * TAU).sin();

            let warp_h = warp_arch * (0.86 + 0.14 * warp_twist);
            let weft_h = weft_arch * (0.86 + 0.14 * weft_twist);
            let weave_h = warp_h * (0.58 + 0.42 * warp_lift) + weft_h * (0.58 + 0.42 * (1.0 - warp_lift));

            // Gentle primed-gesso micro-variation
            let gesso = periodic_fbm(u, v, 8, 3, 307) * 0.20;
            let h = weave_h * 0.80 + gesso;

            // Square weave interstices (deep pores where both warp and weft cross zero)
            let interstice = (1.0 - warp_arch.clamp(0.0, 1.0)) * (1.0 - weft_arch.clamp(0.0, 1.0));

            let idx = y * size + x;
            raw[idx] = h;
            pore[idx] = interstice;
        }
    }

    let height = normalize_paper_height(&raw, 0.23);
    let mut valley = vec![0.0f32; size * size];
    for i in 0..valley.len() {
        let low_h = smoothstep(0.60, 0.10, height[i]);
        valley[i] = (0.58 * low_h + 0.42 * smoothstep(0.06, 0.55, pore[i])).clamp(0.0, 1.0);
    }

    (height, valley, 2.2)
}

/// Layer 1: Coarse Heavy Raw Linen (Impasto) — hand-stretched woven duck canvas with organic slubs & waviness.
fn build_coarse_linen_layer(size: usize) -> (Vec<f32>, Vec<f32>, f32) {
    let n_threads = 16.0f32; // Bold heavy duck canvas (16px over-under cycle)
    let mut raw = vec![0.0f32; size * size];
    let mut pore = vec![0.0f32; size * size];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;

            // Multi-scale periodic fabric stretch & hand-loom waviness (breaks mechanical grid)
            let wave_u = (periodic_fbm(u, v, 4, 2, 401) - 0.5) * 0.024
                + (periodic_value_noise(u, v, 12, 403) - 0.5) * 0.008;
            let wave_v = (periodic_fbm(u, v, 4, 2, 409) - 0.5) * 0.024
                + (periodic_value_noise(u, v, 12, 413) - 0.5) * 0.008;
            let u_w = (u + wave_u).rem_euclid(1.0);
            let v_w = (v + wave_v).rem_euclid(1.0);

            let warp_id = (u_w * n_threads * 2.0).floor() as i32;
            let weft_id = (v_w * n_threads * 2.0).floor() as i32;

            // Per-yarn thickness + along-yarn organic linen slubs (varies along thread length!)
            let warp_base = 0.80 + 0.34 * hash1_periodic(warp_id, (n_threads * 2.0) as i32, 419);
            let weft_base = 0.80 + 0.34 * hash1_periodic(weft_id, (n_threads * 2.0) as i32, 431);
            let warp_along_slub = 0.78 + 0.44 * periodic_fbm(u_w, v_w, 8, 2, 439);
            let weft_along_slub = 0.78 + 0.44 * periodic_fbm((u_w + 0.31).rem_euclid(1.0), (v_w + 0.19).rem_euclid(1.0), 8, 2, 449);
            let warp_slub = warp_base * warp_along_slub;
            let weft_slub = weft_base * weft_along_slub;

            // Slight per-yarn duty-cycle thickness jitter so gaps aren't uniform checkerboards
            let warp_phase_jit = (periodic_value_noise(u_w, v_w, 16, 457) - 0.5) * 0.42;
            let weft_phase_jit = (periodic_value_noise(u_w, v_w, 16, 463) - 0.5) * 0.42;
            let pu = u_w * n_threads * TAU + warp_phase_jit;
            let pv = v_w * n_threads * TAU + weft_phase_jit;

            // Organic rounded heavy yarns with natural variable fullness
            let warp_arch = (pu.sin().abs()).powf(0.62) * warp_slub;
            let weft_arch = (pv.sin().abs()).powf(0.62) * weft_slub;

            // Softened plain-weave over-under alternation (less rigid checkerboard contrast)
            let over_under = (u_w * n_threads * TAU).sin() * (v_w * n_threads * TAU).sin();
            let warp_lift = 0.5 + 0.5 * (over_under * 1.9).tanh();

            // Multi-ply twisted linen fibers along yarn direction
            let warp_ply = 0.5 + 0.5 * ((u_w * n_threads * 5.0 + v_w * n_threads * 3.0) * TAU).sin();
            let weft_ply = 0.5 + 0.5 * ((v_w * n_threads * 5.0 - u_w * n_threads * 3.0) * TAU).sin();

            let warp_h = warp_arch * (0.82 + 0.18 * warp_ply);
            let weft_h = weft_arch * (0.82 + 0.18 * weft_ply);
            // Smoothly blend warp/weft with organic priming fill instead of hard max checkerboard
            let weave_cross = warp_h * (0.48 + 0.38 * warp_lift) + weft_h * (0.48 + 0.38 * (1.0 - warp_lift));
            let weave_peak = (warp_h * (0.55 + 0.45 * warp_lift)).max(weft_h * (0.55 + 0.45 * (1.0 - warp_lift)));
            let weave_h = mix(weave_cross * 0.72, weave_peak, 0.58);

            // Hand-primed raw duck canvas undulation + fibrous slub pulp
            let macro_undul = periodic_fbm(u, v, 4, 3, 443);
            let fiber_grit = periodic_fbm(u, v, 16, 3, 479);
            let h = weave_h * 0.68 + macro_undul * 0.18 + fiber_grit * 0.18;

            let interstice = (1.0 - (warp_arch * 0.85).clamp(0.0, 1.0)) * (1.0 - (weft_arch * 0.85).clamp(0.0, 1.0));

            let idx = y * size + x;
            raw[idx] = h;
            pore[idx] = interstice;
        }
    }

    let height = normalize_paper_height(&raw, 0.25);
    let mut valley = vec![0.0f32; size * size];
    for i in 0..valley.len() {
        let low_h = smoothstep(0.60, 0.10, height[i]);
        valley[i] = (0.65 * low_h + 0.35 * smoothstep(0.05, 0.52, pore[i])).clamp(0.0, 1.0);
    }

    (height, valley, 2.9)
}

/// Layer 2: 300gsm Cold-Press Cotton Rag (Watercolor) — ZERO weave!
/// Fine authentic cold-press tooth (`44..96` periodic Worley dimples -> ~3-6px tooth) blended
/// with multi-octave cotton fiber fBm and soft velvety granulation valleys in G.
fn build_cold_press_rag_layer(size: usize) -> (Vec<f32>, Vec<f32>, f32) {
    let mut raw = vec![0.0f32; size * size];
    let mut pit = vec![0.0f32; size * size];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;

            // Gentle isotropic domain warp breaks any cell regularity cleanly
            let wu = (u + (periodic_fbm(u, v, 12, 2, 503) - 0.5) * 0.018).rem_euclid(1.0);
            let wv = (v + (periodic_fbm(u, v, 12, 2, 521) - 0.5) * 0.018).rem_euclid(1.0);

            // Fine authentic 300gsm Arches cold-press tooth (~4.0-5.8px dimples, zero coarse polka-dots)
            let (f1_44, f2_44) = periodic_worley(wu, wv, 44, 541);
            let (f1_64, f2_64) = periodic_worley(wu, wv, 64, 557);
            let (f1_96, _) = periodic_worley(wu, wv, 96, 571);

            // Soft organic cotton hills & felt-press valleys (blending F1 with F2-F1 cellular ridges
            // avoids circular dot artifacts and reads like genuine pressed rag pulp)
            let tooth_44 = mix(smoothstep(0.06, 0.78, f1_44), smoothstep(0.02, 0.45, f2_44 - f1_44), 0.35);
            let tooth_64 = mix(smoothstep(0.06, 0.76, f1_64), smoothstep(0.02, 0.42, f2_64 - f1_64), 0.30);
            let tooth_96 = smoothstep(0.08, 0.72, f1_96);

            // Multi-octave pressed cotton fibers + gentle handmade paper sheet clouding
            let cotton_fbm = periodic_fbm(u, v, 16, 4, 587);
            let cotton_mat = periodic_fbm((u + 0.37).rem_euclid(1.0), (v + 0.61).rem_euclid(1.0), 32, 3, 601);
            let sheet_soft = periodic_fbm(u, v, 6, 2, 619);

            let h = 0.26 * tooth_44
                + 0.22 * tooth_64
                + 0.12 * tooth_96
                + 0.22 * cotton_fbm
                + 0.11 * cotton_mat
                + 0.07 * sheet_soft;

            // Soft velvety granulation pit transitions (fine valleys without speckled dots)
            let valley_44 = smoothstep(0.58, 0.08, f1_44);
            let valley_64 = smoothstep(0.55, 0.08, f1_64);
            let fiber_trough = smoothstep(0.68, 0.22, cotton_fbm);
            let gran_pit = (0.42 * valley_44 + 0.33 * valley_64 + 0.25 * fiber_trough).clamp(0.0, 1.0);

            let idx = y * size + x;
            raw[idx] = h;
            pit[idx] = gran_pit;
        }
    }

    let height = normalize_paper_height(&raw, 0.22);
    let mut valley = vec![0.0f32; size * size];
    for i in 0..valley.len() {
        let low_h = smoothstep(0.72, 0.12, height[i]);
        valley[i] = (0.58 * low_h + 0.42 * pit[i]).clamp(0.0, 1.0);
    }

    (height, valley, 2.2)
}

/// Layer 3: Smooth Anime Bristol Board (AnimeCel) — ultra-fine subtle paper tooth (`sigma ~= 0.08`).
fn build_anime_bristol_layer(size: usize) -> (Vec<f32>, Vec<f32>, f32) {
    let mut raw = vec![0.0f32; size * size];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;

            // Fine smooth illustration board tooth + faint micro-pulp
            let fine = periodic_fbm(u, v, 32, 3, 701);
            let pulp = periodic_fbm(u, v, 8, 2, 719);
            let grit = periodic_value_noise(u, v, 128, 733);

            raw[y * size + x] = 0.50 * fine + 0.22 * pulp + 0.28 * grit;
        }
    }

    // Center smoothly around 0.50 with target sigma ~= 0.08
    let (mean, std) = mean_std(&raw);
    let inv_std = 1.0 / std.max(1e-5);
    let mut height = vec![0.0f32; size * size];
    let mut valley = vec![0.0f32; size * size];

    for i in 0..raw.len() {
        let h = (0.50 + (raw[i] - mean) * inv_std * 0.08).clamp(0.02, 0.98);
        height[i] = h;
        valley[i] = smoothstep(0.56, 0.30, h) * 0.35;
    }

    // Near-flat micro-normal for clean cel shading
    (height, valley, 0.35)
}

/// Histogram-normalize paper height to `[0.02, 0.98]` while shaping contrast toward `target_sigma`.
fn normalize_paper_height(raw: &[f32], target_sigma: f32) -> Vec<f32> {
    let mut sorted = raw.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let p01 = sorted[(n as f32 * 0.008) as usize];
    let p99 = sorted[((n as f32 * 0.992) as usize).min(n - 1)];
    let span = (p99 - p01).max(1e-6);

    let mut norm: Vec<f32> = raw.iter().map(|&v| ((v - p01) / span).clamp(0.0, 1.0)).collect();

    // Gently shape contrast toward target_sigma if natural spread is slightly narrower or wider
    let (mean, std) = mean_std(&norm);
    if std > 1e-4 {
        let gain = (target_sigma / std).clamp(0.75, 1.45);
        for v in &mut norm {
            *v = (0.5 + (*v - mean) * gain).clamp(0.0, 1.0);
        }
    }

    // Exact linear stretch into [0.02, 0.98]
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in &norm {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let range = (mx - mn).max(1e-6);
    for v in &mut norm {
        *v = 0.02 + ((*v - mn) / range) * 0.96;
    }
    norm
}

fn mean_std(vals: &[f32]) -> (f32, f32) {
    let n = vals.len().max(1) as f64;
    let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = vals
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    (mean as f32, var.sqrt() as f32)
}

// ============================================================================
// Deterministic Math, Noise, and Periodic Field Primitives
// ============================================================================

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    mix(b, a, h) - k * h * (1.0 - h)
}

#[inline]
fn border_guard(u: f32, v: f32) -> f32 {
    smoothstep(0.97, 0.89, u.abs()) * smoothstep(0.97, 0.89, v.abs())
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash2_f32(ix: i32, iy: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (ix as u32)
            .wrapping_mul(374_761_393)
            .wrapping_add((iy as u32).wrapping_mul(668_265_263))
            .wrapping_add(seed.wrapping_mul(2_246_822_519)),
    );
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn hash1_periodic(i: i32, period: i32, seed: u32) -> f32 {
    let w = i.rem_euclid(period) as u32;
    let h = hash_u32(w.wrapping_mul(374_761_393).wrapping_add(seed.wrapping_mul(668_265_263)));
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn value_noise2(x: f32, y: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = quintic(x - ix as f32);
    let fy = quintic(y - iy as f32);

    let a = hash2_f32(ix, iy, seed);
    let b = hash2_f32(ix + 1, iy, seed);
    let c = hash2_f32(ix, iy + 1, seed);
    let d = hash2_f32(ix + 1, iy + 1, seed);

    mix(mix(a, b, fx), mix(c, d, fx), fy)
}

fn fbm2(x: f32, y: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = 1.0f32;
    for oct in 0..octaves {
        sum += amp * value_noise2(x * freq, y * freq, seed + oct * 31);
        norm += amp;
        freq *= 2.03;
        amp *= 0.5;
    }
    sum / norm.max(1e-5)
}

fn worley2(x: f32, y: f32, seed: u32) -> (f32, f32) {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut f1 = 10.0f32;
    let mut f2 = 10.0f32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let px = cx as f32 + 0.12 + 0.76 * hash2_f32(cx, cy, seed);
            let py = cy as f32 + 0.12 + 0.76 * hash2_f32(cx, cy, seed + 997);
            let d = ((px - x) * (px - x) + (py - y) * (py - y)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, f2)
}

fn periodic_value_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = quintic(x - ix as f32);
    let fy = quintic(y - iy as f32);

    let x0 = ix.rem_euclid(period);
    let x1 = (ix + 1).rem_euclid(period);
    let y0 = iy.rem_euclid(period);
    let y1 = (iy + 1).rem_euclid(period);

    let a = hash2_f32(x0, y0, seed);
    let b = hash2_f32(x1, y0, seed);
    let c = hash2_f32(x0, y1, seed);
    let d = hash2_f32(x1, y1, seed);

    mix(mix(a, b, fx), mix(c, d, fx), fy)
}

fn periodic_fbm(u: f32, v: f32, base_period: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut period = base_period;
    for oct in 0..octaves {
        sum += amp * periodic_value_noise(u, v, period, seed + oct * 37);
        norm += amp;
        period *= 2;
        amp *= 0.5;
    }
    sum / norm.max(1e-5)
}

fn periodic_worley(u: f32, v: f32, period: i32, seed: u32) -> (f32, f32) {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut f1 = 10.0f32;
    let mut f2 = 10.0f32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let wx = cx.rem_euclid(period);
            let wy = cy.rem_euclid(period);
            let px = cx as f32 + 0.10 + 0.80 * hash2_f32(wx, wy, seed);
            let py = cy as f32 + 0.10 + 0.80 * hash2_f32(wx, wy, seed + 1237);
            let d = ((px - x) * (px - x) + (py - y) * (py - y)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, f2)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brush_atlas_mip_byte_lengths_match_contract() {
        let mips = generate_brush_atlas_mips();
        assert_eq!(mips.len(), BRUSH_ATLAS_MIPS as usize);
        for (m, mip) in mips.iter().enumerate() {
            let s = (BRUSH_ATLAS_SIZE >> m) as usize;
            let expected = s * s * 4 * BRUSH_ATLAS_LAYERS as usize;
            assert_eq!(mip.len(), expected, "brush mip {m} byte length mismatch");
        }
    }

    #[test]
    fn paper_atlas_mip_byte_lengths_match_contract() {
        let mips = generate_paper_atlas_mips();
        assert_eq!(mips.len(), PAPER_ATLAS_MIPS as usize);
        for (m, mip) in mips.iter().enumerate() {
            let s = (PAPER_ATLAS_SIZE >> m) as usize;
            let expected = s * s * 4 * PAPER_ATLAS_LAYERS as usize;
            assert_eq!(mip.len(), expected, "paper mip {m} byte length mismatch");
        }
    }

    #[test]
    fn brush_stamps_have_nonzero_center_and_zero_border_alpha() {
        let mips = generate_brush_atlas_mips();
        let mip0 = &mips[0];
        let s = BRUSH_ATLAS_SIZE as usize;
        let stride = s * s * 4;

        for layer in 0..BRUSH_ATLAS_LAYERS as usize {
            let base = layer * stride;

            // Outermost border ring must be strictly zero alpha (no ClampToEdge smear).
            for i in 0..s {
                assert_eq!(mip0[base + i * 4], 0, "layer {layer} top border non-zero at x={i}");
                assert_eq!(
                    mip0[base + ((s - 1) * s + i) * 4],
                    0,
                    "layer {layer} bottom border non-zero at x={i}"
                );
                assert_eq!(
                    mip0[base + (i * s) * 4],
                    0,
                    "layer {layer} left border non-zero at y={i}"
                );
                assert_eq!(
                    mip0[base + (i * s + (s - 1)) * 4],
                    0,
                    "layer {layer} right border non-zero at y={i}"
                );
            }

            // Center region must carry substantial non-zero alpha.
            let mut center_sum = 0u32;
            let mut center_max = 0u8;
            for y in (s / 2 - 4)..(s / 2 + 4) {
                for x in (s / 2 - 4)..(s / 2 + 4) {
                    let a = mip0[base + (y * s + x) * 4];
                    center_sum += a as u32;
                    center_max = center_max.max(a);
                }
            }
            assert!(
                center_max >= 160 && center_sum / 64 >= 80,
                "layer {layer} center alpha too weak (max={center_max}, mean={})",
                center_sum / 64
            );
        }
    }

    #[test]
    fn brush_mediums_are_statistically_distinct() {
        let mips = generate_brush_atlas_mips();
        let mip0 = &mips[0];
        let s = BRUSH_ATLAS_SIZE as usize;
        let stride = s * s * 4;

        // Per-medium average (G, B, hard_edge_frac) over covered pixels (R > 32)
        let mut stats = [(0.0f64, 0.0f64, 0.0f64); 4];
        for m in 0..4 {
            let mut g_sum = 0.0f64;
            let mut b_sum = 0.0f64;
            let mut hard_cnt = 0u64;
            let mut cov_cnt = 0u64;

            for v in 0..8 {
                let base = (m * 8 + v) * stride;
                for p in 0..(s * s) {
                    let r = mip0[base + p * 4];
                    if r > 32 {
                        cov_cnt += 1;
                        if r > 220 {
                            hard_cnt += 1;
                        }
                        g_sum += mip0[base + p * 4 + 1] as f64 / 255.0;
                        b_sum += mip0[base + p * 4 + 2] as f64 / 255.0;
                    }
                }
            }

            assert!(cov_cnt > 10_000, "medium {m} has unexpectedly low coverage");
            stats[m] = (
                g_sum / cov_cnt as f64,
                b_sum / cov_cnt as f64,
                hard_cnt as f64 / cov_cnt as f64,
            );
        }

        // Oil has shallow relief G (< 0.36); Impasto has much thicker 3D relief G (> 0.50).
        assert!(
            stats[0].0 < 0.36 && stats[1].0 > 0.50,
            "expected Oil G < 0.36 and Impasto G > 0.50, got Oil={:.3}, Impasto={:.3}",
            stats[0].0,
            stats[1].0
        );

        // AnimeCel has flat high-value matte gouache G (> 0.80) and crisp hard edges (> 0.78).
        assert!(
            stats[3].0 > 0.80 && stats[3].2 > 0.78,
            "expected AnimeCel high flat gouache G & hard edges, got G={:.3}, hard={:.3}",
            stats[3].0,
            stats[3].2
        );

        // Watercolor blooms (layers 16..20) peak coffee-ring B near outer perimeter vs deep center.
        let mut rim_b_sum = 0.0f64;
        let mut rim_cnt = 0u64;
        let mut core_b_sum = 0.0f64;
        let mut core_cnt = 0u64;
        for layer in 16..20usize {
            let base = layer * stride;
            for y in 0..s {
                let v = ((y as f32 + 0.5) / s as f32) * 2.0 - 1.0;
                for x in 0..s {
                    let u = ((x as f32 + 0.5) / s as f32) * 2.0 - 1.0;
                    let idx = base + (y * s + x) * 4;
                    let r = mip0[idx];
                    let b = mip0[idx + 2] as f64 / 255.0;
                    let rad = (u * u + v * v).sqrt();
                    if r > 40 && rad < 0.30 {
                        core_b_sum += b;
                        core_cnt += 1;
                    } else if r > 40 && r < 235 && rad > 0.52 {
                        rim_b_sum += b;
                        rim_cnt += 1;
                    }
                }
            }
        }
        let core_b = core_b_sum / core_cnt.max(1) as f64;
        let rim_b = rim_b_sum / rim_cnt.max(1) as f64;
        assert!(
            rim_b > core_b + 0.25,
            "Watercolor coffee-ring B should peak near outer edge (rim={rim_b:.3}, core={core_b:.3})"
        );
    }

    #[test]
    fn paper_layers_have_full_contrast_seamless_wrap_and_valid_normals() {
        let mips = generate_paper_atlas_mips();
        let mip0 = &mips[0];
        let s = PAPER_ATLAS_SIZE as usize;
        let stride = s * s * 4;

        let mut layer_r: Vec<Vec<f32>> = Vec::with_capacity(PAPER_ATLAS_LAYERS as usize);

        for layer in 0..PAPER_ATLAS_LAYERS as usize {
            let base = layer * stride;
            let mut r_vals = Vec::with_capacity(s * s);
            let mut g_vals = Vec::with_capacity(s * s);
            let mut min_r = 1.0f32;
            let mut max_r = 0.0f32;

            for p in 0..(s * s) {
                let r = mip0[base + p * 4] as f32 / 255.0;
                let g = mip0[base + p * 4 + 1] as f32 / 255.0;
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                r_vals.push(r);
                g_vals.push(g);
            }

            let (_, std_r) = mean_std(&r_vals);
            if layer < 3 {
                assert!(
                    min_r <= 0.05 && max_r >= 0.95,
                    "paper layer {layer} range too narrow: [{min_r:.3}, {max_r:.3}]"
                );
                assert!(
                    std_r > 0.16 && std_r < 0.34,
                    "paper layer {layer} std_dev out of target band: {std_r:.3}"
                );
            } else {
                assert!(
                    std_r > 0.04 && std_r < 0.13,
                    "Anime Bristol layer 3 std_dev should be smooth (~0.08), got {std_r:.3}"
                );
            }

            if layer == 2 {
                let (_, std_g) = mean_std(&g_vals);
                assert!(
                    std_g > 0.12,
                    "Cold-Press Rag granulation pit mask G should have strong contrast, got std={std_g:.3}"
                );
            }

            // Verify periodic wrap-around continuity (seam step comparable to mean interior step).
            let mut seam_diff = 0.0f64;
            let mut interior_diff = 0.0f64;
            for i in 0..s {
                seam_diff += (r_vals[i * s] - r_vals[i * s + (s - 1)]).abs() as f64;
                seam_diff += (r_vals[i] - r_vals[(s - 1) * s + i]).abs() as f64;
                for &k in &[s / 4, s / 2, (3 * s) / 4] {
                    interior_diff += (r_vals[i * s + k] - r_vals[i * s + (k - 1)]).abs() as f64;
                    interior_diff += (r_vals[k * s + i] - r_vals[(k - 1) * s + i]).abs() as f64;
                }
            }
            let mean_interior_diff = interior_diff / 3.0;
            assert!(
                seam_diff <= mean_interior_diff * 1.45 + 1e-3,
                "paper layer {layer} wrap seam discontinuity detected (seam={seam_diff:.3}, interior={mean_interior_diff:.3})"
            );

            layer_r.push(r_vals);
        }

        // Verify distinct substrates across all layer pairs (non-identical patterns).
        for a in 0..PAPER_ATLAS_LAYERS as usize {
            for b in (a + 1)..PAPER_ATLAS_LAYERS as usize {
                let l1: f64 = layer_r[a]
                    .iter()
                    .zip(&layer_r[b])
                    .map(|(x, y)| (x - y).abs() as f64)
                    .sum::<f64>()
                    / (s * s) as f64;
                assert!(
                    l1 > 0.10,
                    "paper layers {a} and {b} are too similar (mean L1 diff = {l1:.4})"
                );
            }
        }

        // Verify encoded BA micro-normals remain valid unit-hemisphere vectors across all mips.
        for (m, mip) in mips.iter().enumerate() {
            let ms = (PAPER_ATLAS_SIZE >> m) as usize;
            let mstride = ms * ms * 4;
            for layer in 0..PAPER_ATLAS_LAYERS as usize {
                let base = layer * mstride;
                for p in 0..(ms * ms) {
                    let nx = (mip[base + p * 4 + 2] as f32 / 255.0) * 2.0 - 1.0;
                    let ny = (mip[base + p * 4 + 3] as f32 / 255.0) * 2.0 - 1.0;
                    let len2 = nx * nx + ny * ny;
                    assert!(
                        len2 <= 1.03,
                        "paper mip {m} layer {layer} invalid normal (nx={nx:.3}, ny={ny:.3})"
                    );
                }
            }
        }
    }
}
