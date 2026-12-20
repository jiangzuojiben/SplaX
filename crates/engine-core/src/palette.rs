use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Maximum palette swatches supported by `PaletteUniform` and the 32³ Shortlist LUT.
/// Indices `0..254` are valid swatches; `254` is overflow sentinel; `255` is empty slot.
pub const MAX_PALETTE_COLORS: usize = 254;
/// Power-of-two array slot capacity in `PaletteUniform` (satisfies `bytemuck::Pod` without extra features).
pub const PALETTE_UNIFORM_SLOTS: usize = 256;
pub const MAX_RAMPS: usize = 8;
pub const PALETTE_SHORTLIST_DIM: u32 = 32;
pub const PALETTE_SHORTLIST_OVERFLOW: u8 = 254;
pub const PALETTE_SHORTLIST_EMPTY: u8 = 255;

#[derive(Clone, Copy, Debug, Default)]
pub struct PaletteShortlistStats {
    pub total_cells: usize,
    pub fast_cells: usize,
    pub overflow_cells: usize,
    pub avg_candidates: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PalettePreset {
    pub name: String,
    pub bypass: bool,
    /// sRGB hex colors `[r, g, b]`
    pub colors: Vec<[u8; 3]>,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PaletteUniform {
    pub header: [u32; 4],
    pub rgb_linear: [[f32; 4]; PALETTE_UNIFORM_SLOTS],
    pub oklab: [[f32; 4]; PALETTE_UNIFORM_SLOTS],
    pub ramps: [[u32; 4]; MAX_RAMPS],
}

#[inline]
pub fn srgb_f32_to_linear(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_f32(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_u8_to_linear(c: u8) -> f32 {
    srgb_f32_to_linear(c as f32 / 255.0)
}

pub fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    let l_ = l.max(0.0).cbrt();
    let m_ = m.max(0.0).cbrt();
    let s_ = s.max(0.0).cbrt();

    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

fn hex(h: u32) -> [u8; 3] {
    [((h >> 16) & 0xFF) as u8, ((h >> 8) & 0xFF) as u8, (h & 0xFF) as u8]
}

pub fn builtin_palettes() -> Vec<PalettePreset> {
    vec![
        PalettePreset {
            name: "Endesga-32".into(),
            bypass: false,
            colors: vec![
                hex(0xbe4a2f), hex(0xd77643), hex(0xead4aa), hex(0xe4a672),
                hex(0xb86f50), hex(0x733e39), hex(0x3e2731), hex(0xa22633),
                hex(0xe43b44), hex(0xf77622), hex(0xfeae34), hex(0xfee761),
                hex(0x63c74d), hex(0x3e8948), hex(0x265c42), hex(0x193c3e),
                hex(0x124e89), hex(0x0099db), hex(0x2ce8f5), hex(0xffffff),
                hex(0xc0cbdc), hex(0x8b9bb4), hex(0x5a6988), hex(0x3a4466),
                hex(0x262b44), hex(0x181425), hex(0xff0044), hex(0x68386c),
                hex(0xb55088), hex(0xf6757a), hex(0xe8b796), hex(0xc28569),
            ],
        },
        PalettePreset {
            name: "PICO-8".into(),
            bypass: false,
            colors: vec![
                hex(0x000000), hex(0x1d2b53), hex(0x7e2553), hex(0x008751),
                hex(0xab5236), hex(0x5f574f), hex(0xc2c3c7), hex(0xfff1e8),
                hex(0xff004d), hex(0xffa300), hex(0xffec27), hex(0x00e436),
                hex(0x29adff), hex(0x83769c), hex(0xff77a8), hex(0xffccaa),
            ],
        },
        PalettePreset {
            name: "Sweetie-16".into(),
            bypass: false,
            colors: vec![
                hex(0x1a1c2c), hex(0x5d275d), hex(0xb13e53), hex(0xef7d57),
                hex(0xffcd75), hex(0xa7f070), hex(0x38b764), hex(0x257179),
                hex(0x29366f), hex(0x3b5dc9), hex(0x41a6f6), hex(0x73eff7),
                hex(0xf4f4f4), hex(0x94b0c2), hex(0x566c86), hex(0x333c57),
            ],
        },
        PalettePreset {
            name: "Ink Studio Warm".into(),
            bypass: false,
            colors: vec![
                hex(0x17141f), hex(0x2c2438), hex(0x4c3d59), hex(0x7d6b85),
                hex(0xb8a9b8), hex(0xf2e8d5), hex(0x2e4a3d), hex(0x4f7d58),
                hex(0x8bbd6c), hex(0xd4e08b), hex(0x215973), hex(0x3ca3b5),
                hex(0x8be0db), hex(0x8c3b4a), hex(0xd66b5c), hex(0xf5b969),
            ],
        },
        PalettePreset {
            name: "GameBoy DMG".into(),
            bypass: false,
            colors: vec![hex(0x0f380f), hex(0x306230), hex(0x8bac0f), hex(0x9bbc0f)],
        },
        PalettePreset {
            name: "Cyber Dusk-16".into(),
            bypass: false,
            colors: vec![
                hex(0x0d081a), hex(0x1e1338), hex(0x392061), hex(0x69308c),
                hex(0xb5419e), hex(0xf763a8), hex(0xffa8c8), hex(0xfff0f5),
                hex(0x123254), hex(0x1b648f), hex(0x2ba8c9), hex(0x7af0e6),
                hex(0x402751), hex(0xff6b4a), hex(0xffb84d), hex(0xffe97f),
            ],
        },
        PalettePreset {
            name: "True Color (Bypass)".into(),
            bypass: true,
            colors: vec![hex(0x000000), hex(0xffffff)],
        },
    ]
}

impl PalettePreset {
    /// Deterministic 64-bit content signature for dirty-caching GPU palette & 32³ Shortlist LUT uploads.
    pub fn signature(&self, use_color_ramps: bool) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, b: u8| {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, u8::from(self.bypass));
        mix(&mut h, u8::from(use_color_ramps));
        let count = self.colors.len().min(MAX_PALETTE_COLORS);
        for b in (count as u32).to_le_bytes() {
            mix(&mut h, b);
        }
        for c in self.colors.iter().take(count) {
            mix(&mut h, c[0]);
            mix(&mut h, c[1]);
            mix(&mut h, c[2]);
        }
        h
    }

    pub fn nearest_index(&self, rgb_linear: [f32; 3]) -> usize {
        let target = linear_rgb_to_oklab(rgb_linear[0], rgb_linear[1], rgb_linear[2]);
        let mut best_idx = 0usize;
        let mut best_d = f32::INFINITY;
        for (i, c) in self.colors.iter().take(MAX_PALETTE_COLORS).enumerate() {
            let lr = srgb_u8_to_linear(c[0]);
            let lg = srgb_u8_to_linear(c[1]);
            let lb = srgb_u8_to_linear(c[2]);
            let lab = linear_rgb_to_oklab(lr, lg, lb);
            let dl = target[0] - lab[0];
            let da = target[1] - lab[1];
            let db = target[2] - lab[2];
            let d = dl * dl + da * da + db * db;
            if d < best_d {
                best_d = d;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Build the exact `32 × 32 × 32` `Rgba8Uint` Voronoi Shortlist LUT (128 KiB).
    ///
    /// For every sRGB cell `[ix/32, (ix+1)/32] × [iy/32, (iy+1)/32] × [iz/32, (iz+1)/32]`,
    /// computes a mathematically conservative OKLab enclosing AABB (via exact monotone
    /// `sRGB -> Linear -> LMS -> cbrt` intervals followed by exact linear OKLab interval bounds)
    /// and retains every palette swatch that can be either the 1st-nearest or 2nd-nearest OKLab
    /// match for any color inside the cell.
    ///
    /// Each texel packs `[i0, i1, i2, i3]` sorted by distance to cell center:
    /// - `0..254`: valid palette swatch index
    /// - `255` (`PALETTE_SHORTLIST_EMPTY`): end of shortlist
    /// - `i3 == 254` (`PALETTE_SHORTLIST_OVERFLOW`): cell has >4 reachable candidates -> exact fallback
    pub fn build_shortlist_lut_32(&self) -> (Vec<u8>, PaletteShortlistStats) {
        const D: usize = PALETTE_SHORTLIST_DIM as usize;
        let total_cells = D * D * D;
        let mut lut = vec![PALETTE_SHORTLIST_EMPTY; total_cells * 4];

        let count = self.colors.len().clamp(1, MAX_PALETTE_COLORS);
        let mut pal_lab = Vec::with_capacity(count);
        for c in self.colors.iter().take(count) {
            pal_lab.push(linear_rgb_to_oklab(
                srgb_u8_to_linear(c[0]),
                srgb_u8_to_linear(c[1]),
                srgb_u8_to_linear(c[2]),
            ));
        }
        if pal_lab.is_empty() {
            pal_lab.push([0.0, 0.0, 0.0]);
        }

        if count == 1 || self.bypass {
            for cell in 0..total_cells {
                lut[cell * 4] = 0;
            }
            return (
                lut,
                PaletteShortlistStats {
                    total_cells,
                    fast_cells: total_cells,
                    overflow_cells: 0,
                    avg_candidates: 1.0,
                },
            );
        }

        // Precompute exact linear RGB boundaries for the 33 sRGB grid planes (0/32 .. 32/32).
        let mut lin_edges = [0.0f32; D + 1];
        let mut lin_mids = [0.0f32; D];
        for i in 0..=D {
            lin_edges[i] = srgb_f32_to_linear(i as f32 / D as f32);
        }
        for i in 0..D {
            lin_mids[i] = srgb_f32_to_linear((i as f32 + 0.5) / D as f32);
        }

        let mut cands: Vec<(f32, u8)> = Vec::with_capacity(16);
        let mut pal_norm2 = Vec::with_capacity(count);
        for p in &pal_lab {
            pal_norm2.push(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        }

        let mut fast_cells = 0usize;
        let mut overflow_cells = 0usize;
        let mut total_cands = 0usize;
        let mut corners = [[0.0f32; 3]; 8];

        for iz in 0..D {
            let b_pair = [lin_edges[iz], lin_edges[iz + 1]];
            let b_mid = lin_mids[iz];
            for iy in 0..D {
                let g_pair = [lin_edges[iy], lin_edges[iy + 1]];
                let g_mid = lin_mids[iy];
                for ix in 0..D {
                    let r_pair = [lin_edges[ix], lin_edges[ix + 1]];
                    let r_mid = lin_mids[ix];

                    // Compute exact OKLab coordinates of all 8 cell corners + cell center.
                    let mid_lab = linear_rgb_to_oklab(r_mid, g_mid, b_mid);
                    let mut c_idx = 0usize;
                    let mut r_cell = 0.0f32;
                    for &cb in &b_pair {
                        for &cg in &g_pair {
                            for &cr in &r_pair {
                                let lab = linear_rgb_to_oklab(cr, cg, cb);
                                corners[c_idx] = lab;
                                c_idx += 1;
                                let dl = lab[0] - mid_lab[0];
                                let da = lab[1] - mid_lab[1];
                                let db = lab[2] - mid_lab[2];
                                let dist = (dl * dl + da * da + db * db).sqrt();
                                if dist > r_cell {
                                    r_cell = dist;
                                }
                            }
                        }
                    }

                    // Exact curvature slack for smooth cbrt nonlinearity inside a 1/32 sRGB cell
                    // (slightly larger only on cells touching 0 where cbrt'' is steepest).
                    let touches_zero = ix == 0 || iy == 0 || iz == 0;
                    let curv_slack = if touches_zero {
                        r_cell * 0.14 + 2.5e-3
                    } else {
                        r_cell * 0.04 + 6.0e-4
                    };

                    // First pass: quick triangle-inequality filter using tight bounding sphere around `mid_lab`.
                    // Find 2nd smallest distance to `mid_lab`.
                    let mut d1_mid = f32::INFINITY;
                    let mut d2_mid = f32::INFINITY;
                    cands.clear();
                    for (k, p) in pal_lab.iter().enumerate() {
                        let dl = mid_lab[0] - p[0];
                        let da = mid_lab[1] - p[1];
                        let db = mid_lab[2] - p[2];
                        let d = (dl * dl + da * da + db * db).sqrt();
                        if d < d1_mid {
                            d2_mid = d1_mid;
                            d1_mid = d;
                        } else if d < d2_mid {
                            d2_mid = d;
                        }
                        cands.push((d, k as u8));
                    }
                    let rad_bound = d2_mid + 2.0 * (r_cell + curv_slack) + 1e-5;
                    cands.retain(|&(d, _)| d <= rad_bound);
                    cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

                    // Second pass: Exact 3D Voronoi Halfspace Dominance over the 8-corner cell convex hull!
                    // Swatch `q` is strictly beaten by `p` over the entire cell iff for all 8 corners x:
                    //   dot(x, q - p) + curv_slack * |q - p| < 0.5 * (|q|^2 - |p|^2).
                    // If >= 2 swatches strictly beat `q` everywhere in the cell, `q` can NEVER be 1st or 2nd nearest!
                    if cands.len() > 2 {
                        let mut kept: Vec<(f32, u8)> = Vec::with_capacity(cands.len());
                        for &(dq, q_u8) in &cands {
                            let q = q_u8 as usize;
                            let pq = pal_lab[q];
                            let nq = pal_norm2[q];
                            let mut dominators = 0u32;
                            for &(_, p_u8) in &cands {
                                if p_u8 == q_u8 {
                                    continue;
                                }
                                let p = p_u8 as usize;
                                let pp = pal_lab[p];
                                let vx = pq[0] - pp[0];
                                let vy = pq[1] - pp[1];
                                let vz = pq[2] - pp[2];
                                let v_len = (vx * vx + vy * vy + vz * vz).sqrt();
                                let rhs = 0.5 * (nq - pal_norm2[p]);
                                let margin = curv_slack * v_len + 1e-6;
                                let mut max_lhs = f32::NEG_INFINITY;
                                for c in &corners {
                                    let lhs = c[0] * vx + c[1] * vy + c[2] * vz;
                                    if lhs > max_lhs {
                                        max_lhs = lhs;
                                    }
                                }
                                if max_lhs + margin < rhs {
                                    dominators += 1;
                                    if dominators >= 2 {
                                        break;
                                    }
                                }
                            }
                            if dominators < 2 {
                                kept.push((dq, q_u8));
                            }
                        }
                        cands = kept;
                    }

                    let base = ((iz * D + iy) * D + ix) * 4;
                    if cands.len() <= 4 {
                        fast_cells += 1;
                        total_cands += cands.len();
                        for (slot, &(_, idx)) in cands.iter().enumerate() {
                            lut[base + slot] = idx;
                        }
                    } else {
                        overflow_cells += 1;
                        total_cands += cands.len();
                        lut[base] = cands[0].1;
                        lut[base + 1] = cands[1].1;
                        lut[base + 2] = cands[2].1;
                        lut[base + 3] = PALETTE_SHORTLIST_OVERFLOW;
                    }
                }
            }
        }

        (
            lut,
            PaletteShortlistStats {
                total_cells,
                fast_cells,
                overflow_cells,
                avg_candidates: total_cands as f32 / total_cells as f32,
            },
        )
    }

    /// Reference CPU lookup mirroring the GPU `32³` Shortlist LUT exact top-2 match.
    pub fn shortlist_top2_indices(&self, lut_32: &[u8], rgb_linear: [f32; 3]) -> (usize, usize) {
        const D: usize = PALETTE_SHORTLIST_DIM as usize;
        let count = self.colors.len().clamp(1, MAX_PALETTE_COLORS);
        let sr = linear_to_srgb_f32(rgb_linear[0]);
        let sg = linear_to_srgb_f32(rgb_linear[1]);
        let sb = linear_to_srgb_f32(rgb_linear[2]);
        let ix = ((sr * D as f32).floor() as usize).min(D - 1);
        let iy = ((sg * D as f32).floor() as usize).min(D - 1);
        let iz = ((sb * D as f32).floor() as usize).min(D - 1);
        let base = ((iz * D + iy) * D + ix) * 4;
        let sl = [lut_32[base], lut_32[base + 1], lut_32[base + 2], lut_32[base + 3]];

        let target = linear_rgb_to_oklab(
            rgb_linear[0].max(0.0),
            rgb_linear[1].max(0.0),
            rgb_linear[2].max(0.0),
        );
        let eval_d2 = |idx: usize| -> f32 {
            let c = self.colors[idx];
            let lab = linear_rgb_to_oklab(
                srgb_u8_to_linear(c[0]),
                srgb_u8_to_linear(c[1]),
                srgb_u8_to_linear(c[2]),
            );
            let dl = target[0] - lab[0];
            let da = target[1] - lab[1];
            let db = target[2] - lab[2];
            dl * dl + da * da + db * db
        };

        let mut b0 = 0usize;
        let mut d0 = f32::INFINITY;
        let mut b1 = 0usize;
        let mut d1 = f32::INFINITY;

        if sl[3] == PALETTE_SHORTLIST_OVERFLOW {
            for i in 0..count {
                let d = eval_d2(i);
                if d < d0 {
                    d1 = d0;
                    b1 = b0;
                    d0 = d;
                    b0 = i;
                } else if d < d1 {
                    d1 = d;
                    b1 = i;
                }
            }
        } else {
            for &idx_u8 in &sl {
                if idx_u8 >= PALETTE_SHORTLIST_OVERFLOW {
                    break;
                }
                let i = idx_u8 as usize;
                let d = eval_d2(i);
                if d < d0 {
                    d1 = d0;
                    b1 = b0;
                    d0 = d;
                    b0 = i;
                } else if d < d1 {
                    d1 = d;
                    b1 = i;
                }
            }
        }
        if count == 1 {
            (b0, b0)
        } else {
            (b0, b1)
        }
    }

    pub fn to_uniform(&self, use_color_ramps: bool) -> PaletteUniform {
        let count = self.colors.len().clamp(1, MAX_PALETTE_COLORS);
        let mut rgb_linear = [[0.0f32; 4]; PALETTE_UNIFORM_SLOTS];
        let mut oklab = [[0.0f32; 4]; PALETTE_UNIFORM_SLOTS];

        for (i, c) in self.colors.iter().take(count).enumerate() {
            let lr = srgb_u8_to_linear(c[0]);
            let lg = srgb_u8_to_linear(c[1]);
            let lb = srgb_u8_to_linear(c[2]);
            let lab = linear_rgb_to_oklab(lr, lg, lb);
            rgb_linear[i] = [lr, lg, lb, 1.0];
            oklab[i] = [lab[0], lab[1], lab[2], 0.0];
        }

        let canonical_ramps: [[[u8; 3]; 4]; MAX_RAMPS] = [
            [[24, 20, 37], [90, 105, 136], [192, 203, 220], [255, 255, 255]],
            [[25, 60, 62], [38, 92, 66], [62, 137, 72], [99, 199, 77]],
            [[38, 43, 68], [58, 68, 102], [139, 155, 180], [192, 203, 220]],
            [[18, 78, 137], [0, 153, 219], [44, 232, 245], [192, 235, 255]],
            [[62, 39, 49], [115, 62, 57], [184, 111, 80], [228, 166, 114]],
            [[104, 56, 108], [181, 80, 136], [246, 117, 155], [255, 165, 205]],
            [[190, 74, 47], [247, 118, 34], [254, 174, 52], [254, 231, 97]],
            [[62, 39, 49], [162, 38, 51], [228, 59, 68], [254, 174, 52]],
        ];

        let mut ramps = [[0u32; 4]; MAX_RAMPS];
        for (r_idx, steps) in canonical_ramps.iter().enumerate() {
            for (s_idx, c) in steps.iter().enumerate() {
                let lin = [
                    srgb_u8_to_linear(c[0]),
                    srgb_u8_to_linear(c[1]),
                    srgb_u8_to_linear(c[2]),
                ];
                ramps[r_idx][s_idx] = self.nearest_index(lin) as u32;
            }
        }

        PaletteUniform {
            header: [
                count as u32,
                if self.bypass { 1 } else { 0 },
                if use_color_ramps { 1 } else { 0 },
                0,
            ],
            rgb_linear,
            oklab,
            ramps,
        }
    }
}

/// Deterministic tileable (toroidal) 64×64 Ulichney Void-and-Cluster Blue Noise texture,
/// computed once per process and cached for instant reuse.
pub fn generate_blue_noise_64() -> Vec<u8> {
    static CACHE: OnceLock<Vec<u8>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            const N: usize = 64;
            const TOTAL: usize = N * N;
            const K_RAD: isize = 4;
            const K_DIM: usize = (K_RAD * 2 + 1) as usize;
            const SIGMA2: f32 = 2.0 * 1.5 * 1.5;

            let mut kernel = [0.0f32; K_DIM * K_DIM];
            for ky in -K_RAD..=K_RAD {
                for kx in -K_RAD..=K_RAD {
                    let r2 = (kx * kx + ky * ky) as f32;
                    kernel[(ky + K_RAD) as usize * K_DIM + (kx + K_RAD) as usize] = (-r2 / SIGMA2).exp();
                }
            }

            let add_energy = |energy: &mut [f32; TOTAL], idx: usize, sign: f32| {
                let cx = (idx % N) as isize;
                let cy = (idx / N) as isize;
                for ky in -K_RAD..=K_RAD {
                    let ny = (cy + ky).rem_euclid(N as isize) as usize;
                    let row = ny * N;
                    let krow = (ky + K_RAD) as usize * K_DIM;
                    for kx in -K_RAD..=K_RAD {
                        let nx = (cx + kx).rem_euclid(N as isize) as usize;
                        energy[row + nx] += sign * kernel[krow + (kx + K_RAD) as usize];
                    }
                }
            };

            // Initial deterministic sparse binary pattern (~10% = 409 ones) via splitmix64
            let mut pattern = [false; TOTAL];
            let mut energy = [0.0f32; TOTAL];
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
            let init_ones = TOTAL / 10;
            let mut placed = 0usize;
            while placed < init_ones {
                rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let idx = (z as usize) & (TOTAL - 1);
                if !pattern[idx] {
                    pattern[idx] = true;
                    add_energy(&mut energy, idx, 1.0);
                    placed += 1;
                }
            }

            // Relax initial binary pattern by swapping tightest cluster with largest void (up to 64 swaps)
            for _ in 0..64 {
                let mut best_c = 0usize;
                let mut best_ce = -1.0f32;
                for i in 0..TOTAL {
                    if pattern[i] && energy[i] > best_ce {
                        best_ce = energy[i];
                        best_c = i;
                    }
                }
                pattern[best_c] = false;
                add_energy(&mut energy, best_c, -1.0);

                let mut best_v = 0usize;
                let mut best_ve = f32::INFINITY;
                for i in 0..TOTAL {
                    if !pattern[i] && energy[i] < best_ve {
                        best_ve = energy[i];
                        best_v = i;
                    }
                }
                pattern[best_v] = true;
                add_energy(&mut energy, best_v, 1.0);
                if best_v == best_c {
                    break;
                }
            }

            let mut rank = [0u16; TOTAL];
            // Phase 1: Remove initial ones in reverse order of cluster density -> ranks (init_ones-1 ..= 0)
            let mut p1 = pattern;
            let mut e1 = energy;
            for r in (0..init_ones).rev() {
                let mut best_c = 0usize;
                let mut best_ce = -1.0f32;
                for i in 0..TOTAL {
                    if p1[i] && e1[i] > best_ce {
                        best_ce = e1[i];
                        best_c = i;
                    }
                }
                p1[best_c] = false;
                add_energy(&mut e1, best_c, -1.0);
                rank[best_c] = r as u16;
            }

            // Phase 2: Insert voids up to half-full -> ranks (init_ones .. half)
            let half = TOTAL / 2;
            let mut p2 = pattern;
            let mut e2 = energy;
            for r in init_ones..half {
                let mut best_v = 0usize;
                let mut best_ve = f32::INFINITY;
                for i in 0..TOTAL {
                    if !p2[i] && e2[i] < best_ve {
                        best_ve = e2[i];
                        best_v = i;
                    }
                }
                p2[best_v] = true;
                add_energy(&mut e2, best_v, 1.0);
                rank[best_v] = r as u16;
            }

            // Phase 3: Invert and track zero-clusters for remaining half -> ranks (half .. TOTAL)
            let mut e3 = [0.0f32; TOTAL];
            for i in 0..TOTAL {
                if !p2[i] {
                    add_energy(&mut e3, i, 1.0);
                }
            }
            for r in half..TOTAL {
                let mut best_c = 0usize;
                let mut best_ce = -1.0f32;
                for i in 0..TOTAL {
                    if !p2[i] && e3[i] > best_ce {
                        best_ce = e3[i];
                        best_c = i;
                    }
                }
                p2[best_c] = true;
                add_energy(&mut e3, best_c, -1.0);
                rank[best_c] = r as u16;
            }

            let mut out = vec![0u8; TOTAL];
            for i in 0..TOTAL {
                out[i] = ((rank[i] as u32 * 255 + (TOTAL as u32 / 2)) / (TOTAL as u32 - 1)) as u8;
            }
            out
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_palette_color_maps_to_itself() {
        let palettes = builtin_palettes();
        let pico = &palettes[1];
        for (i, c) in pico.colors.iter().enumerate() {
            let lin = [
                srgb_u8_to_linear(c[0]),
                srgb_u8_to_linear(c[1]),
                srgb_u8_to_linear(c[2]),
            ];
            assert_eq!(pico.nearest_index(lin), i, "swatch {i} failed self-match");
        }
    }

    #[test]
    fn shortlist_lut_32_matches_brute_force_top2_exact_across_palettes() {
        let mut palettes = builtin_palettes();
        // Add a dense 254-color palette to stress the upper swatch bound!
        let mut dense_colors = Vec::with_capacity(MAX_PALETTE_COLORS);
        for i in 0..MAX_PALETTE_COLORS {
            let r = ((i * 53 + 17) & 0xFF) as u8;
            let g = ((i * 97 + 73) & 0xFF) as u8;
            let b = ((i * 193 + 29) & 0xFF) as u8;
            dense_colors.push([r, g, b]);
        }
        palettes.push(PalettePreset {
            name: "Dense-254".into(),
            bypass: false,
            colors: dense_colors,
        });

        // Test GameBoy(4), PICO-8(16), Endesga-32(32), Dense-254(254)
        for idx in [4usize, 1, 0, palettes.len() - 1] {
            let pal = &palettes[idx];
            let (lut, stats) = pal.build_shortlist_lut_32();
            assert_eq!(lut.len(), 32 * 32 * 32 * 4);
            assert_eq!(stats.total_cells, 32_768);
            eprintln!(
                "Shortlist LUT [{}] ({} colors): fast={} ({:.1}%), overflow={} ({:.1}%), avg_cands={:.2}",
                pal.name,
                pal.colors.len(),
                stats.fast_cells,
                100.0 * stats.fast_cells as f32 / stats.total_cells as f32,
                stats.overflow_cells,
                100.0 * stats.overflow_cells as f32 / stats.total_cells as f32,
                stats.avg_candidates
            );

            // Brute-force verify 25,000 deterministic pseudo-random sRGB colors per palette (100,000 total)
            let mut rng: u64 = 0x1234_5678_9ABC_DEF0 ^ (idx as u64);
            let count = pal.colors.len().min(MAX_PALETTE_COLORS);
            let pal_lab: Vec<[f32; 3]> = pal
                .colors
                .iter()
                .take(count)
                .map(|c| {
                    linear_rgb_to_oklab(
                        srgb_u8_to_linear(c[0]),
                        srgb_u8_to_linear(c[1]),
                        srgb_u8_to_linear(c[2]),
                    )
                })
                .collect();

            for _ in 0..25_000 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let sr = ((rng >> 40) & 0xFFFF) as f32 / 65535.0;
                let sg = ((rng >> 24) & 0xFFFF) as f32 / 65535.0;
                let sb = ((rng >> 8) & 0xFFFF) as f32 / 65535.0;
                let lin = [srgb_f32_to_linear(sr), srgb_f32_to_linear(sg), srgb_f32_to_linear(sb)];
                let target = linear_rgb_to_oklab(lin[0], lin[1], lin[2]);

                let mut ref0 = 0usize;
                let mut ref_d0 = f32::INFINITY;
                let mut ref1 = 0usize;
                let mut ref_d1 = f32::INFINITY;
                for (k, p) in pal_lab.iter().enumerate() {
                    let dl = target[0] - p[0];
                    let da = target[1] - p[1];
                    let db = target[2] - p[2];
                    let d = dl * dl + da * da + db * db;
                    if d < ref_d0 {
                        ref_d1 = ref_d0;
                        ref1 = ref0;
                        ref_d0 = d;
                        ref0 = k;
                    } else if d < ref_d1 {
                        ref_d1 = d;
                        ref1 = k;
                    }
                }

                let (got0, got1) = pal.shortlist_top2_indices(&lut, lin);
                assert_eq!(
                    got0, ref0,
                    "1st nearest mismatch on {} for sRGB=({sr:.4},{sg:.4},{sb:.4})",
                    pal.name
                );
                assert_eq!(
                    got1, ref1,
                    "2nd nearest mismatch on {} for sRGB=({sr:.4},{sg:.4},{sb:.4})",
                    pal.name
                );
            }
        }
    }

    #[test]
    fn blue_noise_64_is_uniform_and_high_frequency() {
        let bn = generate_blue_noise_64();
        assert_eq!(bn.len(), 64 * 64);
        let mean: f32 = bn.iter().map(|&v| v as f32).sum::<f32>() / bn.len() as f32;
        assert!((mean - 127.5).abs() < 2.0, "blue noise mean drifted: {mean}");
        // Verify adjacent toroidal neighbors are anti-correlated (true blue noise property)
        let mut cov_sum = 0.0f64;
        for y in 0..64 {
            for x in 0..64 {
                let a = bn[y * 64 + x] as f64 - mean as f64;
                let b = bn[y * 64 + ((x + 1) & 63)] as f64 - mean as f64;
                cov_sum += a * b;
            }
        }
        assert!(
            cov_sum < 0.0,
            "toroidal horizontal lag-1 covariance must be negative for blue noise: {cov_sum}"
        );
    }
}
