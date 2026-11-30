use bytemuck::{Pod, Zeroable};

pub const MAX_PALETTE_COLORS: usize = 64;
pub const MAX_RAMPS: usize = 8;

#[derive(Clone, Debug)]
pub struct PalettePreset {
    pub name: String,
    pub bypass: bool,
    /// sRGB hex colors `[r, g, b]`
    pub colors: Vec<[u8; 3]>,
}

/// GPU-ready palette uniform (stores Linear RGB + precomputed OKLab per swatch + 8x4 Color Ramps).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PaletteUniform {
    /// [color_count, bypass (0/1), use_color_ramps (0/1), pad]
    pub header: [u32; 4],
    /// Linear RGB for each palette entry
    pub rgb_linear: [[f32; 4]; MAX_PALETTE_COLORS],
    /// Precomputed OKLab [L, a, b, 0.0] for perceptual nearest-color matching
    pub oklab: [[f32; 4]; MAX_PALETTE_COLORS],
    /// 8 Ink-Studio style 4-step material ramps (indices into palette colors)
    pub ramps: [[u32; 4]; MAX_RAMPS],
}

#[inline]
pub fn srgb_u8_to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact Björn Ottosson linear sRGB -> OKLab conversion.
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
    pub fn nearest_index(&self, rgb_linear: [f32; 3]) -> usize {
        let target = linear_rgb_to_oklab(rgb_linear[0], rgb_linear[1], rgb_linear[2]);
        let mut best_idx = 0usize;
        let mut best_d = f32::INFINITY;
        for (i, c) in self.colors.iter().enumerate() {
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

    /// Build GPU uniform including automatic 4-step material ramps matched to this palette.
    pub fn to_uniform(&self, use_color_ramps: bool) -> PaletteUniform {
        let count = self.colors.len().clamp(1, MAX_PALETTE_COLORS);
        let mut rgb_linear = [[0.0f32; 4]; MAX_PALETTE_COLORS];
        let mut oklab = [[0.0f32; 4]; MAX_PALETTE_COLORS];

        for (i, c) in self.colors.iter().take(count).enumerate() {
            let lr = srgb_u8_to_linear(c[0]);
            let lg = srgb_u8_to_linear(c[1]);
            let lb = srgb_u8_to_linear(c[2]);
            let lab = linear_rgb_to_oklab(lr, lg, lb);
            rgb_linear[i] = [lr, lg, lb, 1.0];
            oklab[i] = [lab[0], lab[1], lab[2], 0.0];
        }

        // Canonical Ink-Studio-style 4-step ramps (deep shadow -> mid -> sunlit -> crisp highlight)
        // automatically mapped to the nearest swatches in whichever palette is active!
        let canonical_ramps: [[[u8; 3]; 4]; MAX_RAMPS] = [
            // 0: Neutral grey ramp
            [[24, 20, 37], [90, 105, 136], [192, 203, 220], [255, 255, 255]],
            // 1: Foliage green ramp (deep pine -> forest -> lush grass -> bright leaf)
            [[25, 60, 62], [38, 92, 66], [62, 137, 72], [99, 199, 77]],
            // 2: Stone slate ramp (indigo shadow -> cool slate -> mid stone -> pale rim)
            [[38, 43, 68], [58, 68, 102], [139, 155, 180], [192, 203, 220]],
            // 3: Water cyan ramp (deep sea -> cobalt -> vibrant cyan -> bright aqua)
            [[18, 78, 137], [0, 153, 219], [44, 232, 245], [192, 235, 255]],
            // 4: Wood bark ramp
            [[62, 39, 49], [115, 62, 57], [184, 111, 80], [228, 166, 114]],
            // 5: Crystal magenta ramp (deep plum -> magenta -> hot pink -> rose highlight)
            [[104, 56, 108], [181, 80, 136], [246, 117, 155], [255, 165, 205]],
            // 6: Lantern gold ramp
            [[190, 74, 47], [247, 118, 34], [254, 174, 52], [254, 231, 97]],
            // 7: Crimson ember ramp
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

/// Generate a 64x64 tileable blue-noise-like threshold texture (using R2 quasirandom + hash)
/// for Ink Studio's smooth organic art-pixel dithering mode.
pub fn generate_blue_noise_64() -> Vec<u8> {
    const N: usize = 64;
    let mut data = vec![0u8; N * N];
    // High-frequency interleaved gradient noise + golden-ratio offset provides crisp,
    // clumping-free pixel-art dithering in a compact 64x64 LUT.
    for y in 0..N {
        for x in 0..N {
            let fx = x as f32;
            let fy = y as f32;
            let v = (52.9829189 * ((0.06711056 * fx + 0.00583715 * fy).fract())).fract();
            data[y * N + x] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    data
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
}
