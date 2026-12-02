//! 2D Pixel Art Sprite Extrusion core (100% pure Rust, zero GPU/UI/image deps).
//!
//! Converts any 2D RGBA8 pixel grid (or 6 built-in 16×16 starter pixel sprites) into
//! 6-neighbor surface-culled 3D Pixel-GS splats or a compact voxel occupancy grid (for
//! 1-click conversion into `DestructibleVoxelComp`).
//!
//! Supports 4 extrusion profiles:
//! - `Flat`: crisp uniform Z-layer pixel slab
//! - `Beveled`: stepped pixel chamfer along silhouette edges
//! - `Inflated`: exact 2D Euclidean Distance Transform (EDT) pillow inflation + outward tilted normals
//! - `Heightmap`: external grayscale heightmap controlling per-pixel Z thickness

use crate::types::{
    AnimMode, FootprintShape, SplatGpu, covariance_from_basis, tangent_basis,
};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MAX_SPRITE_DIM: u32 = 128;
pub const MAX_SPRITE_DEPTH: u8 = 32;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInSprite {
    #[default]
    Sword,
    Shield,
    Potion,
    Heart,
    Key,
    Crystal,
}

impl BuiltInSprite {
    pub const ALL: [BuiltInSprite; 6] = [
        BuiltInSprite::Sword,
        BuiltInSprite::Shield,
        BuiltInSprite::Potion,
        BuiltInSprite::Heart,
        BuiltInSprite::Key,
        BuiltInSprite::Crystal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BuiltInSprite::Sword => "Pixel Sword",
            BuiltInSprite::Shield => "Knight Shield",
            BuiltInSprite::Potion => "Mana Potion",
            BuiltInSprite::Heart => "Ruby Heart",
            BuiltInSprite::Key => "Golden Key",
            BuiltInSprite::Crystal => "Arcane Crystal",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sword" => Some(Self::Sword),
            "shield" => Some(Self::Shield),
            "potion" => Some(Self::Potion),
            "heart" => Some(Self::Heart),
            "key" => Some(Self::Key),
            "crystal" => Some(Self::Crystal),
            _ => None,
        }
    }

    /// Generate a crisp 16×16 RGBA8 starter pixel-art sprite (zero external files required!).
    pub fn to_rgba8_16x16(self) -> (u32, u32, Vec<u8>) {
        let rows: [&str; 16] = match self {
            BuiltInSprite::Sword => [
                ".............bb.",
                "............bwb.",
                "...........bwwb.",
                "..........bwwsb.",
                ".........bwwsb..",
                "........bwwsb...",
                ".......bwwsb....",
                "......bwwsb.....",
                ".....bwwsb......",
                "...ggbwsb.......",
                "..gygbsb........",
                "...gggb.........",
                "..bbrgg.........",
                ".brr.g..........",
                ".bgg............",
                "..b.............",
            ],
            BuiltInSprite::Shield => [
                "..gggggggggggg..",
                ".gyyyyyyyyyyyyg.",
                ".gybbbbbbbbbbyg.",
                ".gybccccscccbyg.",
                ".gybcccwwcccbyg.",
                ".gybccwwwwccbyg.",
                ".gybcccwwcccbyg.",
                ".gybccccscccbyg.",
                ".gybbbbbbbbbbyg.",
                "..gybbbbbbbbyg..",
                "..gyybbbbbbbyg..",
                "...gyybbbbyyg...",
                "....gyybbyyg....",
                ".....gyyyyg.....",
                "......gyyg......",
                ".......gg.......",
            ],
            BuiltInSprite::Potion => [
                "......rrrr......",
                "......rwwr......",
                ".....gggggg.....",
                "......ssss......",
                "......swws......",
                ".....sswwss.....",
                "....sccwwccs....",
                "...sccwwwwccs...",
                "..scccwwwwcccs..",
                "..sccccccccccs..",
                "..sccccbbccccs..",
                "..scccbbbbcccs..",
                "...sbbbbbbbbs...",
                "....sbbbbbbs....",
                ".....ssssss.....",
                "................",
            ],
            BuiltInSprite::Heart => [
                "................",
                "..bbbb....bbbb..",
                ".brrrrb..brrrrb.",
                "brwrrrrbbrrrrrrb",
                "brwrrrrrrrrrrrrb",
                "brrrrrrrrrrrrrrb",
                "brrrrrrrrrrrddrb",
                ".brrrrrrrrrddrb.",
                ".brrrrrrrrddrb..",
                "..brrrrrrddrb...",
                "...brrrrddrb....",
                "....brrddrb.....",
                ".....brdrb......",
                "......brb.......",
                ".......b........",
                "................",
            ],
            BuiltInSprite::Key => [
                ".....gggggg.....",
                "....gyyyyyyg....",
                "...gyy....yyg...",
                "...gyy....yyg...",
                "...gyy....yyg...",
                "....gyyyyyyg....",
                ".....gggggg.....",
                ".......gyg......",
                ".......gyg......",
                ".......gygg.....",
                ".......gyyg.....",
                ".......gyg......",
                ".......gyggg....",
                ".......gyyyg....",
                ".......gggg.....",
                "................",
            ],
            BuiltInSprite::Crystal => [
                ".......cc.......",
                "......cwwc......",
                ".....cwwwwc.....",
                "....ccwwwwcc....",
                "...cccwwwwccc...",
                "..ccccwwwwcccc..",
                "..cccwwsswwccc..",
                "..cccssssssccc..",
                "..cccsbbbbsscc..",
                "...ccbbbbbbcc...",
                "...ccbbbbbbcc...",
                "....cbbbbbbc....",
                ".....cbbbbc.....",
                "......cbbc......",
                ".......cc.......",
                "................",
            ],
        };

        let mut rgba = vec![0u8; 16 * 16 * 4];
        for (y, row) in rows.iter().enumerate() {
            for (x, ch) in row.bytes().take(16).enumerate() {
                let col: [u8; 4] = match ch {
                    b'b' => [42, 48, 72, 255],
                    b's' => [145, 160, 185, 255],
                    b'w' => [238, 246, 255, 255],
                    b'g' => [198, 138, 38, 255],
                    b'y' => [252, 214, 78, 255],
                    b'r' => [228, 58, 74, 255],
                    b'd' => [148, 28, 48, 255],
                    b'c' => [68, 198, 246, 255],
                    _ => [0, 0, 0, 0],
                };
                let idx = (y * 16 + x) * 4;
                rgba[idx..idx + 4].copy_from_slice(&col);
            }
        }
        (16, 16, rgba)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum SpriteExtrudeProfile {
    /// Crisp uniform Z-slab extrusion (`depth_layers` voxels thick).
    Flat {
        #[serde(default = "default_depth")]
        depth_layers: u8,
    },
    /// Stepped pixel chamfer around silhouette perimeter for chunky specular bevel edges.
    Beveled {
        #[serde(default = "default_depth")]
        depth_layers: u8,
        #[serde(default = "default_bevel")]
        bevel_layers: u8,
    },
    /// 2D Euclidean Distance Transform (EDT) pillow inflation with smooth outward-tilted normals!
    Inflated {
        #[serde(default = "default_inflated_depth")]
        max_depth_layers: u8,
        #[serde(default = "default_roundness")]
        roundness: f32,
    },
    /// Grayscale heightmap PNG controls local pixel Z thickness.
    Heightmap {
        #[serde(default)]
        height_uri: Option<String>,
        #[serde(default = "default_inflated_depth")]
        max_depth_layers: u8,
        #[serde(default = "default_true")]
        mirror_back: bool,
    },
}

fn default_depth() -> u8 {
    4
}
fn default_bevel() -> u8 {
    1
}
fn default_inflated_depth() -> u8 {
    6
}
fn default_roundness() -> f32 {
    0.85
}
fn default_true() -> bool {
    true
}
fn default_pixel_size() -> f32 {
    0.09
}
fn default_alpha_thresh() -> u8 {
    128
}
fn default_side_darken() -> f32 {
    0.82
}
fn default_outline_group() -> u16 {
    1
}

impl Default for SpriteExtrudeProfile {
    fn default() -> Self {
        Self::Beveled {
            depth_layers: 4,
            bevel_layers: 1,
        }
    }
}

/// ECS Component #26: 2D Pixel Art Sprite Extrusion into 3D Pixel-GS Splats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpriteExtrudeComp {
    /// Optional path/URI to a 2D PNG sprite (when `None`, uses `builtin_sprite`).
    #[serde(default)]
    pub source_uri: Option<String>,
    #[serde(default)]
    pub builtin_sprite: BuiltInSprite,
    #[serde(default)]
    pub profile: SpriteExtrudeProfile,
    #[serde(default = "default_pixel_size")]
    pub pixel_size: f32,
    #[serde(default = "default_alpha_thresh")]
    pub alpha_threshold: u8,
    /// Multiplicative shading on extruded side-wall pixels (`0.4..=1.0`, default `0.82`).
    #[serde(default = "default_side_darken")]
    pub side_darken: f32,
    /// Optional subtle darkening on silhouette perimeter voxels (`0.0..=0.5`, default `0.0`).
    #[serde(default)]
    pub outline_darken: f32,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default = "default_outline_group")]
    pub outline_group_id: u16,
    #[serde(default)]
    pub ramp_id: u8,
}

impl Default for SpriteExtrudeComp {
    fn default() -> Self {
        Self {
            source_uri: None,
            builtin_sprite: BuiltInSprite::Sword,
            profile: SpriteExtrudeProfile::default(),
            pixel_size: default_pixel_size(),
            alpha_threshold: default_alpha_thresh(),
            side_darken: default_side_darken(),
            outline_darken: 0.0,
            footprint: FootprintShape::Square,
            outline_group_id: 1,
            ramp_id: 0,
        }
    }
}

/// Compact intermediate 3D occupancy grid (`x + y*dx + z*dx*dy`) produced by 2D sprite extrusion.
/// Shared by both the Splat baker and the 1-click `DestructibleVoxelComp` converter!
#[derive(Clone, Debug)]
pub struct ExtrudedVoxelGrid {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    /// `Some([r, g, b])` for occupied cells, `None` for empty.
    pub cells: Vec<Option<[u8; 3]>>,
    /// Smooth 2D EDT distance per `(x, y)` pixel (used for inflated pillow normals).
    pub edt_2d: Vec<f32>,
    pub max_edt: f32,
}

impl ExtrudedVoxelGrid {
    #[inline]
    pub fn idx(&self, x: u32, y: u32, z: u32) -> usize {
        (x as usize) + (y as usize) * (self.dims[0] as usize) + (z as usize) * (self.dims[0] as usize) * (self.dims[1] as usize)
    }

    #[inline]
    pub fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        if x < 0 || y < 0 || z < 0 {
            return false;
        }
        let (ux, uy, uz) = (x as u32, y as u32, z as u32);
        if ux >= self.dims[0] || uy >= self.dims[1] || uz >= self.dims[2] {
            return false;
        }
        self.cells[self.idx(ux, uy, uz)].is_some()
    }

    pub fn solid_count(&self) -> usize {
        self.cells.iter().filter(|c| c.is_some()).count()
    }
}

/// Exact O(W * H) 2-pass 2D Euclidean Distance Transform to the nearest transparent pixel (or border).
pub fn compute_2d_edt(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    let inf = 1.0e9f32;
    let mut g = vec![inf; w * h];
    // Pass 1: vertical distance to nearest transparent pixel (treating outside image border as transparent!)
    for x in 0..w {
        let mut d = 0.0f32;
        for y in 0..h {
            if mask[y * w + x] {
                d += 1.0;
                g[y * w + x] = d;
            } else {
                d = 0.0;
                g[y * w + x] = 0.0;
            }
        }
        d = 0.0;
        for y in (0..h).rev() {
            if mask[y * w + x] {
                d += 1.0;
                if d < g[y * w + x] {
                    g[y * w + x] = d;
                }
            } else {
                d = 0.0;
            }
        }
    }

    // Pass 2: exact 1D squared Euclidean envelope along rows (Felzenszwalb & Huttenlocher)
    let mut out = vec![0.0f32; w * h];
    let mut v = vec![0usize; w + 2];
    let mut z = vec![0.0f32; w + 3];
    let mut f = vec![0.0f32; w + 2];

    for y in 0..h {
        // Pad x=0 and x=w+1 with 0 distance (outside border is transparent)
        f[0] = 0.0;
        f[w + 1] = 0.0;
        for x in 0..w {
            let gv = g[y * w + x];
            f[x + 1] = gv * gv;
        }
        let n = w + 2;
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -inf;
        z[1] = inf;
        for q in 1..n {
            loop {
                let r = v[k];
                let s = ((f[q] + (q * q) as f32) - (f[r] + (r * r) as f32))
                    / (2.0 * (q as f32 - r as f32));
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[1] = inf;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = inf;
                    break;
                }
            }
        }
        let mut k2 = 0usize;
        for q in 1..=w {
            while z[k2 + 1] < q as f32 {
                k2 += 1;
            }
            let r = v[k2];
            let dq = q as f32 - r as f32;
            let dist_sq = (dq * dq + f[r]).max(0.0);
            let x = q - 1;
            out[y * w + x] = if mask[y * w + x] { dist_sq.sqrt() } else { 0.0 };
        }
    }
    out
}

/// Extrude a 2D RGBA8 grid (and optional matching grayscale heightmap `0..=1` slice) into an
/// `ExtrudedVoxelGrid` with bottom resting at local `y = 0` and X/Z centered.
pub fn rasterize_sprite_voxel_grid(
    width: u32,
    height: u32,
    rgba: &[u8],
    heightmap: Option<&[f32]>,
    comp: &SpriteExtrudeComp,
) -> Result<ExtrudedVoxelGrid, String> {
    if width == 0 || height == 0 {
        return Err("Sprite image dimensions must be non-zero".to_string());
    }
    if width > MAX_SPRITE_DIM || height > MAX_SPRITE_DIM {
        return Err(format!(
            "Sprite dimensions {width}x{height} exceed safety cap {MAX_SPRITE_DIM}x{MAX_SPRITE_DIM}"
        ));
    }
    let min_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Sprite byte size overflow")?;
    if rgba.len() < min_bytes {
        return Err("Sprite RGBA buffer truncated".to_string());
    }

    let w = width as usize;
    let h = height as usize;
    let mut mask = vec![false; w * h];
    let mut any_solid = false;
    for y in 0..h {
        for x in 0..w {
            let a = rgba[(y * w + x) * 4 + 3];
            if a >= comp.alpha_threshold {
                mask[y * w + x] = true;
                any_solid = true;
            }
        }
    }
    if !any_solid {
        return Err("Sprite contains zero opaque pixels above alpha_threshold".to_string());
    }

    let edt = compute_2d_edt(&mask, w, h);
    let max_edt = edt.iter().copied().fold(1.0f32, f32::max);

    let max_z_layers: u32 = match &comp.profile {
        SpriteExtrudeProfile::Flat { depth_layers } => (*depth_layers).clamp(1, MAX_SPRITE_DEPTH) as u32,
        SpriteExtrudeProfile::Beveled { depth_layers, .. } => (*depth_layers).clamp(1, MAX_SPRITE_DEPTH) as u32,
        SpriteExtrudeProfile::Inflated { max_depth_layers, .. } => (*max_depth_layers).clamp(1, MAX_SPRITE_DEPTH) as u32,
        SpriteExtrudeProfile::Heightmap { max_depth_layers, .. } => (*max_depth_layers).clamp(1, MAX_SPRITE_DEPTH) as u32,
    };

    let dims = [width, height, max_z_layers];
    let total = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
    let mut cells: Vec<Option<[u8; 3]>> = vec![None; total];
    let side_darken = comp.side_darken.clamp(0.35, 1.0);
    let outline_darken = comp.outline_darken.clamp(0.0, 0.6);

    for img_y in 0..h {
        // Flip Y so image top row (`img_y = 0`) sits at `y = height - 1` (upright in CodeClaw Y-up!)
        let vy = (h - 1 - img_y) as u32;
        for img_x in 0..w {
            let pidx = img_y * w + img_x;
            if !mask[pidx] {
                continue;
            }
            let base_rgb = [
                rgba[pidx * 4],
                rgba[pidx * 4 + 1],
                rgba[pidx * 4 + 2],
            ];
            let d_edge = edt[pidx];
            let is_perimeter = d_edge <= 1.05;
            let rgb = if is_perimeter && outline_darken > 1e-3 {
                let f = 1.0 - outline_darken;
                [
                    (base_rgb[0] as f32 * f).round() as u8,
                    (base_rgb[1] as f32 * f).round() as u8,
                    (base_rgb[2] as f32 * f).round() as u8,
                ]
            } else {
                base_rgb
            };

            let (z_lo, z_hi) = match &comp.profile {
                SpriteExtrudeProfile::Flat { .. } => (0u32, max_z_layers),
                SpriteExtrudeProfile::Beveled { bevel_layers, .. } => {
                    let bev = (*bevel_layers as u32).min(max_z_layers / 2);
                    let inset = if d_edge <= 1.05 {
                        bev
                    } else if d_edge <= 2.05 && bev >= 2 {
                        bev - 1
                    } else {
                        0
                    };
                    let lo = inset.min(max_z_layers.saturating_sub(1));
                    let hi = max_z_layers.saturating_sub(inset).max(lo + 1);
                    (lo, hi)
                }
                SpriteExtrudeProfile::Inflated { roundness, .. } => {
                    let rn = roundness.clamp(0.1, 2.0);
                    let norm = (d_edge / max_edt.max(1.0)).clamp(0.0, 1.0);
                    let profile_h = (norm.powf(1.0 / rn) * std::f32::consts::FRAC_PI_2).sin();
                    let thick = ((profile_h * max_z_layers as f32).round() as u32).clamp(1, max_z_layers);
                    let lo = (max_z_layers - thick) / 2;
                    let hi = (lo + thick).min(max_z_layers);
                    (lo, hi)
                }
                SpriteExtrudeProfile::Heightmap { mirror_back, .. } => {
                    let hm = heightmap
                        .and_then(|s| s.get(pidx).copied())
                        .unwrap_or(d_edge / max_edt.max(1.0))
                        .clamp(0.0, 1.0);
                    let thick = ((hm * max_z_layers as f32).round() as u32).clamp(1, max_z_layers);
                    if *mirror_back {
                        let lo = (max_z_layers - thick) / 2;
                        (lo, (lo + thick).min(max_z_layers))
                    } else {
                        (0, thick)
                    }
                }
            };

            for vz in z_lo..z_hi {
                let is_side_interior_z = vz > z_lo && vz + 1 < z_hi;
                let cell_rgb = if is_side_interior_z && is_perimeter && side_darken < 0.999 {
                    [
                        (rgb[0] as f32 * side_darken).round() as u8,
                        (rgb[1] as f32 * side_darken).round() as u8,
                        (rgb[2] as f32 * side_darken).round() as u8,
                    ]
                } else {
                    rgb
                };
                let idx = img_x + (vy as usize) * w + (vz as usize) * w * h;
                cells[idx] = Some(cell_rgb);
            }
        }
    }

    let vs = if comp.pixel_size.is_finite() && comp.pixel_size > 0.0 {
        comp.pixel_size.clamp(0.02, 1.0)
    } else {
        default_pixel_size()
    };

    Ok(ExtrudedVoxelGrid {
        dims,
        voxel_size: vs,
        cells,
        edt_2d: edt,
        max_edt,
    })
}

/// Bake a 2D RGBA8 pixel sprite directly into 6-neighbor surface-culled Pixel-GS `SplatGpu`s!
pub fn bake_rgba_grid_to_splats(
    width: u32,
    height: u32,
    rgba: &[u8],
    heightmap: Option<&[f32]>,
    comp: &SpriteExtrudeComp,
) -> Result<Vec<SplatGpu>, String> {
    let grid = rasterize_sprite_voxel_grid(width, height, rgba, heightmap, comp)?;
    let [dx, dy, dz] = grid.dims;
    let vs = grid.voxel_size;
    let half_x = dx as f32 * vs * 0.5;
    let half_z = dz as f32 * vs * 0.5;
    let is_inflated = matches!(comp.profile, SpriteExtrudeProfile::Inflated { .. });

    let mut splats = Vec::with_capacity((dx * dy * 2) as usize);
    let mut seed_counter = 0u32;

    for z in 0..dz {
        for y in 0..dy {
            let img_y = (dy - 1 - y) as usize;
            for x in 0..dx {
                let Some(rgb) = grid.cells[grid.idx(x, y, z)] else {
                    continue;
                };
                let ix = x as i32;
                let iy = y as i32;
                let iz = z as i32;
                let nx_neg = grid.is_solid(ix - 1, iy, iz);
                let nx_pos = grid.is_solid(ix + 1, iy, iz);
                let ny_neg = grid.is_solid(ix, iy - 1, iz);
                let ny_pos = grid.is_solid(ix, iy + 1, iz);
                let nz_neg = grid.is_solid(ix, iy, iz - 1);
                let nz_pos = grid.is_solid(ix, iy, iz + 1);
                if nx_neg && nx_pos && ny_neg && ny_pos && nz_neg && nz_pos {
                    continue; // 6-neighbor interior culled!
                }

                let mut normal = Vec3::new(
                    if !nx_pos { 1.0 } else { 0.0 } - if !nx_neg { 1.0 } else { 0.0 },
                    if !ny_pos { 1.0 } else { 0.0 } - if !ny_neg { 1.0 } else { 0.0 },
                    if !nz_pos { 1.0 } else { 0.0 } - if !nz_neg { 1.0 } else { 0.0 },
                );
                // For EDT-Inflated pillow sprites, blend in smooth 2D EDT gradient for plump shading!
                if is_inflated && (!nz_pos || !nz_neg) {
                    let w_u = dx as usize;
                    let h_u = dy as usize;
                    let ux = x as usize;
                    let e_l = if ux > 0 { grid.edt_2d[img_y * w_u + ux - 1] } else { 0.0 };
                    let e_r = if ux + 1 < w_u { grid.edt_2d[img_y * w_u + ux + 1] } else { 0.0 };
                    let e_u = if img_y > 0 { grid.edt_2d[(img_y - 1) * w_u + ux] } else { 0.0 };
                    let e_d = if img_y + 1 < h_u { grid.edt_2d[(img_y + 1) * w_u + ux] } else { 0.0 };
                    // Outward normal tilts away from higher EDT interior
                    let gx = (e_l - e_r) * 0.45;
                    let gy = (e_d - e_u) * 0.45;
                    normal += Vec3::new(gx, gy, 0.0);
                }
                let normal = normal.normalize_or_zero();
                let normal = if normal.length_squared() > 1e-4 {
                    normal
                } else {
                    Vec3::Z
                };
                let (t1, t2) = tangent_basis(normal);
                let cov = covariance_from_basis(t1, t2, normal, vs * 0.56, vs * 0.56, vs * 0.42);
                let pos = Vec3::new(
                    (x as f32 + 0.5) * vs - half_x,
                    (y as f32 + 0.5) * vs,
                    (z as f32 + 0.5) * vs - half_z,
                );
                seed_counter = seed_counter.wrapping_add(1);
                splats.push(SplatGpu::new(
                    pos,
                    0.99,
                    cov,
                    rgb,
                    comp.ramp_id,
                    comp.outline_group_id,
                    comp.footprint,
                    (seed_counter & 0xFF) as u8,
                    normal,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
        }
    }

    Ok(splats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_builtin_sprites_extrude_across_profiles_and_cull_interiors() {
        for sprite in BuiltInSprite::ALL {
            let (w, h, rgba) = sprite.to_rgba8_16x16();
            for profile in [
                SpriteExtrudeProfile::Flat { depth_layers: 5 },
                SpriteExtrudeProfile::Beveled {
                    depth_layers: 5,
                    bevel_layers: 1,
                },
                SpriteExtrudeProfile::Inflated {
                    max_depth_layers: 7,
                    roundness: 0.9,
                },
            ] {
                let comp = SpriteExtrudeComp {
                    builtin_sprite: sprite,
                    profile,
                    ..Default::default()
                };
                let grid = rasterize_sprite_voxel_grid(w, h, &rgba, None, &comp).unwrap();
                let splats = bake_rgba_grid_to_splats(w, h, &rgba, None, &comp).unwrap();
                assert!(!splats.is_empty());
                assert!(
                    splats.len() <= grid.solid_count(),
                    "surface splats must not exceed total solid voxels"
                );
            }
        }
    }

    #[test]
    fn edt_inflated_profile_is_strictly_thicker_at_center_than_edge() {
        // 12x12 solid square inside a 16x16 canvas
        let mut rgba = vec![0u8; 16 * 16 * 4];
        for y in 2..14 {
            for x in 2..14 {
                let i = (y * 16 + x) * 4;
                rgba[i..i + 4].copy_from_slice(&[220, 80, 120, 255]);
            }
        }
        let comp = SpriteExtrudeComp {
            profile: SpriteExtrudeProfile::Inflated {
                max_depth_layers: 8,
                roundness: 0.85,
            },
            ..Default::default()
        };
        let grid = rasterize_sprite_voxel_grid(16, 16, &rgba, None, &comp).unwrap();
        let count_z = |x: u32, y: u32| -> usize {
            (0..grid.dims[2])
                .filter(|&z| grid.cells[grid.idx(x, y, z)].is_some())
                .count()
        };
        let edge_z = count_z(2, 8);
        let center_z = count_z(8, 8);
        assert!(
            center_z > edge_z,
            "inflated center ({center_z}) must be thicker than perimeter ({edge_z})"
        );
    }

    #[test]
    fn oversized_or_transparent_sprite_rejected_safely() {
        let comp = SpriteExtrudeComp::default();
        assert!(bake_rgba_grid_to_splats(0, 16, &[], None, &comp).is_err());
        assert!(bake_rgba_grid_to_splats(256, 256, &vec![255; 256 * 256 * 4], None, &comp).is_err());
        assert!(bake_rgba_grid_to_splats(8, 8, &vec![0; 8 * 8 * 4], None, &comp).is_err());
    }
}
