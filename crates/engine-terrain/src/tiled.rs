//! Multi-Tile World Partition Streaming Terrain (`TiledHeightfield` + `STERR1` LZ4 codec).
//!
//! Enables multi-kilometer open worlds (`4km x 4km+`) with bounded memory:
//! - Divides the world into uniform `(tx, tz)` tiles of `tile_dim x tile_dim` vertices (`tile_world_size` meters).
//! - Streams tiles in/out via a camera-centered resident ring with LRU capacity eviction.
//! - Encodes/decodes compact `STERR1` LZ4 binary tile blobs (`tile_{tx}_{tz}.sterr`).
//! - Stitches resident tiles into a camera-snapped Virtual Clipmap Window (`TerrainFieldPack`)
//!   that feeds directly into `GpuTerrainField` -> `GpuTerrainClipmap` & the Water System!

use crate::biome::BiomeLayer;
use crate::generator::{TerrainGenConfig, classify_biomes};
use crate::grid::{HeightfieldGrid, TerrainFieldPack, sanitize_f32};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const STERR_MAGIC: &[u8; 6] = b"STERR1";

/// Integer world-partition tile coordinate `(tx, tz)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct TileCoord {
    pub tx: i32,
    pub tz: i32,
}

impl TileCoord {
    #[inline]
    pub const fn new(tx: i32, tz: i32) -> Self {
        Self { tx, tz }
    }

    #[inline]
    pub fn file_name(self) -> String {
        format!("tile_{}_{}.sterr", self.tx, self.tz)
    }

    #[inline]
    pub fn chebyshev_dist(self, other: Self) -> i32 {
        (self.tx - other.tx).abs().max((self.tz - other.tz).abs())
    }
}

/// Configuration for a multi-tile world-partitioned terrain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TiledTerrainConfig {
    /// Vertex resolution per tile side (`32..=512`, default `128`).
    #[serde(default = "default_tile_dim")]
    pub tile_dim: u32,
    /// World meters covered by one tile along X and Z (`8.0..=1024.0`, default `128.0`).
    #[serde(default = "default_tile_world_size")]
    pub tile_world_size: f32,
    /// Load tiles within Chebyshev radius `<= load_radius_tiles` of camera tile (`1..=6`, default `2`).
    #[serde(default = "default_load_radius")]
    pub load_radius_tiles: i32,
    /// Evict tiles strictly beyond `unload_radius_tiles` (`>= load_radius_tiles + 1`, default `3`).
    #[serde(default = "default_unload_radius")]
    pub unload_radius_tiles: i32,
    /// Maximum resident tiles kept in RAM before LRU eviction (`9..=128`, default `36`).
    #[serde(default = "default_max_resident")]
    pub max_resident_tiles: usize,
    /// Virtual GPU Clipmap window resolution uploaded to `GpuTerrainField` (`64..=1024`, default `512`).
    #[serde(default = "default_window_res")]
    pub window_res: u32,
    /// World meters covered by the camera-following `GpuTerrainField` window (`32.0..=2048.0`, default `384.0`).
    #[serde(default = "default_window_world_size")]
    pub window_world_size: f32,
}

fn default_tile_dim() -> u32 {
    128
}
fn default_tile_world_size() -> f32 {
    128.0
}
fn default_load_radius() -> i32 {
    2
}
fn default_unload_radius() -> i32 {
    3
}
fn default_max_resident() -> usize {
    36
}
fn default_window_res() -> u32 {
    512
}
fn default_window_world_size() -> f32 {
    384.0
}

impl Default for TiledTerrainConfig {
    fn default() -> Self {
        Self {
            tile_dim: default_tile_dim(),
            tile_world_size: default_tile_world_size(),
            load_radius_tiles: default_load_radius(),
            unload_radius_tiles: default_unload_radius(),
            max_resident_tiles: default_max_resident(),
            window_res: default_window_res(),
            window_world_size: default_window_world_size(),
        }
    }
}

impl TiledTerrainConfig {
    pub fn sanitized(&self) -> Self {
        let lr = self.load_radius_tiles.clamp(1, 6);
        let ur = self.unload_radius_tiles.max(lr + 1).min(8);
        Self {
            tile_dim: self.tile_dim.clamp(16, 512),
            tile_world_size: sanitize_f32(self.tile_world_size, 128.0).clamp(8.0, 1024.0),
            load_radius_tiles: lr,
            unload_radius_tiles: ur,
            max_resident_tiles: self.max_resident_tiles.clamp(9, 128),
            window_res: self.window_res.clamp(64, 1024),
            window_world_size: sanitize_f32(self.window_world_size, 384.0).clamp(32.0, 2048.0),
        }
    }
}

/// Resident data for one world-partition tile.
#[derive(Clone, Debug)]
pub struct TerrainTileData {
    pub coord: TileCoord,
    pub dim: u32,
    pub tile_world_size: f32,
    pub heights: Vec<f32>,
    pub biomes: Vec<u8>,
    pub moisture: Vec<u8>,
    pub flow: Vec<[f32; 2]>,
    pub last_used_frame: u64,
    pub dirty: bool,
}

impl TerrainTileData {
    pub fn new_flat(coord: TileCoord, dim: u32, tile_world_size: f32, height: f32) -> Self {
        let d = dim.clamp(16, 512);
        let n = (d as usize) * (d as usize);
        Self {
            coord,
            dim: d,
            tile_world_size: tile_world_size.max(1.0),
            heights: vec![sanitize_f32(height, 0.0); n],
            biomes: vec![0u8; n],
            moisture: vec![128u8; n],
            flow: vec![[0.0, 0.0]; n],
            last_used_frame: 0,
            dirty: false,
        }
    }

    /// Procedurally synthesize a seamless world-space tile deterministically from `(tx, tz)` and `cfg`.
    /// Neighboring tiles share exact world-space coordinates at their border vertices -> zero cracks!
    pub fn generate_procedural(
        coord: TileCoord,
        dim: u32,
        tile_world_size: f32,
        cfg: &TerrainGenConfig,
        biomes: &[BiomeLayer],
    ) -> Self {
        let d = dim.clamp(16, 512);
        let cs = tile_world_size / ((d - 1) as f32);
        let ox = (coord.tx as f32) * tile_world_size;
        let oz = (coord.tz as f32) * tile_world_size;

        let c = cfg.sanitized();
        let mut grid = HeightfieldGrid::new(d, d, cs, 16);
        grid.water_level = c.water_level;

        for iz in 0..d {
            for ix in 0..d {
                let wx = ox + (ix as f32) * cs;
                let wz = oz + (iz as f32) * cs;
                let h = eval_seamless_world_fbm(wx, wz, &c);
                let idx = (iz as usize) * (d as usize) + (ix as usize);
                grid.heights[idx] = h;
            }
        }
        classify_biomes(&mut grid, biomes);
        Self {
            coord,
            dim: d,
            tile_world_size,
            heights: grid.heights,
            biomes: grid.biomes,
            moisture: grid.moisture,
            flow: grid.flow,
            last_used_frame: 0,
            dirty: false,
        }
    }

    #[inline]
    pub fn idx(&self, ix: u32, iz: u32) -> usize {
        let x = ix.min(self.dim - 1) as usize;
        let z = iz.min(self.dim - 1) as usize;
        z * (self.dim as usize) + x
    }

    /// Bilinear height + biome + moisture + flow lookup in normalized tile UV `[0, 1]`.
    pub fn sample_uv(&self, u: f32, v: f32) -> (f32, u8, u8, [f32; 2]) {
        let max_f = (self.dim - 1) as f32;
        let fx = (u.clamp(0.0, 1.0)) * max_f;
        let fz = (v.clamp(0.0, 1.0)) * max_f;
        let ix0 = (fx.floor() as u32).min(self.dim - 2);
        let iz0 = (fz.floor() as u32).min(self.dim - 2);
        let tx = (fx - ix0 as f32).clamp(0.0, 1.0);
        let tz = (fz - iz0 as f32).clamp(0.0, 1.0);

        let i00 = self.idx(ix0, iz0);
        let i10 = self.idx(ix0 + 1, iz0);
        let i01 = self.idx(ix0, iz0 + 1);
        let i11 = self.idx(ix0 + 1, iz0 + 1);

        let h0 = self.heights[i00] + (self.heights[i10] - self.heights[i00]) * tx;
        let h1 = self.heights[i01] + (self.heights[i11] - self.heights[i01]) * tx;
        let h = h0 + (h1 - h0) * tz;

        let f0x = self.flow[i00][0] + (self.flow[i10][0] - self.flow[i00][0]) * tx;
        let f1x = self.flow[i01][0] + (self.flow[i11][0] - self.flow[i01][0]) * tx;
        let fx_v = f0x + (f1x - f0x) * tz;

        let f0z = self.flow[i00][1] + (self.flow[i10][1] - self.flow[i00][1]) * tx;
        let f1z = self.flow[i01][1] + (self.flow[i11][1] - self.flow[i01][1]) * tx;
        let fz_v = f0z + (f1z - f0z) * tz;

        let nix = (fx.round() as u32).min(self.dim - 1);
        let niz = (fz.round() as u32).min(self.dim - 1);
        let ni = self.idx(nix, niz);
        (h, self.biomes[ni], self.moisture[ni], [fx_v, fz_v])
    }

    /// Encode this tile into compact `STERR1` LZ4 binary bytes for disk/VFS persistence.
    pub fn encode_sterr(&self) -> Vec<u8> {
        let n = (self.dim as usize) * (self.dim as usize);
        let mut raw = Vec::with_capacity(n * 14);
        for &h in &self.heights[..n] {
            raw.extend_from_slice(&h.to_le_bytes());
        }
        raw.extend_from_slice(&self.biomes[..n]);
        raw.extend_from_slice(&self.moisture[..n]);
        for f in &self.flow[..n] {
            raw.extend_from_slice(&f[0].to_le_bytes());
            raw.extend_from_slice(&f[1].to_le_bytes());
        }
        let compressed = lz4_flex::compress_prepend_size(&raw);
        let mut out = Vec::with_capacity(22 + compressed.len());
        out.extend_from_slice(STERR_MAGIC);
        out.extend_from_slice(&self.coord.tx.to_le_bytes());
        out.extend_from_slice(&self.coord.tz.to_le_bytes());
        out.extend_from_slice(&self.dim.to_le_bytes());
        out.extend_from_slice(&self.tile_world_size.to_le_bytes());
        out.extend_from_slice(&compressed);
        out
    }

    /// Decode a `STERR1` LZ4 binary tile blob back into `TerrainTileData`.
    pub fn decode_sterr(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 22 || &bytes[0..6] != STERR_MAGIC {
            return Err("Invalid STERR1 magic header".to_string());
        }
        let tx = i32::from_le_bytes(bytes[6..10].try_into().unwrap());
        let tz = i32::from_le_bytes(bytes[10..14].try_into().unwrap());
        let dim = u32::from_le_bytes(bytes[14..18].try_into().unwrap());
        let tile_world_size = f32::from_le_bytes(bytes[18..22].try_into().unwrap());
        if !(16..=512).contains(&dim) || !tile_world_size.is_finite() || tile_world_size <= 0.0 {
            return Err(format!("Invalid STERR1 header params: dim={dim}, size={tile_world_size}"));
        }
        let raw = lz4_flex::decompress_size_prepended(&bytes[22..])
            .map_err(|e| format!("STERR1 LZ4 decompress failed: {e}"))?;
        let n = (dim as usize) * (dim as usize);
        let expected = n * 14;
        if raw.len() != expected {
            return Err(format!("STERR1 payload length mismatch: got {}, expected {expected}", raw.len()));
        }
        let mut off = 0usize;
        let mut heights = Vec::with_capacity(n);
        for _ in 0..n {
            heights.push(f32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        let biomes = raw[off..off + n].to_vec();
        off += n;
        let moisture = raw[off..off + n].to_vec();
        off += n;
        let mut flow = Vec::with_capacity(n);
        for _ in 0..n {
            let fx = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            let fz = f32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
            flow.push([fx, fz]);
            off += 8;
        }
        Ok(Self {
            coord: TileCoord::new(tx, tz),
            dim,
            tile_world_size,
            heights,
            biomes,
            moisture,
            flow,
            last_used_frame: 0,
            dirty: false,
        })
    }
}

/// Summary returned by `TiledHeightfield::update_resident_ring`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TileStreamDelta {
    pub loaded: Vec<TileCoord>,
    pub evicted: Vec<TileCoord>,
}

/// Multi-tile world-partitioned terrain runtime manager.
#[derive(Clone, Debug)]
pub struct TiledHeightfield {
    pub config: TiledTerrainConfig,
    pub gen_config: TerrainGenConfig,
    pub biomes: Vec<BiomeLayer>,
    pub tiles: HashMap<TileCoord, TerrainTileData>,
    pub last_window_center: Option<[f32; 2]>,
}

impl TiledHeightfield {
    pub fn new(
        config: TiledTerrainConfig,
        gen_config: TerrainGenConfig,
        biomes: Vec<BiomeLayer>,
    ) -> Self {
        Self {
            config: config.sanitized(),
            gen_config: gen_config.sanitized(),
            biomes,
            tiles: HashMap::new(),
            last_window_center: None,
        }
    }

    #[inline]
    pub fn world_to_tile(&self, wx: f32, wz: f32) -> TileCoord {
        let s = self.config.tile_world_size;
        TileCoord::new((wx / s).floor() as i32, (wz / s).floor() as i32)
    }

    #[inline]
    pub fn resident_count(&self) -> usize {
        self.tiles.len()
    }

    /// Stream tiles in/out around `camera_xz`, enforcing `load_radius_tiles`, `unload_radius_tiles`,
    /// and `max_resident_tiles` LRU eviction.
    /// `loader` can load a tile from VFS/disk (`Some(tile)`) or return `None` to fall back to
    /// deterministic seamless procedural synthesis.
    pub fn update_resident_ring<F>(
        &mut self,
        camera_xz: [f32; 2],
        frame_idx: u64,
        mut loader: F,
    ) -> TileStreamDelta
    where
        F: FnMut(TileCoord) -> Option<TerrainTileData>,
    {
        let cfg = self.config.sanitized();
        let center = self.world_to_tile(camera_xz[0], camera_xz[1]);
        let mut delta = TileStreamDelta::default();

        // 1. Touch & load tiles inside `load_radius_tiles`
        for dz in -cfg.load_radius_tiles..=cfg.load_radius_tiles {
            for dx in -cfg.load_radius_tiles..=cfg.load_radius_tiles {
                let tc = TileCoord::new(center.tx + dx, center.tz + dz);
                if let Some(existing) = self.tiles.get_mut(&tc) {
                    existing.last_used_frame = frame_idx;
                } else {
                    let mut tile = loader(tc).unwrap_or_else(|| {
                        TerrainTileData::generate_procedural(
                            tc,
                            cfg.tile_dim,
                            cfg.tile_world_size,
                            &self.gen_config,
                            &self.biomes,
                        )
                    });
                    tile.last_used_frame = frame_idx;
                    self.tiles.insert(tc, tile);
                    delta.loaded.push(tc);
                }
            }
        }

        // 2. Evict tiles outside `unload_radius_tiles`
        let to_evict: Vec<TileCoord> = self
            .tiles
            .keys()
            .copied()
            .filter(|tc| tc.chebyshev_dist(center) > cfg.unload_radius_tiles)
            .collect();
        for tc in to_evict {
            self.tiles.remove(&tc);
            delta.evicted.push(tc);
        }

        // 3. Enforce `max_resident_tiles` via LRU eviction (never evict active load ring)
        while self.tiles.len() > cfg.max_resident_tiles {
            let lru = self
                .tiles
                .iter()
                .filter(|(tc, _)| tc.chebyshev_dist(center) > cfg.load_radius_tiles)
                .min_by_key(|(_, t)| t.last_used_frame)
                .map(|(&tc, _)| tc);
            let Some(victim) = lru else {
                break;
            };
            self.tiles.remove(&victim);
            delta.evicted.push(victim);
        }

        delta
    }

    /// Seamless world-space height, normal, biome, moisture, and flow sampling across resident tiles.
    pub fn sample_world(&self, wx: f32, wz: f32) -> (f32, Vec3, u8, u8, [f32; 2]) {
        let (h, b, m, f) = self.sample_world_raw(wx, wz);
        let eps = (self.config.tile_world_size / (self.config.tile_dim as f32)).clamp(0.15, 2.0);
        let hx0 = self.sample_world_raw(wx - eps, wz).0;
        let hx1 = self.sample_world_raw(wx + eps, wz).0;
        let hz0 = self.sample_world_raw(wx, wz - eps).0;
        let hz1 = self.sample_world_raw(wx, wz + eps).0;
        let n = Vec3::new(hx0 - hx1, 2.0 * eps, hz0 - hz1).normalize_or_zero();
        let normal = if n.is_finite() && n.length_squared() > 0.25 {
            n
        } else {
            Vec3::Y
        };
        (h, normal, b, m, f)
    }

    fn sample_world_raw(&self, wx: f32, wz: f32) -> (f32, u8, u8, [f32; 2]) {
        let s = self.config.tile_world_size;
        let tc = self.world_to_tile(wx, wz);
        if let Some(tile) = self.tiles.get(&tc) {
            let u = (wx - (tc.tx as f32) * s) / s;
            let v = (wz - (tc.tz as f32) * s) / s;
            tile.sample_uv(u, v)
        } else {
            let h = eval_seamless_world_fbm(wx, wz, &self.gen_config);
            (h, 0, 128, [0.0, 0.0])
        }
    }

    /// Stitch resident tiles into a camera-snapped Virtual Clipmap Window (`TerrainFieldPack`)
    /// ready for `GpuTerrainField::upload_full`.
    pub fn pack_virtual_window(&mut self, camera_xz: [f32; 2]) -> TerrainFieldPack {
        let cfg = self.config.sanitized();
        let res = cfg.window_res;
        let ws = cfg.window_world_size;
        let cell = ws / ((res - 1) as f32);
        let snap = cell * 4.0;
        let cx = (camera_xz[0] / snap).round() * snap;
        let cz = (camera_xz[1] / snap).round() * snap;
        self.last_window_center = Some([cx, cz]);

        let min_x = cx - 0.5 * ws;
        let min_z = cz - 0.5 * ws;
        let n = (res as usize) * (res as usize);
        let mut hn = Vec::with_capacity(n);
        let mut bf = Vec::with_capacity(n);
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for iz in 0..res {
            let wz = min_z + (iz as f32) * cell;
            for ix in 0..res {
                let wx = min_x + (ix as f32) * cell;
                let (h, normal, biome, moist, flow) = self.sample_world(wx, wz);
                min_y = min_y.min(h);
                max_y = max_y.max(h);
                hn.push([h, normal.x, normal.y, normal.z]);
                bf.push([biome as f32, (moist as f32) * (1.0 / 255.0), flow[0], flow[1]]);
            }
        }
        if !min_y.is_finite() || !max_y.is_finite() {
            min_y = -1.0;
            max_y = 1.0;
        }
        TerrainFieldPack {
            grid_x: res,
            grid_z: res,
            world_min_x: min_x,
            world_min_z: min_z,
            world_size_x: ws,
            world_size_z: ws,
            min_y,
            max_y,
            water_level: self.gen_config.water_level,
            height_normal_rgba: hn,
            biome_flow_rgba: bf,
        }
    }
}

#[inline]
fn hash_i2(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut n = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iz as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    (n & 0xFFFF) as f32 / 65535.0
}

fn value_noise_2d(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let a = hash_i2(ix, iz, seed);
    let b = hash_i2(ix + 1, iz, seed);
    let c = hash_i2(ix, iz + 1, seed);
    let d = hash_i2(ix + 1, iz + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

fn eval_seamless_world_fbm(wx: f32, wz: f32, cfg: &TerrainGenConfig) -> f32 {
    let mut amp = 1.0f32;
    let mut freq = cfg.frequency * 0.15;
    let mut sum = 0.0f32;
    let mut norm = 0.0f32;
    for oct in 0..cfg.octaves {
        let n = value_noise_2d(wx * freq, wz * freq, cfg.seed.wrapping_add(oct * 1013));
        let ridge = 1.0 - (n * 2.0 - 1.0).abs();
        let v = n * (1.0 - cfg.ridge_weight) + ridge * ridge * cfg.ridge_weight;
        sum += v * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    let h01 = if norm > 1e-6 { sum / norm } else { 0.5 };
    (h01 * 2.0 - 1.0) * cfg.amplitude
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biome::default_biomes;

    #[test]
    fn sterr1_lz4_roundtrip_and_world_partition_streaming_ring() {
        let cfg = TiledTerrainConfig {
            tile_dim: 32,
            tile_world_size: 64.0,
            load_radius_tiles: 1,
            unload_radius_tiles: 2,
            max_resident_tiles: 12,
            window_res: 64,
            window_world_size: 128.0,
        };
        let gen_cfg = TerrainGenConfig {
            amplitude: 12.0,
            water_level: Some(-1.5),
            ..Default::default()
        };
        let mut world = TiledHeightfield::new(cfg, gen_cfg, default_biomes());

        // Frame 1 at origin: loads 3x3 = 9 tiles
        let d1 = world.update_resident_ring([0.0, 0.0], 1, |_| None);
        assert_eq!(d1.loaded.len(), 9);
        assert_eq!(world.resident_count(), 9);

        // Verify zero-seam height continuity across tile boundary x = 64.0 between (0,0) and (1,0)
        let h_left = world.sample_world(63.999, 10.0).0;
        let h_right = world.sample_world(64.001, 10.0).0;
        assert!(
            (h_left - h_right).abs() < 0.05,
            "Cross-tile boundary must be continuous: {h_left} vs {h_right}"
        );

        // Verify STERR1 LZ4 encode/decode roundtrip preserves heights & flow losslessly
        let tile0 = world.tiles.get(&TileCoord::new(0, 0)).unwrap().clone();
        let bytes = tile0.encode_sterr();
        assert!(bytes.len() < tile0.heights.len() * 14, "STERR1 LZ4 must compress");
        let decoded = TerrainTileData::decode_sterr(&bytes).expect("decode STERR1");
        assert_eq!(decoded.coord, tile0.coord);
        assert_eq!(decoded.dim, tile0.dim);
        assert_eq!(decoded.heights, tile0.heights);
        assert_eq!(decoded.biomes, tile0.biomes);

        // Camera jumps 4 tiles east -> old tiles evicted, resident count stays bounded!
        let d2 = world.update_resident_ring([260.0, 0.0], 2, |_| None);
        assert_eq!(d2.loaded.len(), 9);
        assert_eq!(d2.evicted.len(), 9);
        assert_eq!(world.resident_count(), 9);

        // Pack virtual Clipmap window for GpuTerrainField
        let pack = world.pack_virtual_window([260.0, 0.0]);
        assert_eq!(pack.grid_x, 64);
        assert_eq!(pack.grid_z, 64);
        assert_eq!(pack.height_normal_rgba.len(), 64 * 64);
        assert_eq!(pack.water_level, Some(-1.5));
    }
}
