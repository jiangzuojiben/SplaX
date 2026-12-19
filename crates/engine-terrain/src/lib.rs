pub mod baker;
pub mod biome;
pub mod brush;
pub mod generator;
pub mod grid;
pub mod query;
pub mod scatter;
pub mod spline;
pub mod tiled;
pub mod trails;

pub use baker::{MAX_SPLATS_PER_CHUNK, TerrainChunkBake, bake_terrain_chunk};
pub use biome::{BiomeLayer, TrailReaction, default_biomes};
pub use brush::{BrushStrokeResult, TerrainBrushKind, TerrainBrushOp, apply_brush_to_grid};
pub use generator::{
    TerrainClipmapConfig, TerrainGenConfig, TerrainRenderMode, TerrainWaterMode, classify_biomes,
    generate_heightfield,
};
pub use grid::{
    DirtyRect, HeightfieldGrid, MAX_CELL_SIZE, MAX_CHUNK_SIZE, MAX_GRID_DIM, MIN_CELL_SIZE,
    MIN_CHUNK_SIZE, MIN_GRID_DIM, TerrainFieldPack, TerrainFieldSubRect, TerrainRaycastHit,
    TerrainSample,
};
pub use query::{WorldTerrainEntry, WorldTerrainQuery};
pub use tiled::{TerrainTileData, TileCoord, TileStreamDelta, TiledHeightfield, TiledTerrainConfig};
pub use scatter::{ScatterKind, ScatterRule, default_scatter_rules};
pub use spline::{TerrainSpline, TerrainSplineKind, apply_spline, sample_catmull_rom};
pub use trails::{TerrainTrailConfig, TerrainTrailContact, TrailChannel};

use glam::{Mat4, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::OnceLock;

#[inline]
fn default_biomes_static() -> &'static [BiomeLayer] {
    static DEFAULT_BIOMES: OnceLock<Vec<BiomeLayer>> = OnceLock::new();
    DEFAULT_BIOMES.get_or_init(default_biomes).as_slice()
}

/// Fast, deterministic 64-bit mixer for in-memory `grid_fingerprint()` checks (~5-10x faster than SipHash).
#[inline]
fn fp_mix(state: &mut u64, val: u64) {
    let mut x = state.wrapping_add(val).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    *state = x ^ (x >> 31);
}

#[inline]
fn fp_mix_bytes(state: &mut u64, bytes: &[u8]) {
    fp_mix(state, bytes.len() as u64);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(c);
        fp_mix(state, u64::from_le_bytes(arr));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut arr = [0u8; 8];
        arr[..rem.len()].copy_from_slice(rem);
        fp_mix(state, u64::from_le_bytes(arr));
    }
}

/// First-class ECS Terrain component combining Ink Studio-inspired procedural heightfields,
/// spline roads/rivers, per-cell biomes, pixel contour ribbons, foliage scatter, sparse brush deltas,
/// and Play-mode interactive `TerrainTrails`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TerrainComp {
    #[serde(default)]
    pub config: TerrainGenConfig,
    #[serde(default = "default_biomes")]
    pub biomes: Vec<BiomeLayer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub splines: Vec<TerrainSpline>,
    #[serde(default = "default_scatter_rules")]
    pub scatter_rules: Vec<ScatterRule>,
    #[serde(default)]
    pub trails_config: TerrainTrailConfig,

    /// Sparse manual/crater height deltas keyed by linear vertex index (`iz * grid_x + ix`),
    /// layered deterministically on top of `config` + `splines` for ultra-compact RON/JSON scenes!
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub height_deltas: BTreeMap<u32, f32>,
    /// Sparse manual biome overrides keyed by linear vertex index.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub biome_overrides: BTreeMap<u32, u8>,
    /// Sparse manual flow vector overrides keyed by linear vertex index.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub flow_overrides: BTreeMap<u32, [f32; 2]>,

    // ── Transient runtime caches (stripped on serde, isolated across Edit/Play snapshots) ──
    #[serde(skip)]
    #[schemars(skip)]
    pub cached_grid: Option<Arc<HeightfieldGrid>>,
    #[serde(skip)]
    #[schemars(skip)]
    cached_fingerprint: u64,
    #[serde(skip)]
    #[schemars(skip)]
    base_heights: Option<Arc<Vec<f32>>>,
    #[serde(skip)]
    #[schemars(skip)]
    base_biomes: Option<Arc<Vec<u8>>>,
    #[serde(skip)]
    #[schemars(skip)]
    base_flow: Option<Arc<Vec<[f32; 2]>>>,
    #[serde(skip)]
    #[schemars(skip)]
    pub active_trails: Vec<TerrainTrailContact>,
    #[serde(skip)]
    #[schemars(skip)]
    pub dirty_chunks: Vec<(u32, u32)>,
    /// Accumulated dirty vertex rect for O(brush_area) incremental `GpuTerrainField` texture uploads.
    #[serde(skip)]
    #[schemars(skip)]
    pub pending_dirty_rect: Option<DirtyRect>,
}

impl Default for TerrainComp {
    fn default() -> Self {
        Self {
            config: TerrainGenConfig::default(),
            biomes: default_biomes(),
            splines: Vec::new(),
            scatter_rules: default_scatter_rules(),
            trails_config: TerrainTrailConfig::default(),
            height_deltas: BTreeMap::new(),
            biome_overrides: BTreeMap::new(),
            flow_overrides: BTreeMap::new(),
            cached_grid: None,
            cached_fingerprint: 0,
            base_heights: None,
            base_biomes: None,
            base_flow: None,
            active_trails: Vec::new(),
            dirty_chunks: Vec::new(),
            pending_dirty_rect: None,
        }
    }
}

/// Compact structured inspect snapshot returned by `splax terrain inspect` and Studio UI.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TerrainInspectSnapshot {
    pub grid_x: u32,
    pub grid_z: u32,
    pub cell_size: f32,
    pub world_size: [f32; 2],
    pub chunk_size: u32,
    pub chunk_counts: [u32; 2],
    pub min_height: f32,
    pub max_height: f32,
    pub water_level: Option<f32>,
    pub biome_count: usize,
    pub biome_names: Vec<String>,
    pub spline_count: usize,
    pub scatter_rule_count: usize,
    pub edited_vertex_count: usize,
    pub active_trail_count: usize,
}

impl TerrainComp {
    /// Construct a new `TerrainComp` with the given generator config and default biomes/scatter/trails.
    pub fn new(config: TerrainGenConfig) -> Self {
        Self {
            config: config.sanitized(),
            ..Self::default()
        }
    }

    /// Drop all transient caches & Play trails (called on `clone_snapshot` / `patch_entity`).
    pub fn reset_runtime_state(&mut self) {
        self.cached_grid = None;
        self.cached_fingerprint = 0;
        self.base_heights = None;
        self.base_biomes = None;
        self.base_flow = None;
        self.active_trails.clear();
        self.dirty_chunks.clear();
        self.pending_dirty_rect = None;
    }

    /// Take and clear the accumulated vertex-space dirty rect for incremental GPU field upload.
    pub fn take_pending_dirty_rect(&mut self) -> Option<DirtyRect> {
        self.pending_dirty_rect.take()
    }

    /// Build a GPU-ready full `TerrainFieldPack` in world space using `global` transform.
    pub fn build_gpu_field_pack(&self, global: Mat4) -> TerrainFieldPack {
        let grid = self.grid_cow();
        let (scale, _rot, trans) = if global.is_finite() && global.determinant().abs() > 1e-6 {
            global.to_scale_rotation_translation()
        } else {
            (Vec3::ONE, glam::Quat::IDENTITY, Vec3::ZERO)
        };
        grid.build_full_field_pack(trans, scale)
    }

    /// Build a GPU-ready incremental sub-rect field pack in world space.
    pub fn build_gpu_subrect_field(&self, rect: DirtyRect, global: Mat4) -> TerrainFieldSubRect {
        let grid = self.grid_cow();
        let (scale, _rot, trans) = if global.is_finite() && global.determinant().abs() > 1e-6 {
            global.to_scale_rotation_translation()
        } else {
            (Vec3::ONE, glam::Quat::IDENTITY, Vec3::ZERO)
        };
        grid.build_subrect_field(rect, trans.y, scale.y)
    }

    /// Zero-allocation slice of effective biome layers (falls back to static default biomes when empty).
    pub fn effective_biomes_slice(&self) -> &[BiomeLayer] {
        if self.biomes.is_empty() {
            default_biomes_static()
        } else {
            &self.biomes
        }
    }

    /// Structural fingerprint covering every parameter that affects the materialized `HeightfieldGrid`,
    /// guaranteeing edits to `config`, `splines`, `biomes`, or sparse deltas never read a stale cache.
    fn grid_fingerprint(&self) -> u64 {
        let mut h = 0x243F_6A88_85A3_08D3u64;
        let c = self.config.sanitized();
        fp_mix(&mut h, c.seed as u64);
        fp_mix(&mut h, ((c.grid_x as u64) << 32) | (c.grid_z as u64));
        fp_mix(&mut h, ((c.cell_size.to_bits() as u64) << 32) | (c.chunk_size as u64));
        fp_mix(&mut h, ((c.amplitude.to_bits() as u64) << 32) | (c.frequency.to_bits() as u64));
        fp_mix(&mut h, ((c.octaves as u64) << 32) | (c.ridge_weight.to_bits() as u64));
        fp_mix(
            &mut h,
            match c.terrace_steps {
                Some(v) => (1u64 << 32) | (v as u64),
                None => 0,
            },
        );
        fp_mix(
            &mut h,
            ((c.island_falloff.to_bits() as u64) << 32) | (c.erosion_iterations as u64),
        );
        fp_mix(
            &mut h,
            match c.water_level {
                Some(w) => (1u64 << 32) | (w.to_bits() as u64),
                None => 0,
            },
        );
        fp_mix(&mut h, self.biomes.len() as u64);
        for b in &self.biomes {
            fp_mix_bytes(&mut h, b.name.as_bytes());
            fp_mix(&mut h, ((b.min_height.to_bits() as u64) << 32) | (b.max_height.to_bits() as u64));
            fp_mix(&mut h, b.max_slope_deg.to_bits() as u64);
        }
        fp_mix(&mut h, self.splines.len() as u64);
        for sp in &self.splines {
            fp_mix_bytes(&mut h, sp.name.as_bytes());
            fp_mix(&mut h, ((sp.kind as u64) << 32) | (sp.width.to_bits() as u64));
            fp_mix(&mut h, ((sp.falloff.to_bits() as u64) << 32) | (sp.depth.to_bits() as u64));
            fp_mix(&mut h, ((sp.biome_id as u64) << 32) | (sp.flow_speed.to_bits() as u64));
            fp_mix(&mut h, sp.points_xz.len() as u64);
            for p in &sp.points_xz {
                fp_mix(&mut h, ((p[0].to_bits() as u64) << 32) | (p[1].to_bits() as u64));
            }
            if let Some(ref s3) = sp.spline3d {
                fp_mix(&mut h, s3.content_hash());
            }
        }
        fp_mix(&mut h, self.height_deltas.len() as u64);
        for (&k, &v) in &self.height_deltas {
            fp_mix(&mut h, ((k as u64) << 32) | (v.to_bits() as u64));
        }
        fp_mix(&mut h, self.biome_overrides.len() as u64);
        for (&k, &v) in &self.biome_overrides {
            fp_mix(&mut h, ((k as u64) << 8) | (v as u64));
        }
        fp_mix(&mut h, self.flow_overrides.len() as u64);
        for (&k, &v) in &self.flow_overrides {
            fp_mix(&mut h, k as u64);
            fp_mix(&mut h, ((v[0].to_bits() as u64) << 32) | (v[1].to_bits() as u64));
        }
        h.max(1)
    }

    /// Clear all manual sparse deltas/overrides and rebuild the procedural + spline baseline.
    pub fn regenerate(&mut self, new_config: TerrainGenConfig) {
        self.config = new_config.sanitized();
        self.height_deltas.clear();
        self.biome_overrides.clear();
        self.flow_overrides.clear();
        self.reset_runtime_state();
        self.ensure_grid();
    }

    /// Re-run automatic slope/elevation biome classification across the CURRENT sculpted heights
    /// (including `height_deltas`), persisting updated biome differences cleanly.
    pub fn reclassify_biomes(&mut self) {
        self.biome_overrides.clear();
        self.ensure_grid();
        let biomes: &[BiomeLayer] = if self.biomes.is_empty() {
            default_biomes_static()
        } else {
            &self.biomes
        };
        if let Some(ref mut grid_arc) = self.cached_grid {
            let grid = Arc::make_mut(grid_arc);
            classify_biomes(grid, biomes);
            if let Some(ref base_b) = self.base_biomes {
                for (i, (&cur, &base)) in grid.biomes.iter().zip(base_b.iter()).enumerate() {
                    if cur != base {
                        self.biome_overrides.insert(i as u32, cur);
                    }
                }
            }
        }
        self.cached_fingerprint = self.grid_fingerprint();
    }

    /// Share `cached_grid` via O(1) `Arc::clone` when synchronized, or build a fresh grid otherwise.
    pub fn grid_arc(&self) -> Arc<HeightfieldGrid> {
        let fp = self.grid_fingerprint();
        if let Some(ref g) = self.cached_grid {
            if self.cached_fingerprint == fp {
                return Arc::clone(g);
            }
        }
        let (grid, _, _, _) = self.build_base_and_apply_deltas();
        Arc::new(grid)
    }

    /// Borrow `cached_grid` with zero allocation/clone when synchronized, or build a fresh grid otherwise.
    pub fn grid_cow(&self) -> std::borrow::Cow<'_, HeightfieldGrid> {
        let fp = self.grid_fingerprint();
        if let Some(ref g) = self.cached_grid {
            if self.cached_fingerprint == fp {
                return std::borrow::Cow::Borrowed(g.as_ref());
            }
        }
        let (grid, _, _, _) = self.build_base_and_apply_deltas();
        std::borrow::Cow::Owned(grid)
    }

    /// Build a fresh `HeightfieldGrid` without mutating `self` (used by read-only queries & assembly).
    pub fn materialize_grid(&self) -> HeightfieldGrid {
        self.grid_cow().into_owned()
    }

    /// Ensure `self.cached_grid` and baseline buffers are materialized and synchronized.
    pub fn ensure_grid(&mut self) -> &HeightfieldGrid {
        let fp = self.grid_fingerprint();
        let needs_rebuild = self.cached_grid.is_none()
            || self.base_heights.is_none()
            || self.cached_fingerprint != fp;
        if needs_rebuild {
            let (grid, bh, bb, bf) = self.build_base_and_apply_deltas();
            self.cached_grid = Some(Arc::new(grid));
            self.base_heights = Some(Arc::new(bh));
            self.base_biomes = Some(Arc::new(bb));
            self.base_flow = Some(Arc::new(bf));
            self.cached_fingerprint = fp;
        }
        self.cached_grid
            .as_deref()
            .expect("terrain grid materialized")
    }

    fn build_base_and_apply_deltas(
        &self,
    ) -> (HeightfieldGrid, Vec<f32>, Vec<u8>, Vec<[f32; 2]>) {
        let biomes = self.effective_biomes_slice();
        let max_b = biomes.len().saturating_sub(1) as u8;
        let mut grid = generate_heightfield(&self.config, biomes);
        for sp in &self.splines {
            apply_spline(&mut grid, sp, max_b);
        }
        let base_h = grid.heights.clone();
        let base_b = grid.biomes.clone();
        let base_f = grid.flow.clone();

        let len = grid.cell_count();
        for (&idx, &dh) in &self.height_deltas {
            if (idx as usize) < len && dh.is_finite() {
                grid.heights[idx as usize] = (grid.heights[idx as usize] + dh).clamp(-512.0, 512.0);
            }
        }
        for (&idx, &b) in &self.biome_overrides {
            if (idx as usize) < len {
                grid.biomes[idx as usize] = b.min(max_b);
            }
        }
        for (&idx, &fv) in &self.flow_overrides {
            if (idx as usize) < len && fv[0].is_finite() && fv[1].is_finite() {
                grid.flow[idx as usize] = [fv[0].clamp(-12.0, 12.0), fv[1].clamp(-12.0, 12.0)];
            }
        }
        (grid, base_h, base_b, base_f)
    }

    /// Salt hashing global baking parameters (`biomes`, `scatter_rules`, `contour`, `cliff_fill`, `splat_scale`)
    /// so any style change cleanly invalidates chunk hashes in `AssetServer`.
    pub fn bake_style_salt(&self) -> u64 {
        let mut h = DefaultHasher::new();
        let c = self.config.sanitized();
        c.seed.hash(&mut h);
        c.contour_enabled.hash(&mut h);
        c.contour_step.to_bits().hash(&mut h);
        c.cliff_fill_enabled.hash(&mut h);
        c.scatter_enabled.hash(&mut h);
        c.scatter_density.to_bits().hash(&mut h);
        c.splat_scale.to_bits().hash(&mut h);
        c.outline_group_id.hash(&mut h);
        c.render_mode.hash(&mut h);
        c.water_mode.hash(&mut h);
        for b in self.effective_biomes_slice() {
            b.name.hash(&mut h);
            b.color.hash(&mut h);
            b.ramp_id.hash(&mut h);
            (b.footprint as u8).hash(&mut h);
            b.color_noise.to_bits().hash(&mut h);
            (b.trail_reaction as u8).hash(&mut h);
        }
        for r in &self.scatter_rules {
            r.name.hash(&mut h);
            (r.kind as u8).hash(&mut h);
            r.biome_id.hash(&mut h);
            r.density.to_bits().hash(&mut h);
            r.max_slope_deg.to_bits().hash(&mut h);
            r.scale.to_bits().hash(&mut h);
            r.color.hash(&mut h);
            r.ramp_id.hash(&mut h);
            r.min_above_water.to_bits().hash(&mut h);
            r.max_above_water.map(|v| v.to_bits()).hash(&mut h);
        }
        h.finish()
    }

    /// Bake a single `(cx, cz)` chunk using the materialized `HeightfieldGrid`.
    pub fn bake_chunk(&self, grid: &HeightfieldGrid, cx: u32, cz: u32) -> TerrainChunkBake {
        let biomes = self.effective_biomes_slice();
        bake_terrain_chunk(grid, cx, cz, &self.config, biomes, &self.scatter_rules)
    }

    /// Apply a brush stroke in terrain-local XZ coordinates, updating both the cached grid
    /// AND the exact sparse deltas (`height_deltas` / `biome_overrides` / `flow_overrides`).
    pub fn apply_brush_local(&mut self, op: &TerrainBrushOp) -> BrushStrokeResult {
        self.ensure_grid();
        let max_b = self.effective_biomes_slice().len().saturating_sub(1) as u8;
        let res = {
            let grid = Arc::make_mut(self.cached_grid.as_mut().expect("cached grid"));
            apply_brush_to_grid(grid, op, max_b)
        };
        if let (Some(grid), Some(bh), Some(bb), Some(bf)) = (
            self.cached_grid.as_ref(),
            self.base_heights.as_ref(),
            self.base_biomes.as_ref(),
            self.base_flow.as_ref(),
        ) {
            for &vi in &res.modified_vertices {
                let i = vi as usize;
                let dh = grid.heights[i] - bh[i];
                if dh.abs() > 1e-5 {
                    self.height_deltas.insert(vi, dh);
                } else {
                    self.height_deltas.remove(&vi);
                }
                if grid.biomes[i] != bb[i] {
                    self.biome_overrides.insert(vi, grid.biomes[i]);
                } else {
                    self.biome_overrides.remove(&vi);
                }
                let df0 = (grid.flow[i][0] - bf[i][0]).abs();
                let df1 = (grid.flow[i][1] - bf[i][1]).abs();
                if df0 > 1e-4 || df1 > 1e-4 {
                    self.flow_overrides.insert(vi, grid.flow[i]);
                } else {
                    self.flow_overrides.remove(&vi);
                }
            }
        }
        self.cached_fingerprint = self.grid_fingerprint();
        for &c in &res.dirty_chunks {
            if !self.dirty_chunks.contains(&c) {
                self.dirty_chunks.push(c);
            }
        }
        if let Some(dr) = res.dirty_rect {
            self.pending_dirty_rect = Some(match self.pending_dirty_rect {
                Some(prev) => prev.union(dr),
                None => dr,
            });
        }
        res
    }

    /// Convenience helper for Luau/GAS gameplay craters (`ctx.terrain.stamp_crater`).
    pub fn stamp_crater_local(
        &mut self,
        local_x: f32,
        local_z: f32,
        radius: f32,
        depth: f32,
    ) -> BrushStrokeResult {
        let biomes = self.effective_biomes_slice();
        let dirt_biome = biomes
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case("dirtpath") || b.name.eq_ignore_ascii_case("rockcliff"))
            .unwrap_or(1.min(biomes.len().saturating_sub(1))) as u8;
        self.apply_brush_local(&TerrainBrushOp {
            kind: TerrainBrushKind::StampCrater,
            center_xz: [local_x, local_z],
            radius,
            strength: depth.abs(),
            biome_id: dirt_biome,
            ..Default::default()
        })
    }

    #[inline]
    fn sample_world_core(
        grid: &HeightfieldGrid,
        m: Mat4,
        inv: Mat4,
        inv_t: Mat4,
        world_x: f32,
        world_z: f32,
    ) -> (Vec3, Vec3, Vec3, u8, [f32; 2]) {
        let wx = if world_x.is_finite() { world_x } else { 0.0 };
        let wz = if world_z.is_finite() { world_z } else { 0.0 };

        // If terrain is tilted (rotated around X or Z), intersect the world vertical line `(wx, *, wz)`!
        let is_tilted = m.y_axis.x.abs() > 1e-4 || m.y_axis.z.abs() > 1e-4;
        let (lp, biome_id, wp, wn) = if is_tilted {
            if let Some(hit) = Self::raycast_with_grid_inv(
                grid,
                m,
                inv,
                inv_t,
                Vec3::new(wx, 500.0, wz),
                Vec3::NEG_Y,
                1000.0,
            ) {
                let hp = Vec3::from(hit.position);
                let loc = inv.transform_point3(hp);
                (loc, hit.biome_id, hp, Vec3::from(hit.normal))
            } else {
                let loc = inv.transform_point3(Vec3::new(wx, 0.0, wz));
                let cx = loc.x.clamp(grid.origin_x(), grid.origin_x() + grid.world_size_x());
                let cz = loc.z.clamp(grid.origin_z(), grid.origin_z() + grid.world_size_z());
                let h = grid.sample_height(cx, cz);
                let n = grid.sample_normal(cx, cz);
                let b = grid.sample_biome(cx, cz);
                let p = m.transform_point3(Vec3::new(cx, h, cz));
                let wn0 = inv_t.transform_vector3(n).normalize_or_zero();
                let wn = if wn0.is_finite() && wn0.length_squared() > 0.25 { wn0 } else { Vec3::Y };
                (Vec3::new(cx, h, cz), b, p, wn)
            }
        } else {
            let loc = inv.transform_point3(Vec3::new(wx, 0.0, wz));
            let cx = loc.x.clamp(grid.origin_x(), grid.origin_x() + grid.world_size_x());
            let cz = loc.z.clamp(grid.origin_z(), grid.origin_z() + grid.world_size_z());
            let h = grid.sample_height(cx, cz);
            let n = grid.sample_normal(cx, cz);
            let b = grid.sample_biome(cx, cz);
            let p = m.transform_point3(Vec3::new(cx, h, cz));
            let wn0 = inv_t.transform_vector3(n).normalize_or_zero();
            let wn = if wn0.is_finite() && wn0.length_squared() > 0.25 { wn0 } else { Vec3::Y };
            (Vec3::new(cx, h, cz), b, p, wn)
        };

        let flow_l = grid.sample_flow(lp.x, lp.z);
        let wf = m.transform_vector3(Vec3::new(flow_l[0], 0.0, flow_l[1]));
        let flow = [
            if wf.x.is_finite() { wf.x } else { 0.0 },
            if wf.z.is_finite() { wf.z } else { 0.0 },
        ];
        (lp, wp, wn, biome_id, flow)
    }

    /// Batch-friendly world-space surface query returning `(world_height, world_normal, world_flow)`
    /// with ZERO `grid_fingerprint`, ZERO `Mat4::inverse`, and ZERO `String` allocations per point.
    pub fn sample_world_surface_with_grid(
        grid: &HeightfieldGrid,
        terrain_global: Mat4,
        inv_global: Mat4,
        world_x: f32,
        world_z: f32,
    ) -> (f32, [f32; 3], [f32; 2]) {
        let inv_t = inv_global.transpose();
        let (_, wp, wn, _, flow) =
            Self::sample_world_core(grid, terrain_global, inv_global, inv_t, world_x, world_z);
        (wp.y, wn.to_array(), flow)
    }

    /// Batch-friendly world-space terrain sample reusing a pre-fetched `HeightfieldGrid`, biome slice,
    /// and precomputed `(terrain_global, inv_global)` transform pair (zero fingerprint or inverse per call).
    pub fn sample_world_with_grid(
        grid: &HeightfieldGrid,
        biomes: &[BiomeLayer],
        terrain_global: Mat4,
        inv_global: Mat4,
        world_x: f32,
        world_z: f32,
    ) -> TerrainSample {
        let inv_t = inv_global.transpose();
        let (lp, wp, wn, biome_id, flow) =
            Self::sample_world_core(grid, terrain_global, inv_global, inv_t, world_x, world_z);

        let biome_name = biomes
            .get(biome_id as usize)
            .map(|b| b.name.clone())
            .unwrap_or_else(|| format!("Biome_{biome_id}"));
        let water_depth = match grid.water_level {
            Some(wl) => {
                let wy = terrain_global.transform_point3(Vec3::new(lp.x, wl, lp.z)).y;
                (wy - wp.y).max(0.0)
            }
            None => 0.0,
        };
        let slope_deg = wn.y.clamp(-1.0, 1.0).acos().to_degrees();
        TerrainSample {
            pos: wp.to_array(),
            height: wp.y,
            normal: wn.to_array(),
            slope_deg,
            biome_id,
            biome_name,
            water_depth,
            is_underwater: water_depth > 1e-3,
            flow,
        }
    }

    /// Sample world-space height, normal, slope, biome, water depth, and flow at world `(wx, wz)`.
    pub fn sample_world(&self, terrain_global: Mat4, world_x: f32, world_z: f32) -> TerrainSample {
        let grid = self.grid_cow();
        let biomes = self.effective_biomes_slice();
        let (m, inv) = if terrain_global.is_finite() && terrain_global.determinant().abs() > 1e-8 {
            (terrain_global, terrain_global.inverse())
        } else {
            (Mat4::IDENTITY, Mat4::IDENTITY)
        };
        Self::sample_world_with_grid(&grid, biomes, m, inv, world_x, world_z)
    }

    #[inline]
    fn raycast_with_grid_inv(
        grid: &HeightfieldGrid,
        terrain_global: Mat4,
        inv: Mat4,
        inv_t: Mat4,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
    ) -> Option<TerrainRaycastHit> {
        if !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let dir_w = dir.normalize_or_zero();
        if dir_w.length_squared() < 0.5 {
            return None;
        }
        let lo = inv.transform_point3(origin);
        let ld_unnorm = inv.transform_vector3(dir_w);
        let scale_factor = ld_unnorm.length();
        if !scale_factor.is_finite() || scale_factor < 1e-6 {
            return None;
        }
        let ld = ld_unnorm / scale_factor;
        let hit = grid.raycast_local(lo, ld, max_dist * scale_factor)?;
        let wp = terrain_global.transform_point3(Vec3::from(hit.position));
        let wn = inv_t
            .transform_vector3(Vec3::from(hit.normal))
            .normalize_or_zero();
        let dist = wp.distance(origin);
        if dist > max_dist {
            return None;
        }
        Some(TerrainRaycastHit {
            distance: dist,
            position: wp.to_array(),
            normal: if wn.is_finite() && wn.length_squared() > 0.25 {
                wn.to_array()
            } else {
                [0.0, 1.0, 0.0]
            },
            biome_id: hit.biome_id,
        })
    }

    /// World-space raycast against an already-materialized `HeightfieldGrid` (zero extra rebuilds).
    pub fn raycast_with_grid(
        grid: &HeightfieldGrid,
        terrain_global: Mat4,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
    ) -> Option<TerrainRaycastHit> {
        if terrain_global.determinant().abs() <= 1e-8 || !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let inv = terrain_global.inverse();
        let inv_t = inv.transpose();
        Self::raycast_with_grid_inv(grid, terrain_global, inv, inv_t, origin, dir, max_dist)
    }

    /// World-space raycast against this terrain entity.
    pub fn raycast_world(
        &self,
        terrain_global: Mat4,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
    ) -> Option<TerrainRaycastHit> {
        let grid = self.grid_cow();
        Self::raycast_with_grid(&grid, terrain_global, origin, dir, max_dist)
    }

    /// Add one interactive `TerrainTrailContact` (in terrain-local XZ) respecting `max_contacts`.
    pub fn add_trail_contact(&mut self, contact: TerrainTrailContact) {
        if !self.trails_config.enabled {
            return;
        }
        let Some(clean) = contact.sanitized(self.trails_config.decay_seconds) else {
            return;
        };
        let cap = self.trails_config.max_contacts.clamp(1, 64) as usize;
        if self.active_trails.len() >= cap {
            self.active_trails.remove(0);
        }
        self.active_trails.push(clean);
    }

    /// Advance trail ages by `dt` and prune expired contacts.
    pub fn step_trails(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.active_trails.retain_mut(|c| {
            c.age += dt;
            c.age.is_finite() && c.age < c.duration
        });
    }

    /// Produce a structured summary snapshot for CLI `splax terrain inspect` and Studio UI.
    pub fn inspect_snapshot(&self) -> TerrainInspectSnapshot {
        let grid = self.grid_cow();
        let (cx, cz) = grid.chunk_counts();
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for &h in &grid.heights {
            if h.is_finite() {
                min_h = min_h.min(h);
                max_h = max_h.max(h);
            }
        }
        if !min_h.is_finite() {
            min_h = 0.0;
            max_h = 0.0;
        }
        TerrainInspectSnapshot {
            grid_x: grid.grid_x,
            grid_z: grid.grid_z,
            cell_size: grid.cell_size,
            world_size: [grid.world_size_x(), grid.world_size_z()],
            chunk_size: grid.chunk_size,
            chunk_counts: [cx, cz],
            min_height: min_h,
            max_height: max_h,
            water_level: grid.water_level,
            biome_count: self.biomes.len(),
            biome_names: self.biomes.iter().map(|b| b.name.clone()).collect(),
            spline_count: self.splines.len(),
            scatter_rule_count: self.scatter_rules.len(),
            edited_vertex_count: self
                .height_deltas
                .len()
                .max(self.biome_overrides.len())
                .max(self.flow_overrides.len()),
            active_trail_count: self.active_trails.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heightfield_triangle_interpolation_normal_and_raycast_accuracy() {
        let mut grid = HeightfieldGrid::new(16, 16, 0.25, 8);
        // Planar ramp: h(x, z) = 0.5 * x + 0.25 * z + 1.0
        for iz in 0..grid.grid_z {
            for ix in 0..grid.grid_x {
                let (lx, lz) = grid.vertex_local_xz(ix, iz);
                let i = grid.idx(ix, iz);
                grid.heights[i] = 0.5 * lx + 0.25 * lz + 1.0;
            }
        }
        let h = grid.sample_height(0.37, -0.42);
        let expected_h = 0.5 * 0.37 + 0.25 * (-0.42) + 1.0;
        assert!((h - expected_h).abs() < 1e-4, "got {h}, expected {expected_h}");

        let n = grid.sample_normal(0.37, -0.42);
        let expected_n = Vec3::new(-0.5, 1.0, -0.25).normalize();
        assert!(n.distance(expected_n) < 1e-3, "got {n:?}, expected {expected_n:?}");

        // Raycast straight down from y = 10
        let hit = grid
            .raycast_local(Vec3::new(0.37, 10.0, -0.42), Vec3::NEG_Y, 20.0)
            .expect("raycast hit");
        assert!((hit.position[1] - expected_h).abs() < 2e-3);
        assert!((hit.distance - (10.0 - expected_h)).abs() < 2e-3);
    }

    #[test]
    fn chunk_dirty_isolation_cliff_fill_and_sparse_ron_roundtrip() {
        let mut tc = TerrainComp {
            config: TerrainGenConfig {
                grid_x: 32,
                grid_z: 32,
                cell_size: 0.20,
                chunk_size: 16,
                amplitude: 1.2,
                water_level: Some(-0.1),
                ..Default::default()
            },
            splines: vec![TerrainSpline {
                name: "ValleyRiver".into(),
                kind: TerrainSplineKind::River,
                points_xz: vec![[-2.8, -2.2], [-0.5, 0.0], [2.6, 2.2]],
                spline3d: None,
                width: 0.5,
                falloff: 0.6,
                depth: 0.65,
                biome_id: 5,
                flow_speed: 2.0,
            }],
            ..Default::default()
        };

        let g0 = tc.ensure_grid().clone();
        let salt = tc.bake_style_salt();
        let hash_far_before = g0.chunk_content_hash(1, 1, salt);
        let hash_near_before = g0.chunk_content_hash(0, 0, salt);

        // Stamp a sharp crater in bottom-left chunk (0, 0) ONLY
        let res = tc.stamp_crater_local(-2.0, -2.0, 0.6, 0.9);
        assert!(!res.modified_vertices.is_empty());
        assert!(res.dirty_chunks.contains(&(0, 0)));
        assert!(
            !res.dirty_chunks.contains(&(1, 1)),
            "Local crater in chunk (0,0) must NOT dirty far chunk (1,1): {:?}",
            res.dirty_chunks
        );

        let g1 = tc.ensure_grid().clone();
        assert_ne!(g1.chunk_content_hash(0, 0, salt), hash_near_before);
        assert_eq!(
            g1.chunk_content_hash(1, 1, salt),
            hash_far_before,
            "Untouched chunk (1,1) hash must stay identical for AssetServer zero-rebake!"
        );

        // Verify chunk bake produces surface + cliff/water/scatter splats matching trail_reactions length
        let bake = tc.bake_chunk(&g1, 0, 0);
        assert!(!bake.splats.is_empty());
        assert_eq!(bake.splats.len(), bake.trail_reactions.len());

        // Verify river spline generated non-zero flow along channel
        let river_flow = g1.sample_flow(-0.5, 0.0);
        assert!(
            river_flow[0].hypot(river_flow[1]) > 0.25,
            "River spline must populate Flow Map velocity, got {river_flow:?}"
        );

        // Verify compact RON roundtrip reproduces identical heights & biomes!
        let ron_str = ron::ser::to_string_pretty(&tc, ron::ser::PrettyConfig::default())
            .expect("serialize TerrainComp RON");
        let restored: TerrainComp = ron::from_str(&ron_str).expect("deserialize TerrainComp RON");
        assert!(restored.cached_grid.is_none());
        let g2 = restored.materialize_grid();
        assert_eq!(g1.heights, g2.heights);
        assert_eq!(g1.biomes, g2.biomes);
        assert_eq!(g1.flow, g2.flow);
    }

    #[test]
    fn adversarial_nan_inf_degenerate_config_and_trails_never_panic() {
        let mut tc = TerrainComp {
            config: TerrainGenConfig {
                grid_x: 0,
                grid_z: 9999,
                cell_size: f32::NAN,
                chunk_size: 0,
                amplitude: f32::INFINITY,
                frequency: -5.0,
                octaves: 0,
                terrace_steps: Some(0),
                water_level: Some(f32::NAN),
                ..Default::default()
            },
            ..Default::default()
        };
        let g = tc.ensure_grid().clone();
        assert!(g.grid_x >= MIN_GRID_DIM && g.grid_z <= MAX_GRID_DIM);
        assert!(g.cell_size.is_finite() && g.cell_size >= MIN_CELL_SIZE);
        assert!(g.raycast_local(Vec3::splat(f32::NAN), Vec3::NEG_Y, 10.0).is_none());
        assert!(g.raycast_local(Vec3::ZERO, Vec3::ZERO, 10.0).is_none());

        // NaN brush & NaN trails must safely no-op
        let r = tc.apply_brush_local(&TerrainBrushOp {
            center_xz: [f32::NAN, 0.0],
            radius: f32::INFINITY,
            strength: f32::NAN,
            ..Default::default()
        });
        assert!(r.modified_vertices.is_empty());

        tc.add_trail_contact(TerrainTrailContact {
            pos_xz: [f32::NAN, 1.0],
            radius: 0.4,
            strength: 1.0,
            channel: TrailChannel::Ripple,
            age: 0.0,
            duration: 2.0,
        });
        assert!(tc.active_trails.is_empty());

        tc.add_trail_contact(TerrainTrailContact {
            pos_xz: [0.0, 0.0],
            radius: 0.4,
            strength: 1.0,
            channel: TrailChannel::Print,
            age: 0.0,
            duration: 1.0,
        });
        assert_eq!(tc.active_trails.len(), 1);
        tc.step_trails(1.5);
        assert!(tc.active_trails.is_empty(), "Expired trails must prune cleanly");
    }

    #[test]
    fn phase1_review_regressions_seam_halo_empty_scatter_fingerprint_and_nan_guards() {
        // 1. Exact dirty-chunk seam bijection: modifying vertex (ck + 1, 4) MUST dirty chunk (0, 0)!
        let mut tc = TerrainComp {
            config: TerrainGenConfig {
                grid_x: 33,
                grid_z: 33,
                cell_size: 0.20,
                chunk_size: 16,
                amplitude: 0.5,
                ..Default::default()
            },
            ..Default::default()
        };
        let g0 = tc.ensure_grid().clone();
        let salt = tc.bake_style_salt();
        let h0_before = g0.chunk_content_hash(0, 0, salt);
        let (vx, vz) = g0.vertex_local_xz(17, 4); // ix = ck + 1 = 17!
        let seam_res = tc.apply_brush_local(&TerrainBrushOp {
            kind: TerrainBrushKind::Raise,
            center_xz: [vx, vz],
            radius: 0.08, // tight radius touching ONLY vertex (17, 4)
            strength: 1.0,
            ..Default::default()
        });
        assert!(
            seam_res.dirty_chunks.contains(&(0, 0)),
            "Vertex ix=ck+1 affects chunk (0,0) cliff neighbor halo and MUST mark (0,0) dirty: {:?}",
            seam_res.dirty_chunks
        );
        let g1 = tc.ensure_grid().clone();
        assert_ne!(g1.chunk_content_hash(0, 0, salt), h0_before);

        // 2. Empty scatter_rules must roundtrip through RON as empty (NOT resurrect defaults!)
        tc.scatter_rules.clear();
        let ron_s = ron::ser::to_string_pretty(&tc, ron::ser::PrettyConfig::default()).unwrap();
        let rt: TerrainComp = ron::from_str(&ron_s).unwrap();
        assert!(rt.scatter_rules.is_empty(), "Empty scatter_rules must survive RON roundtrip");

        // 3. Cached grid fingerprint invalidates when mutating config.seed after ensure_grid()
        let h_seed_a = tc.ensure_grid().heights.clone();
        tc.config.seed = 7777;
        let h_seed_b = tc.ensure_grid().heights.clone();
        assert_ne!(h_seed_a, h_seed_b, "Mutating config.seed must invalidate cached_grid");

        // 4. NaN ScatterRule & NaN sample_world & NaN brush radius must stay 100% finite / no-op!
        tc.scatter_rules.push(ScatterRule {
            name: "BadNan".into(),
            kind: ScatterKind::PineTree,
            biome_id: 0,
            density: f32::NAN,
            max_slope_deg: f32::NAN,
            scale: f32::NAN,
            color: [255, 0, 0],
            ramp_id: 1,
            min_above_water: f32::NAN,
            max_above_water: None,
        });
        let g_nan = tc.materialize_grid();
        let baked = tc.bake_chunk(&g_nan, 0, 0);
        assert!(baked.splats.len() <= MAX_SPLATS_PER_CHUNK);
        for sp in &baked.splats {
            assert!(
                sp.pos_density[0].is_finite()
                    && sp.pos_density[1].is_finite()
                    && sp.pos_density[2].is_finite()
            );
        }
        let s_nan = tc.sample_world(Mat4::from_scale(Vec3::splat(f32::NAN)), f32::NAN, f32::INFINITY);
        assert!(s_nan.height.is_finite() && s_nan.pos[0].is_finite() && s_nan.pos[1].is_finite());

        let brush_nan = tc.apply_brush_local(&TerrainBrushOp {
            center_xz: [0.0, 0.0],
            radius: f32::NAN,
            strength: 1.0,
            ..Default::default()
        });
        assert!(brush_nan.modified_vertices.is_empty(), "NaN brush radius must safely no-op");

        // 5. Underground ray shooting downward must NOT fabricate an off-ray hit above origin!
        let mut flat = HeightfieldGrid::new(8, 8, 0.25, 4);
        flat.heights.fill(2.0);
        assert!(
            flat.raycast_local(Vec3::new(0.0, 0.5, 0.0), Vec3::NEG_Y, 10.0)
                .is_none(),
            "Underground ray shooting downward away from surface must return None"
        );
    }

    #[test]
    fn large_scale_terrain_field_dirty_rect_and_external_water_mode() {
        // 1. Verify grid dimensions beyond legacy 256 limit (e.g. 512x512 covering 512m x 512m)
        let cfg = TerrainGenConfig {
            grid_x: 512,
            grid_z: 512,
            cell_size: 1.0,
            amplitude: 48.0,
            water_level: Some(-2.0),
            render_mode: TerrainRenderMode::GpuClipmapSplats,
            water_mode: TerrainWaterMode::ExternalWaterSystem,
            ..Default::default()
        };
        let mut tc = TerrainComp::new(cfg);
        let g = tc.ensure_grid();
        assert_eq!(g.grid_x, 512);
        assert_eq!(g.grid_z, 512);
        assert!((g.world_size_x() - 511.0).abs() < 1e-3);

        // 2. ExternalWaterSystem must skip baking legacy water splats
        let mut legacy_tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 32,
            grid_z: 32,
            water_level: Some(10.0),
            water_mode: TerrainWaterMode::LegacyBakedWater,
            scatter_enabled: false,
            cliff_fill_enabled: false,
            ..Default::default()
        });
        let g_leg = legacy_tc.ensure_grid().clone();
        let bake_leg = legacy_tc.bake_chunk(&g_leg, 0, 0);

        legacy_tc.config.water_mode = TerrainWaterMode::ExternalWaterSystem;
        let bake_ext = legacy_tc.bake_chunk(&g_leg, 0, 0);
        assert!(
            bake_ext.splats.len() < bake_leg.splats.len(),
            "ExternalWaterSystem must omit legacy static water splats ({} vs {})",
            bake_ext.splats.len(),
            bake_leg.splats.len()
        );

        // 3. Brush stroke produces accurate DirtyRect & incremental sub-rect GPU field pack
        let stroke = tc.apply_brush_local(&TerrainBrushOp {
            kind: TerrainBrushKind::Raise,
            center_xz: [0.0, 0.0],
            radius: 4.0,
            strength: 3.0,
            ..Default::default()
        });
        assert!(stroke.dirty_rect.is_some());
        let dr = tc.take_pending_dirty_rect().expect("pending dirty rect");
        assert!(dr.width() >= 5 && dr.width() <= 20);
        let sub = tc.build_gpu_subrect_field(dr, Mat4::IDENTITY);
        assert_eq!(sub.height_normal_rgba.len(), (dr.width() * dr.height()) as usize);
        assert_eq!(sub.biome_flow_rgba.len(), (dr.width() * dr.height()) as usize);

        // 4. Unified WorldTerrainQuery matches direct sampling
        let mut wq = WorldTerrainQuery::new();
        wq.push(WorldTerrainEntry::from_comp(7, &tc, Mat4::IDENTITY));
        let (eid, h, n, _f) = wq.sample_surface(0.0, 0.0).expect("hit");
        assert_eq!(eid, 7);
        assert!(h.is_finite() && n.length() > 0.9);
    }
}
