//! Unified world-space terrain query abstraction (`WorldTerrainQuery`).
//!
//! Consolidates height, normal, biome, flow, water-depth, and raycast queries across
//! gameplay KCC, MPM collision, chemistry, audio, VFX, water shoreline/shoaling, and scripting,
//! transparently supporting both single-grid heightfields (`HeightfieldGrid`, up to `2048x2048`)
//! and multi-tile world-partitioned terrains (added in M1.5).

use crate::biome::BiomeLayer;
use crate::grid::{HeightfieldGrid, TerrainFieldPack, TerrainRaycastHit, TerrainSample};
use crate::tiled::TiledHeightfield;
use crate::TerrainComp;
use glam::{Mat4, Vec3};

/// Lightweight borrowed or owned reference to a terrain surface's heightfield + world transform.
#[derive(Clone, Debug)]
pub struct WorldTerrainEntry {
    pub entity_id: u64,
    pub model: Mat4,
    pub inv_model: Mat4,
    pub inv_transpose: Mat4,
    pub grid: HeightfieldGrid,
    pub biomes: Vec<BiomeLayer>,
}

impl WorldTerrainEntry {
    /// Construct a query entry from an active `TerrainComp` and its `GlobalTransform`.
    pub fn from_comp(entity_id: u64, tc: &TerrainComp, global: Mat4) -> Self {
        let (m, inv) = if global.is_finite() && global.determinant().abs() > 1e-6 {
            (global, global.inverse())
        } else {
            (Mat4::IDENTITY, Mat4::IDENTITY)
        };
        let inv_t = inv.transpose();
        Self {
            entity_id,
            model: m,
            inv_model: inv,
            inv_transpose: inv_t,
            grid: tc.grid_cow().into_owned(),
            biomes: tc.effective_biomes_slice().to_vec(),
        }
    }

    /// True if world `(wx, wz)` projects inside this terrain's local XZ domain.
    #[inline]
    pub fn contains_world_xz(&self, wx: f32, wz: f32) -> bool {
        if !wx.is_finite() || !wz.is_finite() {
            return false;
        }
        let loc = self.inv_model.transform_point3(Vec3::new(wx, 0.0, wz));
        self.grid.contains_local_xz(loc.x, loc.z)
    }

    /// Fast world-space `(height, normal, flow_xz)` lookup with zero string allocation.
    #[inline]
    pub fn sample_surface(&self, wx: f32, wz: f32) -> (f32, Vec3, [f32; 2]) {
        let (h, n, f) = TerrainComp::sample_world_surface_with_grid(
            &self.grid,
            self.model,
            self.inv_model,
            wx,
            wz,
        );
        (h, Vec3::from(n), f)
    }

    /// Full structured `TerrainSample` lookup at world `(wx, wz)`.
    pub fn sample_full(&self, wx: f32, wz: f32) -> TerrainSample {
        let (h, n, flow) = self.sample_surface(wx, wz);
        let loc = self.inv_model.transform_point3(Vec3::new(wx, h, wz));
        let biome_id = self.grid.sample_biome(loc.x, loc.z);
        let biome_name = self
            .biomes
            .get(biome_id as usize)
            .map(|b| b.name.clone())
            .unwrap_or_else(|| "Unknown".to_string());
        let water_depth = match self.grid.water_level {
            Some(wl) => {
                let wy = self.model.transform_point3(Vec3::new(loc.x, wl, loc.z)).y;
                (wy - h).max(0.0)
            }
            None => 0.0,
        };
        let slope_deg = n.y.clamp(-1.0, 1.0).acos().to_degrees();
        TerrainSample {
            pos: [wx, h, wz],
            height: h,
            normal: n.to_array(),
            slope_deg,
            biome_id,
            biome_name,
            water_depth,
            is_underwater: water_depth > 1e-3,
            flow,
        }
    }

    /// Pack this entry into a world-space `TerrainFieldPack` for shared `GpuTerrainField`.
    pub fn build_gpu_field_pack(&self) -> TerrainFieldPack {
        let (scale, _rot, trans) = self.model.to_scale_rotation_translation();
        self.grid.build_full_field_pack(trans, scale)
    }
}

/// Unified multi-terrain world query container shared by Gameplay, Water, MPM, Chemistry, Audio & Script.
#[derive(Clone, Debug, Default)]
pub struct WorldTerrainQuery {
    entries: Vec<WorldTerrainEntry>,
    tiled_world: Option<(u64, TiledHeightfield)>,
}

impl WorldTerrainQuery {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            tiled_world: None,
        }
    }

    pub fn set_tiled_world(&mut self, entity_id: u64, tiled: TiledHeightfield) {
        self.tiled_world = Some((entity_id, tiled));
    }

    pub fn push(&mut self, entry: WorldTerrainEntry) {
        self.entries.push(entry);
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.tiled_world.is_none()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len() + usize::from(self.tiled_world.is_some())
    }

    #[inline]
    pub fn entries(&self) -> &[WorldTerrainEntry] {
        &self.entries
    }

    /// Find the highest/containing terrain surface at world `(wx, wz)`.
    pub fn sample_surface(&self, wx: f32, wz: f32) -> Option<(u64, f32, Vec3, [f32; 2])> {
        let mut best: Option<(u64, f32, Vec3, [f32; 2])> = None;
        for entry in &self.entries {
            if !entry.contains_world_xz(wx, wz) {
                continue;
            }
            let (h, n, f) = entry.sample_surface(wx, wz);
            if best.map(|b| h > b.1).unwrap_or(true) {
                best = Some((entry.entity_id, h, n, f));
            }
        }
        if let Some((tid, ref tw)) = self.tiled_world {
            let (h, n, _b, _m, f) = tw.sample_world(wx, wz);
            if best.map(|b| h > b.1).unwrap_or(true) {
                best = Some((tid, h, n, f));
            }
        }
        best
    }

    /// Full `TerrainSample` query across all terrains at world `(wx, wz)`.
    pub fn sample_full(&self, wx: f32, wz: f32) -> Option<(u64, TerrainSample)> {
        let mut best: Option<(u64, TerrainSample)> = None;
        for entry in &self.entries {
            if !entry.contains_world_xz(wx, wz) {
                continue;
            }
            let s = entry.sample_full(wx, wz);
            if best.as_ref().map(|b| s.height > b.1.height).unwrap_or(true) {
                best = Some((entry.entity_id, s));
            }
        }
        best
    }

    /// Closest analytic raycast hit across all terrains.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(u64, TerrainRaycastHit)> {
        let mut best: Option<(u64, TerrainRaycastHit)> = None;
        for entry in &self.entries {
            if let Some(hit) = TerrainComp::raycast_with_grid_inv(
                &entry.grid,
                entry.model,
                entry.inv_model,
                entry.inv_transpose,
                origin,
                dir,
                max_dist,
            ) {
                if best.as_ref().map(|b| hit.distance < b.1.distance).unwrap_or(true) {
                    best = Some((entry.entity_id, hit));
                }
            }
        }
        best
    }

    /// Pack the primary terrain into a `TerrainFieldPack` for shared `GpuTerrainField`.
    pub fn pack_primary_gpu_field(&self) -> Option<TerrainFieldPack> {
        self.entries.first().map(|e| e.build_gpu_field_pack())
    }
}
