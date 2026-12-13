//! 2.5D Layered Dynamic Navigation Grid (ECS #29: `NavGridComp`) & Pathfinding Agent
//! (ECS #30: `NavAgentComp`).
//!
//! Features:
//! - Multi-layer heightfield spans (up to `MAX_SPANS_PER_CELL = 4` walkable levels per `(gx, gz)`
//!   cell — cleanly handles overpasses, wooden bridges, and multi-story watchtowers!).
//! - Sub-millisecond incremental local region rebuild (`rebuild_region(min_xz, max_xz)`) triggered
//!   automatically when terrain craters or destructible voxel blasts alter world geometry.
//! - Native `EnvironmentFieldComp` chemistry hazard weighting (AI smartly routes around wildfires,
//!   electrified puddles, and frost traps unless unavoidable).
//! - Explicit bidirectional/one-way `OffMeshLink`s (jumps, ladders, portals).
//! - 8-neighbor layered A* (`MAX_ASTAR_NODES = 16_384` budget cap) + 2.5D Line-of-Sight
//!   string-pulling for silky, grid-artifact-free paths.
//! - `NavAgentComp` with `Point`, `FollowEntity`, and `Patrol` goals, automatic repathing on
//!   `NavGridComp.generation` bumps, and lightweight RVO-inspired local crowd avoidance.

use crate::collision::{GameplayCollisionWorld, MAX_SURFACES_PER_XZ, safe_f32};
use glam::{Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub const MAX_NAV_GRID_DIM: usize = 128;
pub const MAX_SPANS_PER_CELL: usize = MAX_SURFACES_PER_XZ;
pub const MAX_ASTAR_NODES: usize = 16_384;
pub const MAX_OFF_MESH_LINKS: usize = 64;

fn default_true() -> bool {
    true
}
fn default_bounds_min() -> [f32; 2] {
    [-12.0, -12.0]
}
fn default_bounds_max() -> [f32; 2] {
    [12.0, 12.0]
}
fn default_cell_size() -> f32 {
    0.45
}
fn default_agent_radius() -> f32 {
    0.34
}
fn default_agent_height() -> f32 {
    1.35
}
fn default_max_slope() -> f32 {
    45.0
}
fn default_max_step() -> f32 {
    0.42
}
fn default_max_drop() -> f32 {
    1.25
}
fn default_hazard_weight() -> f32 {
    6.0
}
fn default_one() -> f32 {
    1.0
}
fn default_agent_speed() -> f32 {
    3.6
}
fn default_stopping_dist() -> f32 {
    0.35
}
fn default_repath_interval() -> f32 {
    0.35
}
fn default_avoid_radius() -> f32 {
    0.75
}
fn default_avoid_strength() -> f32 {
    1.6
}

/// Explicit off-mesh navigation traversal link (e.g., ledge jump, gap leap, teleporter).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OffMeshLink {
    pub start: [f32; 3],
    pub end: [f32; 3],
    #[serde(default = "default_true")]
    pub bidirectional: bool,
    #[serde(default = "default_one")]
    pub cost_mult: f32,
}

/// One walkable surface layer inside a `(gx, gz)` cell of the 2.5D `NavGridComp`.
#[derive(Copy, Clone, Debug)]
pub struct NavSpan {
    pub y: f32,
    pub clearance: f32,
    pub walkable: bool,
    /// Dynamic hazard cost multiplier (`1.0` = clean ground, `> 1.0` = fire/electricity/frost penalty).
    pub hazard_cost: f32,
}

#[derive(Clone, Debug, Default)]
pub struct NavCell {
    pub spans: Vec<NavSpan>,
}

/// Runtime baked 2.5D layered navigation grid (never persisted into RON/JSON scene files).
#[derive(Clone, Debug, Default)]
pub struct NavGridData {
    pub width: usize,
    pub depth: usize,
    pub origin_xz: [f32; 2],
    pub cell_size: f32,
    pub cells: Vec<NavCell>,
    pub walkable_span_count: usize,
    pub generation: u64,
}

impl NavGridData {
    #[inline]
    pub fn cell_index(&self, gx: usize, gz: usize) -> Option<usize> {
        if gx < self.width && gz < self.depth {
            Some(gz * self.width + gx)
        } else {
            None
        }
    }

    #[inline]
    pub fn cell_center_xz(&self, gx: usize, gz: usize) -> [f32; 2] {
        [
            self.origin_xz[0] + (gx as f32 + 0.5) * self.cell_size,
            self.origin_xz[1] + (gz as f32 + 0.5) * self.cell_size,
        ]
    }

    pub fn world_to_cell(&self, wx: f32, wz: f32) -> Option<(usize, usize)> {
        if !wx.is_finite()
            || !wz.is_finite()
            || self.width == 0
            || self.depth == 0
            || self.cell_size <= 1e-4
        {
            return None;
        }
        let gx = ((wx - self.origin_xz[0]) / self.cell_size).floor() as i64;
        let gz = ((wz - self.origin_xz[1]) / self.cell_size).floor() as i64;
        if gx >= 0 && gz >= 0 && (gx as usize) < self.width && (gz as usize) < self.depth {
            Some((gx as usize, gz as usize))
        } else {
            None
        }
    }

    /// Find nearest walkable `(gx, gz, span_idx)` to world point `p` within search radius in cells.
    /// Returns `None` if `p` is strictly farther than `search_cells` outside the grid bounds!
    pub fn find_nearest_span(&self, p: Vec3, search_cells: i32) -> Option<(usize, usize, usize)> {
        if !p.is_finite() || self.width == 0 || self.depth == 0 || self.cell_size <= 1e-4 {
            return None;
        }
        let cx = ((p.x - self.origin_xz[0]) / self.cell_size).floor() as i64;
        let cz = ((p.z - self.origin_xz[1]) / self.cell_size).floor() as i64;
        let rad = search_cells.clamp(0, 12) as i64;
        if cx + rad < 0
            || cz + rad < 0
            || cx - rad >= self.width as i64
            || cz - rad >= self.depth as i64
        {
            return None;
        }

        let mut best: Option<((usize, usize, usize), f32)> = None;
        for dz in -rad..=rad {
            let gz = cz + dz;
            if gz < 0 || gz >= self.depth as i64 {
                continue;
            }
            for dx in -rad..=rad {
                let gx = cx + dx;
                if gx < 0 || gx >= self.width as i64 {
                    continue;
                }
                let idx = (gz as usize) * self.width + (gx as usize);
                let cell = &self.cells[idx];
                let [wx, wz] = self.cell_center_xz(gx as usize, gz as usize);
                for (si, sp) in cell.spans.iter().enumerate() {
                    if !sp.walkable {
                        continue;
                    }
                    let d2 = (wx - p.x).powi(2) + (sp.y - p.y).powi(2) * 2.25 + (wz - p.z).powi(2);
                    if best.map(|(_, bd)| d2 < bd).unwrap_or(true) {
                        best = Some(((gx as usize, gz as usize, si), d2));
                    }
                }
            }
        }
        best.map(|(n, _)| n)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct NavGridInspectSnapshot {
    pub width: usize,
    pub depth: usize,
    pub cell_size: f32,
    pub walkable_spans: usize,
    pub generation: u64,
    pub off_mesh_link_count: usize,
}

/// ECS Component #29: 2.5D Layered Dynamic Navigation Grid.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct NavGridComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_bounds_min")]
    pub bounds_min: [f32; 2],
    #[serde(default = "default_bounds_max")]
    pub bounds_max: [f32; 2],
    #[serde(default = "default_cell_size")]
    pub cell_size: f32,
    #[serde(default = "default_agent_radius")]
    pub agent_radius: f32,
    #[serde(default = "default_agent_height")]
    pub agent_height: f32,
    #[serde(default = "default_max_slope")]
    pub max_slope_deg: f32,
    #[serde(default = "default_max_step")]
    pub max_step_height: f32,
    #[serde(default = "default_max_drop")]
    pub max_drop_height: f32,
    #[serde(default = "default_hazard_weight")]
    pub hazard_cost_weight: f32,
    #[serde(default)]
    pub off_mesh_links: Vec<OffMeshLink>,
    #[serde(default = "default_true")]
    pub auto_bake_on_play: bool,
    #[serde(skip)]
    pub runtime: NavGridData,
}

impl Default for NavGridComp {
    fn default() -> Self {
        Self {
            enabled: true,
            bounds_min: default_bounds_min(),
            bounds_max: default_bounds_max(),
            cell_size: default_cell_size(),
            agent_radius: default_agent_radius(),
            agent_height: default_agent_height(),
            max_slope_deg: default_max_slope(),
            max_step_height: default_max_step(),
            max_drop_height: default_max_drop(),
            hazard_cost_weight: default_hazard_weight(),
            off_mesh_links: Vec::new(),
            auto_bake_on_play: true,
            runtime: NavGridData::default(),
        }
    }
}

impl NavGridComp {
    pub fn sanitize(&mut self) {
        self.bounds_min[0] = safe_f32(self.bounds_min[0], -12.0).clamp(-500.0, 500.0);
        self.bounds_min[1] = safe_f32(self.bounds_min[1], -12.0).clamp(-500.0, 500.0);
        self.bounds_max[0] = safe_f32(self.bounds_max[0], 12.0).clamp(-500.0, 500.0);
        self.bounds_max[1] = safe_f32(self.bounds_max[1], 12.0).clamp(-500.0, 500.0);
        if self.bounds_max[0] <= self.bounds_min[0] + 0.5 {
            self.bounds_max[0] = self.bounds_min[0] + 4.0;
        }
        if self.bounds_max[1] <= self.bounds_min[1] + 0.5 {
            self.bounds_max[1] = self.bounds_min[1] + 4.0;
        }
        self.cell_size = safe_f32(self.cell_size, default_cell_size()).clamp(0.15, 4.0);
        self.agent_radius = safe_f32(self.agent_radius, default_agent_radius()).clamp(0.10, 2.5);
        self.agent_height =
            safe_f32(self.agent_height, default_agent_height()).clamp(self.agent_radius * 2.0, 8.0);
        self.max_slope_deg = safe_f32(self.max_slope_deg, default_max_slope()).clamp(5.0, 75.0);
        self.max_step_height = safe_f32(self.max_step_height, default_max_step()).clamp(0.05, 2.5);
        self.max_drop_height = safe_f32(self.max_drop_height, default_max_drop()).clamp(0.10, 8.0);
        self.hazard_cost_weight =
            safe_f32(self.hazard_cost_weight, default_hazard_weight()).clamp(0.0, 50.0);
        if self.off_mesh_links.len() > MAX_OFF_MESH_LINKS {
            self.off_mesh_links.truncate(MAX_OFF_MESH_LINKS);
        }
        self.off_mesh_links.retain(|l| {
            l.start.iter().all(|v| v.is_finite()) && l.end.iter().all(|v| v.is_finite())
        });
        for l in &mut self.off_mesh_links {
            l.cost_mult = safe_f32(l.cost_mult, 1.0).clamp(0.2, 20.0);
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = NavGridData::default();
    }

    pub fn inspect_snapshot(&self) -> NavGridInspectSnapshot {
        NavGridInspectSnapshot {
            width: self.runtime.width,
            depth: self.runtime.depth,
            cell_size: if self.runtime.cell_size > 0.0 {
                self.runtime.cell_size
            } else {
                self.cell_size
            },
            walkable_spans: self.runtime.walkable_span_count,
            generation: self.runtime.generation,
            off_mesh_link_count: self.off_mesh_links.len(),
        }
    }

    /// Full synchronous bake of the 2.5D layered navigation grid from the 3-source collision world.
    pub fn bake_full(&mut self, world: &GameplayCollisionWorld) {
        self.sanitize();
        let span_x = (self.bounds_max[0] - self.bounds_min[0]).max(0.5);
        let span_z = (self.bounds_max[1] - self.bounds_min[1]).max(0.5);
        let mut cell = self.cell_size;
        let mut w = (span_x / cell).ceil() as usize;
        let mut d = (span_z / cell).ceil() as usize;
        if w > MAX_NAV_GRID_DIM || d > MAX_NAV_GRID_DIM {
            let scale = (w.max(d) as f32) / (MAX_NAV_GRID_DIM as f32);
            cell *= scale;
            w = ((span_x / cell).ceil() as usize).clamp(1, MAX_NAV_GRID_DIM);
            d = ((span_z / cell).ceil() as usize).clamp(1, MAX_NAV_GRID_DIM);
        }
        w = w.clamp(1, MAX_NAV_GRID_DIM);
        d = d.clamp(1, MAX_NAV_GRID_DIM);

        let next_gen = self.runtime.generation.saturating_add(1);
        self.runtime = NavGridData {
            width: w,
            depth: d,
            origin_xz: self.bounds_min,
            cell_size: cell,
            cells: vec![NavCell::default(); w * d],
            walkable_span_count: 0,
            generation: next_gen,
        };
        self.rebuild_cell_range(world, 0, w - 1, 0, d - 1);
    }

    /// Sub-millisecond incremental local rebuild for a world XZ bounding box
    /// (called automatically after terrain craters, destructible voxel blasts, or chemistry updates).
    pub fn rebuild_region(
        &mut self,
        world: &GameplayCollisionWorld,
        min_xz: [f32; 2],
        max_xz: [f32; 2],
    ) -> usize {
        self.sanitize();
        if self.runtime.width == 0
            || self.runtime.depth == 0
            || !self.runtime.cell_size.is_finite()
            || self.runtime.cell_size <= 1e-4
        {
            self.bake_full(world);
            return self.runtime.cells.len();
        }
        if !min_xz[0].is_finite()
            || !min_xz[1].is_finite()
            || !max_xz[0].is_finite()
            || !max_xz[1].is_finite()
        {
            return 0;
        }
        // Normalize potentially inverted min/max bounds so integer subtraction can NEVER underflow!
        let lo_x = min_xz[0].min(max_xz[0]);
        let hi_x = min_xz[0].max(max_xz[0]);
        let lo_z = min_xz[1].min(max_xz[1]);
        let hi_z = min_xz[1].max(max_xz[1]);
        let pad = self.agent_radius + self.runtime.cell_size;
        let x0 = (((lo_x - pad) - self.runtime.origin_xz[0]) / self.runtime.cell_size).floor()
            as i64;
        let x1 = (((hi_x + pad) - self.runtime.origin_xz[0]) / self.runtime.cell_size).ceil()
            as i64;
        let z0 = (((lo_z - pad) - self.runtime.origin_xz[1]) / self.runtime.cell_size).floor()
            as i64;
        let z1 = (((hi_z + pad) - self.runtime.origin_xz[1]) / self.runtime.cell_size).ceil()
            as i64;
        if x1 < 0
            || z1 < 0
            || x0 >= self.runtime.width as i64
            || z0 >= self.runtime.depth as i64
        {
            return 0;
        }
        let gx0 = x0.clamp(0, self.runtime.width as i64 - 1) as usize;
        let gx1 = x1.clamp(0, self.runtime.width as i64 - 1) as usize;
        let gz0 = z0.clamp(0, self.runtime.depth as i64 - 1) as usize;
        let gz1 = z1.clamp(0, self.runtime.depth as i64 - 1) as usize;
        if gx0 > gx1 || gz0 > gz1 {
            return 0;
        }

        self.rebuild_cell_range(world, gx0, gx1, gz0, gz1);
        self.runtime.generation = self.runtime.generation.saturating_add(1);
        (gx1 - gx0 + 1) * (gz1 - gz0 + 1)
    }

    /// Fast hazard-cost refresh across the existing spans (no geometry re-sampling, `< 0.1 ms`!).
    /// Also cleanly resets stale hazard costs back to `1.0` when all chemistry grids are cleared.
    pub fn refresh_chemistry_costs(&mut self, world: &GameplayCollisionWorld) {
        if self.runtime.width == 0 || self.runtime.depth == 0 {
            return;
        }
        let w = self.runtime.width;
        let d = self.runtime.depth;
        let weight = self.hazard_cost_weight;
        let mut changed = false;
        for gz in 0..d {
            for gx in 0..w {
                let [wx, wz] = self.runtime.cell_center_xz(gx, gz);
                let hazard = world.sample_chem_hazard(wx, wz).hazard_score;
                let cost = 1.0 + hazard * weight;
                let cell = &mut self.runtime.cells[gz * w + gx];
                for sp in &mut cell.spans {
                    let cleared_to_clean =
                        (cost - 1.0).abs() < 1e-3 && (sp.hazard_cost - 1.0).abs() > 1e-3;
                    if cleared_to_clean || (sp.hazard_cost - cost).abs() > 0.25 {
                        sp.hazard_cost = cost;
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.runtime.generation = self.runtime.generation.saturating_add(1);
        }
    }

    fn rebuild_cell_range(
        &mut self,
        world: &GameplayCollisionWorld,
        gx0: usize,
        gx1: usize,
        gz0: usize,
        gz1: usize,
    ) {
        let slope_cos = self.max_slope_deg.to_radians().cos();
        let r = self.agent_radius;
        let h = self.agent_height;
        let weight = self.hazard_cost_weight;
        let w = self.runtime.width;

        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                let [wx, wz] = self.runtime.cell_center_xz(gx, gz);
                let surfaces =
                    world.sample_walkable_surfaces_at_xz(wx, wz, r, h, slope_cos, None);
                let hazard = world.sample_chem_hazard(wx, wz).hazard_score;
                let cost = 1.0 + hazard * weight;
                let cell = &mut self.runtime.cells[gz * w + gx];
                let old_walkable = cell.spans.iter().filter(|s| s.walkable).count();
                cell.spans.clear();
                for s in surfaces.into_iter().take(MAX_SPANS_PER_CELL) {
                    cell.spans.push(NavSpan {
                        y: s.y,
                        clearance: s.clearance,
                        walkable: true,
                        hazard_cost: cost,
                    });
                }
                let new_walkable = cell.spans.len();
                self.runtime.walkable_span_count = self
                    .runtime
                    .walkable_span_count
                    .saturating_sub(old_walkable)
                    .saturating_add(new_walkable);
            }
        }
    }

    /// Run 2.5D layered A* + Off-Mesh Links + Line-of-Sight string-pulling from `start` to `goal`.
    pub fn find_path(
        &self,
        world: &GameplayCollisionWorld,
        start: Vec3,
        goal: Vec3,
        avoid_hazards: bool,
    ) -> NavPathResult {
        if !self.enabled || self.runtime.width == 0 || self.runtime.depth == 0 {
            return NavPathResult::unreachable();
        }
        if !start.is_finite() || !goal.is_finite() {
            return NavPathResult::unreachable();
        }
        let Some(start_node) = self.runtime.find_nearest_span(start, 6) else {
            return NavPathResult::unreachable();
        };
        let Some(goal_node) = self.runtime.find_nearest_span(goal, 6) else {
            return NavPathResult::unreachable();
        };

        if start_node == goal_node {
            let [cx, cz] = self.runtime.cell_center_xz(start_node.0, start_node.1);
            let sy = self.runtime.cells[start_node.1 * self.runtime.width + start_node.0].spans
                [start_node.2]
                .y;
            let snapped = if (cx - goal.x).hypot(cz - goal.z) <= self.runtime.cell_size * 0.85 {
                [goal.x, sy, goal.z]
            } else {
                [cx, sy, cz]
            };
            return NavPathResult {
                found: true,
                waypoints: vec![snapped],
                total_cost: start.distance(Vec3::from(snapped)),
                expanded_nodes: 1,
            };
        }

        // Resolve Off-Mesh Links onto grid nodes for O(1) lookup during A* expansion
        let mut link_edges: HashMap<(usize, usize, usize), Vec<((usize, usize, usize), f32)>> =
            HashMap::new();
        for link in &self.off_mesh_links {
            let ls = Vec3::from(link.start);
            let le = Vec3::from(link.end);
            if !ls.is_finite() || !le.is_finite() {
                continue;
            }
            if let (Some(a), Some(b)) = (
                self.runtime.find_nearest_span(ls, 3),
                self.runtime.find_nearest_span(le, 3),
            ) {
                if a != b {
                    let dist = ls.distance(le).max(0.1) * safe_f32(link.cost_mult, 1.0).clamp(0.2, 20.0);
                    link_edges.entry(a).or_default().push((b, dist));
                    if link.bidirectional {
                        link_edges.entry(b).or_default().push((a, dist));
                    }
                }
            }
        }

        let goal_pos = {
            let [gx, gz] = self.runtime.cell_center_xz(goal_node.0, goal_node.1);
            let gy = self.runtime.cells[goal_node.1 * self.runtime.width + goal_node.0].spans
                [goal_node.2]
                .y;
            Vec3::new(gx, gy, gz)
        };
        let heuristic = |n: (usize, usize, usize)| -> f32 {
            let [wx, wz] = self.runtime.cell_center_xz(n.0, n.1);
            let wy = self.runtime.cells[n.1 * self.runtime.width + n.0].spans[n.2].y;
            Vec3::new(wx, wy, wz).distance(goal_pos)
        };

        let mut open = BinaryHeap::new();
        let mut g_score: HashMap<(usize, usize, usize), f32> = HashMap::new();
        let mut came_from: HashMap<(usize, usize, usize), (usize, usize, usize)> = HashMap::new();

        g_score.insert(start_node, 0.0);
        open.push(AStarEntry {
            node: start_node,
            f: heuristic(start_node),
            g: 0.0,
        });

        const DIRS: [(i32, i32, f32); 8] = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, std::f32::consts::SQRT_2),
            (1, -1, std::f32::consts::SQRT_2),
            (-1, 1, std::f32::consts::SQRT_2),
            (-1, -1, std::f32::consts::SQRT_2),
        ];

        let mut expanded = 0usize;
        let mut found = false;

        while let Some(cur) = open.pop() {
            if cur.node == goal_node {
                found = true;
                break;
            }
            if let Some(&best_g) = g_score.get(&cur.node) {
                if cur.g > best_g + 1e-4 {
                    continue;
                }
            }
            expanded += 1;
            if expanded >= MAX_ASTAR_NODES {
                break;
            }

            let (cx, cz, csi) = cur.node;
            let cur_y = self.runtime.cells[cz * self.runtime.width + cx].spans[csi].y;

            // 8-neighbor layered grid edges
            for (dx, dz, dir_len) in DIRS {
                let nx = cx as i32 + dx;
                let nz = cz as i32 + dz;
                if nx < 0
                    || nz < 0
                    || nx >= self.runtime.width as i32
                    || nz >= self.runtime.depth as i32
                {
                    continue;
                }
                let (nxu, nzu) = (nx as usize, nz as usize);
                let ncell = &self.runtime.cells[nzu * self.runtime.width + nxu];
                for (nsi, nsp) in ncell.spans.iter().enumerate() {
                    if !nsp.walkable {
                        continue;
                    }
                    let dy = nsp.y - cur_y;
                    if dy > self.max_step_height || dy < -self.max_drop_height {
                        continue;
                    }
                    // Prevent diagonal corner-cutting against BOTH source `cur_y` and destination `nsp.y`!
                    if dx != 0 && dz != 0 {
                        let c1 = &self.runtime.cells[cz * self.runtime.width + nxu];
                        let c2 = &self.runtime.cells[nzu * self.runtime.width + cx];
                        let span_ok = |s: &NavSpan| {
                            s.walkable
                                && (s.y - cur_y) <= self.max_step_height
                                && (cur_y - s.y) <= self.max_drop_height
                                && (nsp.y - s.y) <= self.max_step_height
                                && (s.y - nsp.y) <= self.max_drop_height
                        };
                        if !c1.spans.iter().any(span_ok) || !c2.spans.iter().any(span_ok) {
                            continue;
                        }
                    }
                    let step_dist = (dir_len * self.runtime.cell_size).hypot(dy);
                    let cost_mult = if avoid_hazards { nsp.hazard_cost } else { 1.0 };
                    let tent_g = cur.g + step_dist * cost_mult;
                    let nnode = (nxu, nzu, nsi);
                    if tent_g < g_score.get(&nnode).copied().unwrap_or(f32::INFINITY) {
                        g_score.insert(nnode, tent_g);
                        came_from.insert(nnode, cur.node);
                        open.push(AStarEntry {
                            node: nnode,
                            f: tent_g + heuristic(nnode),
                            g: tent_g,
                        });
                    }
                }
            }

            // Explicit Off-Mesh Links
            if let Some(edges) = link_edges.get(&cur.node) {
                for &(nnode, edge_cost) in edges {
                    let tent_g = cur.g + edge_cost;
                    if tent_g < g_score.get(&nnode).copied().unwrap_or(f32::INFINITY) {
                        g_score.insert(nnode, tent_g);
                        came_from.insert(nnode, cur.node);
                        open.push(AStarEntry {
                            node: nnode,
                            f: tent_g + heuristic(nnode),
                            g: tent_g,
                        });
                    }
                }
            }
        }

        if !found {
            return NavPathResult {
                found: false,
                waypoints: Vec::new(),
                total_cost: 0.0,
                expanded_nodes: expanded,
            };
        }

        // Reconstruct raw grid polyline
        let mut raw_nodes = vec![goal_node];
        let mut cur = goal_node;
        while let Some(&prev) = came_from.get(&cur) {
            raw_nodes.push(prev);
            cur = prev;
            if raw_nodes.len() > MAX_ASTAR_NODES {
                break;
            }
        }
        raw_nodes.reverse();

        let mut raw_pts: Vec<Vec3> = raw_nodes
            .iter()
            .map(|&(gx, gz, si)| {
                let [wx, wz] = self.runtime.cell_center_xz(gx, gz);
                let wy = self.runtime.cells[gz * self.runtime.width + gx].spans[si].y;
                Vec3::new(wx, wy, wz)
            })
            .collect();

        // Keep exact start/goal XZ if close to snapped cell center
        if let Some(last) = raw_pts.last_mut() {
            if (last.x - goal.x).hypot(last.z - goal.z) <= self.runtime.cell_size * 0.85 {
                last.x = goal.x;
                last.z = goal.z;
            }
        }

        // 2.5D Line-of-Sight String Pulling (eliminates zig-zag grid stepping while respecting hazards!)
        let smoothed = self.smooth_path(world, &raw_pts, avoid_hazards);
        let total_cost = g_score.get(&goal_node).copied().unwrap_or(0.0);
        NavPathResult {
            found: true,
            waypoints: smoothed.into_iter().map(|p| p.to_array()).collect(),
            total_cost,
            expanded_nodes: expanded,
        }
    }

    fn smooth_path(
        &self,
        world: &GameplayCollisionWorld,
        raw: &[Vec3],
        avoid_hazards: bool,
    ) -> Vec<Vec3> {
        if raw.len() <= 2 {
            return raw.to_vec();
        }
        let mut out = vec![raw[0]];
        let mut anchor = 0usize;
        while anchor + 1 < raw.len() {
            let mut farthest = anchor + 1;
            // Scan ahead greedily (bounded window keeps O(N) performance)
            let max_look = (anchor + 14).min(raw.len() - 1);
            for probe in (anchor + 2..=max_look).rev() {
                if self.segment_clear_for_smoothing(world, raw[anchor], raw[probe], avoid_hazards) {
                    farthest = probe;
                    break;
                }
            }
            out.push(raw[farthest]);
            anchor = farthest;
        }
        out
    }

    fn segment_clear_for_smoothing(
        &self,
        world: &GameplayCollisionWorld,
        a: Vec3,
        b: Vec3,
        avoid_hazards: bool,
    ) -> bool {
        let has_world_colliders = !world.terrains.is_empty()
            || !world.sdf_groups.is_empty()
            || !world.voxels.is_empty();
        if has_world_colliders {
            let slope_cos = self.max_slope_deg.to_radians().cos();
            if !world.line_of_sight_25d(
                a,
                b,
                self.agent_radius,
                self.agent_height,
                self.max_step_height,
                self.max_drop_height,
                slope_cos,
                None,
            ) {
                return false;
            }
            if avoid_hazards && !world.chem_grids.is_empty() {
                let dist = (b.x - a.x).hypot(b.z - a.z);
                let steps = ((dist / (self.runtime.cell_size * 0.65)).ceil() as usize).clamp(2, 32);
                for i in 1..steps {
                    let t = i as f32 / steps as f32;
                    let wx = a.x + (b.x - a.x) * t;
                    let wz = a.z + (b.z - a.z) * t;
                    if world.sample_chem_hazard(wx, wz).hazard_score > 0.35 {
                        return false;
                    }
                }
            }
            return true;
        }

        // Baked-grid 2.5D LOS fallback (used when querying paths from Luau without rebuilding colliders):
        // walks baked NavGrid spans directly along `a -> b`, enforcing step/drop continuity and hazard costs!
        let dist = (b.x - a.x).hypot(b.z - a.z);
        if dist < 1e-3 {
            return (b.y - a.y).abs() <= self.max_step_height.max(self.max_drop_height);
        }
        let step_len = (self.runtime.cell_size * 0.45).clamp(0.08, 0.35);
        let raw_steps = (dist / step_len).ceil() as usize;
        if raw_steps > 128 {
            return false;
        }
        let steps = raw_steps.max(2);
        let hazard_limit = 1.0 + 0.35 * self.hazard_cost_weight;
        let mut cur_y = a.y;
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let wx = a.x + (b.x - a.x) * t;
            let wz = a.z + (b.z - a.z) * t;
            let Some((gx, gz)) = self.runtime.world_to_cell(wx, wz) else {
                return false;
            };
            let cell = &self.runtime.cells[gz * self.runtime.width + gx];
            let best_span = cell
                .spans
                .iter()
                .filter(|sp| {
                    let dy = sp.y - cur_y;
                    dy <= self.max_step_height + 0.05 && -dy <= self.max_drop_height + 0.05
                })
                .min_by(|sa, sb| (sa.y - cur_y).abs().total_cmp(&(sb.y - cur_y).abs()));
            let Some(sp) = best_span else {
                return false;
            };
            if avoid_hazards && sp.hazard_cost > hazard_limit {
                return false;
            }
            cur_y = sp.y;
        }
        (cur_y - b.y).abs() <= self.max_step_height + 0.20
    }
}

#[derive(Copy, Clone, Debug)]
struct AStarEntry {
    node: (usize, usize, usize),
    f: f32,
    g: f32,
}

impl PartialEq for AStarEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits()
            && self.g.to_bits() == other.g.to_bits()
            && self.node == other.node
    }
}
impl Eq for AStarEntry {}

impl PartialOrd for AStarEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AStarEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by f-score, then g-score, then deterministic node tie-breaker (strictly consistent with Eq!)
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| other.g.total_cmp(&self.g))
            .then_with(|| other.node.cmp(&self.node))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct NavPathResult {
    pub found: bool,
    pub waypoints: Vec<[f32; 3]>,
    pub total_cost: f32,
    pub expanded_nodes: usize,
}

impl NavPathResult {
    pub fn unreachable() -> Self {
        Self::default()
    }
}

// ─────────────────────────── ECS #30: NavAgentComp ───────────────────────────

/// High-level autonomous navigation objective (externally-tagged enum for RON 0.8 + JSON).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum NavGoal {
    #[default]
    Idle,
    Point {
        pos: [f32; 3],
    },
    FollowEntity {
        target_entity: u64,
        #[serde(default = "default_stopping_dist")]
        repath_distance: f32,
    },
    Patrol {
        waypoints: Vec<[f32; 3]>,
        #[serde(default = "default_true")]
        loop_patrol: bool,
        #[serde(default)]
        wait_seconds: f32,
    },
    /// Smooth arc-length spline path following referencing an entity with `SplineComp`.
    FollowSpline {
        spline_entity: u64,
        #[serde(default = "default_true")]
        loop_spline: bool,
        #[serde(default = "default_lookahead")]
        lookahead_dist: f32,
    },
}

fn default_lookahead() -> f32 {
    1.2
}

impl NavGoal {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Point { .. } => "Point",
            Self::FollowEntity { .. } => "FollowEntity",
            Self::Patrol { .. } => "Patrol",
            Self::FollowSpline { .. } => "FollowSpline",
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NavPathStatus {
    #[default]
    Idle,
    Moving,
    Arrived,
    Unreachable,
}

/// Transient Play-mode state for `NavAgentComp`.
#[derive(Clone, Debug, Default)]
pub struct NavAgentRuntime {
    pub current_path: Vec<[f32; 3]>,
    pub waypoint_idx: usize,
    pub status: NavPathStatus,
    pub desired_velocity_xz: [f32; 2],
    pub repath_timer: f32,
    pub last_grid_generation: u64,
    pub last_goal_pos: Option<[f32; 3]>,
    pub patrol_index: usize,
    pub patrol_wait_timer: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct NavAgentInspectSnapshot {
    pub status: NavPathStatus,
    pub remaining_waypoints: usize,
    pub desired_velocity_xz: [f32; 2],
    pub patrol_index: usize,
    pub current_path: Vec<[f32; 3]>,
}

/// ECS Component #30: Autonomous Pathfinding Agent with RVO-inspired local avoidance.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct NavAgentComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_agent_speed")]
    pub speed: f32,
    #[serde(default = "default_stopping_dist")]
    pub stopping_distance: f32,
    #[serde(default = "default_repath_interval")]
    pub repath_interval: f32,
    #[serde(default = "default_avoid_radius")]
    pub avoidance_radius: f32,
    #[serde(default = "default_avoid_strength")]
    pub avoidance_strength: f32,
    #[serde(default = "default_true")]
    pub avoid_hazards: bool,
    #[serde(default)]
    pub goal: NavGoal,
    #[serde(skip)]
    pub runtime: NavAgentRuntime,
}

impl Default for NavAgentComp {
    fn default() -> Self {
        Self {
            enabled: true,
            speed: default_agent_speed(),
            stopping_distance: default_stopping_dist(),
            repath_interval: default_repath_interval(),
            avoidance_radius: default_avoid_radius(),
            avoidance_strength: default_avoid_strength(),
            avoid_hazards: true,
            goal: NavGoal::Idle,
            runtime: NavAgentRuntime::default(),
        }
    }
}

impl NavAgentComp {
    pub fn sanitize(&mut self) {
        self.speed = safe_f32(self.speed, default_agent_speed()).clamp(0.0, 40.0);
        self.stopping_distance =
            safe_f32(self.stopping_distance, default_stopping_dist()).clamp(0.08, 10.0);
        self.repath_interval =
            safe_f32(self.repath_interval, default_repath_interval()).clamp(0.05, 10.0);
        self.avoidance_radius =
            safe_f32(self.avoidance_radius, default_avoid_radius()).clamp(0.0, 6.0);
        self.avoidance_strength =
            safe_f32(self.avoidance_strength, default_avoid_strength()).clamp(0.0, 10.0);
        match &mut self.goal {
            NavGoal::Idle => {}
            NavGoal::Point { pos } => {
                for c in pos.iter_mut() {
                    *c = safe_f32(*c, 0.0).clamp(-10_000.0, 10_000.0);
                }
            }
            NavGoal::FollowEntity { repath_distance, .. } => {
                *repath_distance = safe_f32(*repath_distance, default_stopping_dist()).clamp(0.08, 25.0);
            }
            NavGoal::Patrol {
                waypoints,
                wait_seconds,
                ..
            } => {
                *wait_seconds = safe_f32(*wait_seconds, 0.0).clamp(0.0, 300.0);
                waypoints.retain(|w| w.iter().all(|v| v.is_finite()));
            }
            NavGoal::FollowSpline { lookahead_dist, .. } => {
                *lookahead_dist = safe_f32(*lookahead_dist, default_lookahead()).clamp(0.2, 20.0);
            }
        }
    }

    pub fn reset_runtime(&mut self) {
        self.runtime = NavAgentRuntime::default();
    }

    pub fn set_goal(&mut self, goal: NavGoal) {
        self.goal = goal;
        self.runtime.repath_timer = 0.0;
        self.runtime.last_goal_pos = None;
        self.runtime.current_path.clear();
        self.runtime.waypoint_idx = 0;
        self.runtime.patrol_wait_timer = 0.0;
    }

    pub fn stop(&mut self) {
        self.goal = NavGoal::Idle;
        self.runtime.current_path.clear();
        self.runtime.waypoint_idx = 0;
        self.runtime.desired_velocity_xz = [0.0; 2];
        self.runtime.status = NavPathStatus::Idle;
    }

    pub fn inspect_snapshot(&self) -> NavAgentInspectSnapshot {
        let remaining = self
            .runtime
            .current_path
            .len()
            .saturating_sub(self.runtime.waypoint_idx);
        NavAgentInspectSnapshot {
            status: self.runtime.status,
            remaining_waypoints: remaining,
            desired_velocity_xz: self.runtime.desired_velocity_xz,
            patrol_index: self.runtime.patrol_index,
            current_path: self.runtime.current_path.clone(),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct NavPeer {
    pub entity_id: u64,
    pub pos: [f32; 3],
    pub vel_xz: [f32; 2],
    pub radius: f32,
}

#[inline]
fn pack_peer_cell(cx: i32, cz: i32) -> i64 {
    ((cx as i64) << 32) | (cz as u32 as i64)
}

/// Cache-friendly flat-sorted XZ spatial grid for sub-linear RVO crowd avoidance when `peers.len() > 16`.
#[derive(Clone, Debug, Default)]
pub struct NavPeerSpatialGrid {
    inv_cell_size: f32,
    max_peer_radius: f32,
    /// Sorted `(packed_cell_key, peer_index)` pairs (zero per-bucket `Vec` allocations).
    entries: Vec<(i64, usize)>,
}

impl NavPeerSpatialGrid {
    pub const BROADPHASE_THRESHOLD: usize = 16;

    /// Build a reusable broadphase grid for `peers` once per tick before stepping all `NavAgentComp`s.
    pub fn build(peers: &[NavPeer], cell_size: f32) -> Self {
        if peers.len() <= Self::BROADPHASE_THRESHOLD {
            return Self::default();
        }
        let cs = safe_f32(cell_size, 2.0).clamp(0.5, 16.0);
        let inv = 1.0 / cs;
        let mut max_r = 0.0f32;
        let mut entries = Vec::with_capacity(peers.len());
        for (idx, p) in peers.iter().enumerate() {
            if !p.pos.iter().all(|v| v.is_finite())
                || !p.vel_xz.iter().all(|v| v.is_finite())
                || !p.radius.is_finite()
            {
                continue;
            }
            let r = p.radius.clamp(0.0, 6.0);
            if r > max_r {
                max_r = r;
            }
            let cx = (p.pos[0] * inv).floor() as i32;
            let cz = (p.pos[2] * inv).floor() as i32;
            entries.push((pack_peer_cell(cx, cz), idx));
        }
        entries.sort_unstable_by_key(|&(k, _)| k);
        Self {
            inv_cell_size: inv,
            max_peer_radius: max_r,
            entries,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !self.entries.is_empty() && self.inv_cell_size > 0.0
    }

    /// Visit all candidate peers whose grid cell lies within `agent_radius + max_peer_radius` of `(x, z)`.
    pub fn for_each_nearby(
        &self,
        peers: &[NavPeer],
        x: f32,
        z: f32,
        agent_radius: f32,
        mut f: impl FnMut(&NavPeer),
    ) {
        if !self.is_active() || peers.len() <= Self::BROADPHASE_THRESHOLD {
            for p in peers {
                f(p);
            }
            return;
        }
        let search_r = (agent_radius + self.max_peer_radius).max(0.25);
        let inv = self.inv_cell_size;
        let cx0 = ((x - search_r) * inv).floor() as i32;
        let cx1 = ((x + search_r) * inv).floor() as i32;
        let cz0 = ((z - search_r) * inv).floor() as i32;
        let cz1 = ((z + search_r) * inv).floor() as i32;
        // Guard against extreme radius spans by falling back to direct scan
        let span = (cx1 as i64 - cx0 as i64 + 1) * (cz1 as i64 - cz0 as i64 + 1);
        if span > 64 {
            for p in peers {
                f(p);
            }
            return;
        }
        for cx in cx0..=cx1 {
            for cz in cz0..=cz1 {
                let key = pack_peer_cell(cx, cz);
                let mut i = self.entries.partition_point(|&(k, _)| k < key);
                while i < self.entries.len() && self.entries[i].0 == key {
                    let idx = self.entries[i].1;
                    if let Some(peer) = peers.get(idx) {
                        f(peer);
                    }
                    i += 1;
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct NavAgentStepOutput {
    /// Normalized wish move direction `[-1, 1]^2` for feeding directly into `CharacterControllerComp`.
    pub wish_move_xz: [f32; 2],
    /// World-space desired velocity XZ (m/s) including local crowd avoidance.
    pub desired_velocity_xz: [f32; 2],
    pub status: NavPathStatus,
    pub repathed: bool,
}

/// Advance one `NavAgentComp` by `dt` seconds against a baked `NavGridComp`, using an optional
/// prebuilt `NavPeerSpatialGrid` for O(1) expected-time RVO peer queries in large crowds (`peers.len() > 16`).
#[allow(clippy::too_many_arguments)]
pub fn step_nav_agent_with_peer_grid(
    agent_id: u64,
    comp: &mut NavAgentComp,
    agent_pos: [f32; 3],
    grid: &NavGridComp,
    world: &GameplayCollisionWorld,
    follow_target_pos: Option<[f32; 3]>,
    peers: &[NavPeer],
    peer_grid: Option<&NavPeerSpatialGrid>,
    dt: f32,
) -> NavAgentStepOutput {
    step_nav_agent_inner(
        agent_id,
        comp,
        agent_pos,
        grid,
        world,
        follow_target_pos,
        peers,
        peer_grid,
        dt,
    )
}

/// Advance one `NavAgentComp` by `dt` seconds against a baked `NavGridComp`, updating its path,
/// patrol progress, and RVO-inspired local avoidance steering velocity.
#[allow(clippy::too_many_arguments)]
pub fn step_nav_agent(
    agent_id: u64,
    comp: &mut NavAgentComp,
    agent_pos: [f32; 3],
    grid: &NavGridComp,
    world: &GameplayCollisionWorld,
    follow_target_pos: Option<[f32; 3]>,
    peers: &[NavPeer],
    dt: f32,
) -> NavAgentStepOutput {
    step_nav_agent_inner(
        agent_id,
        comp,
        agent_pos,
        grid,
        world,
        follow_target_pos,
        peers,
        None,
        dt,
    )
}

#[allow(clippy::too_many_arguments)]
fn step_nav_agent_inner(
    agent_id: u64,
    comp: &mut NavAgentComp,
    agent_pos: [f32; 3],
    grid: &NavGridComp,
    world: &GameplayCollisionWorld,
    follow_target_pos: Option<[f32; 3]>,
    peers: &[NavPeer],
    peer_grid: Option<&NavPeerSpatialGrid>,
    dt: f32,
) -> NavAgentStepOutput {
    comp.sanitize();
    let dt = if dt.is_finite() && dt > 0.0 {
        dt.clamp(1e-4, 0.1)
    } else {
        1.0 / 60.0
    };
    let pos = Vec3::new(
        safe_f32(agent_pos[0], 0.0),
        safe_f32(agent_pos[1], 0.0),
        safe_f32(agent_pos[2], 0.0),
    );

    if !comp.enabled || !grid.enabled {
        comp.runtime.desired_velocity_xz = [0.0; 2];
        comp.runtime.status = NavPathStatus::Idle;
        return NavAgentStepOutput {
            wish_move_xz: [0.0; 2],
            desired_velocity_xz: [0.0; 2],
            status: NavPathStatus::Idle,
            repathed: false,
        };
    }

    // Resolve active target coordinate from `NavGoal`
    let target_opt: Option<Vec3> = match &comp.goal {
        NavGoal::Idle => None,
        NavGoal::Point { pos: tp } => Some(Vec3::from(*tp)),
        NavGoal::FollowEntity { .. } | NavGoal::FollowSpline { .. } => {
            follow_target_pos.map(Vec3::from)
        }
        NavGoal::Patrol {
            waypoints,
            loop_patrol,
            wait_seconds,
        } => {
            if waypoints.is_empty() {
                None
            } else {
                if comp.runtime.patrol_index >= waypoints.len() {
                    comp.runtime.patrol_index = 0;
                }
                let wp = Vec3::from(waypoints[comp.runtime.patrol_index]);
                let dist_xz = (wp.x - pos.x).hypot(wp.z - pos.z);
                if dist_xz <= comp.stopping_distance && (wp.y - pos.y).abs() <= 1.25 {
                    if comp.runtime.patrol_wait_timer < *wait_seconds {
                        comp.runtime.patrol_wait_timer += dt;
                        comp.runtime.desired_velocity_xz = [0.0; 2];
                        comp.runtime.status = NavPathStatus::Arrived;
                        return NavAgentStepOutput {
                            wish_move_xz: [0.0; 2],
                            desired_velocity_xz: [0.0; 2],
                            status: NavPathStatus::Arrived,
                            repathed: false,
                        };
                    }
                    comp.runtime.patrol_wait_timer = 0.0;
                    if comp.runtime.patrol_index + 1 < waypoints.len() {
                        comp.runtime.patrol_index += 1;
                        comp.runtime.current_path.clear();
                        comp.runtime.last_goal_pos = None;
                    } else if *loop_patrol {
                        comp.runtime.patrol_index = 0;
                        comp.runtime.current_path.clear();
                        comp.runtime.last_goal_pos = None;
                    }
                }
                Some(Vec3::from(waypoints[comp.runtime.patrol_index]))
            }
        }
    };

    let Some(target) = target_opt else {
        comp.runtime.desired_velocity_xz = [0.0; 2];
        comp.runtime.status = NavPathStatus::Idle;
        return NavAgentStepOutput {
            wish_move_xz: [0.0; 2],
            desired_velocity_xz: [0.0; 2],
            status: NavPathStatus::Idle,
            repathed: false,
        };
    };

    if !target.is_finite() {
        comp.runtime.desired_velocity_xz = [0.0; 2];
        comp.runtime.status = NavPathStatus::Unreachable;
        return NavAgentStepOutput {
            wish_move_xz: [0.0; 2],
            desired_velocity_xz: [0.0; 2],
            status: NavPathStatus::Unreachable,
            repathed: false,
        };
    }

    // Check arrival against final target
    let goal_dist_xz = (target.x - pos.x).hypot(target.z - pos.z);
    if goal_dist_xz <= comp.stopping_distance && (target.y - pos.y).abs() <= 1.25 {
        comp.runtime.desired_velocity_xz = [0.0; 2];
        comp.runtime.status = NavPathStatus::Arrived;
        return NavAgentStepOutput {
            wish_move_xz: [0.0; 2],
            desired_velocity_xz: [0.0; 2],
            status: NavPathStatus::Arrived,
            repathed: false,
        };
    }

    // Decide if repathing is needed (map generation bumped, goal shifted, empty path, or timer elapsed)
    comp.runtime.repath_timer = (comp.runtime.repath_timer - dt).max(0.0);
    let grid_changed = comp.runtime.last_grid_generation != grid.runtime.generation;
    let goal_moved = comp
        .runtime
        .last_goal_pos
        .map(|prev| {
            let thresh = match &comp.goal {
                NavGoal::FollowEntity { repath_distance, .. } => {
                    safe_f32(*repath_distance, 0.35).max(0.15)
                }
                _ => 0.25,
            };
            Vec3::from(prev).distance(target) > thresh
        })
        .unwrap_or(true);
    let needs_repath = grid_changed
        || (goal_moved && comp.runtime.repath_timer <= 0.0)
        || (comp.runtime.current_path.is_empty() && comp.runtime.repath_timer <= 0.0);

    let mut repathed = false;
    if needs_repath {
        let res = grid.find_path(world, pos, target, comp.avoid_hazards);
        comp.runtime.last_grid_generation = grid.runtime.generation;
        comp.runtime.last_goal_pos = Some(target.to_array());
        comp.runtime.repath_timer = comp.repath_interval;
        repathed = true;
        if res.found && !res.waypoints.is_empty() {
            comp.runtime.current_path = res.waypoints;
            // Skip initial waypoint if we're already standing right on top of it
            comp.runtime.waypoint_idx = if comp.runtime.current_path.len() > 1 {
                let w0 = Vec3::from(comp.runtime.current_path[0]);
                if (w0.x - pos.x).hypot(w0.z - pos.z) <= comp.stopping_distance * 0.85 {
                    1
                } else {
                    0
                }
            } else {
                0
            };
            comp.runtime.status = NavPathStatus::Moving;
        } else {
            comp.runtime.current_path.clear();
            comp.runtime.waypoint_idx = 0;
            comp.runtime.desired_velocity_xz = [0.0; 2];
            comp.runtime.status = NavPathStatus::Unreachable;
            return NavAgentStepOutput {
                wish_move_xz: [0.0; 2],
                desired_velocity_xz: [0.0; 2],
                status: NavPathStatus::Unreachable,
                repathed,
            };
        }
    }

    // Advance waypoints as we reach them
    let wp_tol = (comp.stopping_distance * 0.9).clamp(0.18, 0.85);
    while comp.runtime.waypoint_idx + 1 < comp.runtime.current_path.len() {
        let wp = Vec3::from(comp.runtime.current_path[comp.runtime.waypoint_idx]);
        if (wp.x - pos.x).hypot(wp.z - pos.z) <= wp_tol {
            comp.runtime.waypoint_idx += 1;
        } else {
            break;
        }
    }

    let Some(&active_wp) = comp.runtime.current_path.get(comp.runtime.waypoint_idx) else {
        comp.runtime.desired_velocity_xz = [0.0; 2];
        comp.runtime.status = NavPathStatus::Arrived;
        return NavAgentStepOutput {
            wish_move_xz: [0.0; 2],
            desired_velocity_xz: [0.0; 2],
            status: NavPathStatus::Arrived,
            repathed,
        };
    };

    let to_wp = Vec2::new(active_wp[0] - pos.x, active_wp[2] - pos.z);
    let dist_wp = to_wp.length();
    if dist_wp <= 1e-4 {
        comp.runtime.desired_velocity_xz = [0.0; 2];
        comp.runtime.status = NavPathStatus::Arrived;
        return NavAgentStepOutput {
            wish_move_xz: [0.0; 2],
            desired_velocity_xz: [0.0; 2],
            status: NavPathStatus::Arrived,
            repathed,
        };
    }

    let dir = to_wp / dist_wp;
    // Smooth arrival slowdown near final waypoint
    let speed_factor = if comp.runtime.waypoint_idx + 1 == comp.runtime.current_path.len()
        && dist_wp < comp.stopping_distance * 2.0
    {
        (dist_wp / (comp.stopping_distance * 2.0)).clamp(0.25, 1.0)
    } else {
        1.0
    };
    let mut desired_vel = dir * (comp.speed * speed_factor);

    // Lightweight RVO-inspired local crowd separation + lateral sidestep
    // Uses squared-distance fast rejection + optional `NavPeerSpatialGrid` broadphase when `peers.len() > 16`.
    if comp.avoidance_radius > 0.05 && comp.avoidance_strength > 0.01 && !peers.is_empty() {
        let mut avoid = Vec2::ZERO;
        let avoid_strength_speed = comp.avoidance_strength * comp.speed;
        let mut accumulate_peer = |peer: &NavPeer| {
            if peer.entity_id == agent_id {
                return;
            }
            if !peer.pos.iter().all(|v| v.is_finite())
                || !peer.vel_xz.iter().all(|v| v.is_finite())
                || !peer.radius.is_finite()
            {
                return;
            }
            if (peer.pos[1] - pos.y).abs() > 1.8 {
                return;
            }
            let peer_r = peer.radius.clamp(0.0, 6.0);
            let combined_r = (comp.avoidance_radius + peer_r).max(0.25);
            let dx = pos.x - peer.pos[0];
            if dx.abs() >= combined_r {
                return;
            }
            let dz = pos.z - peer.pos[2];
            if dz.abs() >= combined_r {
                return;
            }
            let d2 = dx * dx + dz * dz;
            if d2 >= combined_r * combined_r {
                return;
            }
            let d = d2.sqrt();
            let diff = Vec2::new(dx, dz);
            let weight = ((combined_r - d) / combined_r).clamp(0.0, 1.0);
            let push = if d > 1e-4 {
                diff / d
            } else {
                // Deterministic separation vector when two agents spawn at identical XZ!
                let angle = ((agent_id.wrapping_mul(2654435761) ^ peer.entity_id) & 1023) as f32
                    / 1024.0
                    * std::f32::consts::TAU;
                let sign = if agent_id < peer.entity_id { 1.0 } else { -1.0 };
                Vec2::new(angle.cos() * sign, angle.sin() * sign)
            };
            // Add slight right-hand lateral bias to break head-on symmetry cleanly
            let right = Vec2::new(-push.y, push.x);
            let rel_v = desired_vel - Vec2::from(peer.vel_xz);
            let approaching = rel_v.dot(-push) > 0.0;
            let lateral = if approaching { right * 0.45 } else { Vec2::ZERO };
            avoid += (push + lateral) * (weight * avoid_strength_speed);
        };

        if let Some(pg) = peer_grid {
            pg.for_each_nearby(peers, pos.x, pos.z, comp.avoidance_radius, accumulate_peer);
        } else {
            for peer in peers {
                accumulate_peer(peer);
            }
        }
        if avoid.length_squared() > 1e-6 {
            let mut candidate = desired_vel + avoid;
            let max_s = comp.speed.max(1e-3);
            if candidate.length() > max_s {
                candidate = candidate.normalize() * max_s;
            }
            // Guard against RVO crowd separation shoving an agent off a bridge or cliff drop-off!
            let safe_candidate = if grid.runtime.width > 0 && grid.runtime.depth > 0 {
                let probe_dir = candidate.normalize_or_zero();
                let probe_dist = (grid.runtime.cell_size * 1.1).max(0.35);
                let px = pos.x + probe_dir.x * probe_dist;
                let pz = pos.z + probe_dir.y * probe_dist;
                grid.runtime
                    .world_to_cell(px, pz)
                    .map(|(gx, gz)| {
                        grid.runtime.cells[gz * grid.runtime.width + gx]
                            .spans
                            .iter()
                            .any(|sp| {
                                let dy = sp.y - pos.y;
                                dy <= grid.max_step_height + 0.15
                                    && -dy <= grid.max_drop_height + 0.15
                            })
                    })
                    .unwrap_or(false)
            } else {
                true
            };
            if safe_candidate {
                desired_vel = candidate;
            }
        }
    }

    let wish = if comp.speed > 1e-4 {
        let w = desired_vel / comp.speed;
        if w.length_squared() > 1.0 {
            w.normalize()
        } else {
            w
        }
    } else {
        Vec2::ZERO
    };

    comp.runtime.desired_velocity_xz = desired_vel.to_array();
    comp.runtime.status = NavPathStatus::Moving;

    NavAgentStepOutput {
        wish_move_xz: wish.to_array(),
        desired_velocity_xz: desired_vel.to_array(),
        status: NavPathStatus::Moving,
        repathed,
    }
}
