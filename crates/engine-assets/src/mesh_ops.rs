//! Surface Nets watertight isosurface reconstruction (SDF / CSG / Voxel / 3DGS -> GLB/OBJ/STL)
//! and pure-Rust mesh topology operations (`check_topology_health`, `weld_vertices`,
//! `bevel_hard_edges`, `plane_slice_and_cap`) inspired by Ink Studio's `mesh-topology` pipeline.

use crate::codecs::mesh_to_splats::{ExportedMeshBuffers, srgb_u8_to_linear};
use engine_splat::interval::CompiledCsgScene;
use engine_splat::scene_script::SceneScript;
use engine_splat::sdf::{CsgOp, bounds_with_modifiers};
use engine_splat::types::{SplatGpu, compute_bounds, unpack_normal_anim, unpack_rgb_ramp};
use glam::{Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for Surface Nets watertight isosurface extraction.
#[derive(Copy, Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SurfaceNetsConfig {
    /// Grid cell spacing in world units (default `0.08`).
    pub resolution: f32,
    /// Safety cap on per-axis grid dimension (default `128`).
    pub max_grid_dim: u32,
    /// Newton projection steps pushing dual cell vertices onto the exact zero-isosurface (default `2`).
    pub newton_iters: u8,
    /// Compute area-weighted smooth vertex normals (default `true`).
    pub smooth_normals: bool,
}

impl Default for SurfaceNetsConfig {
    fn default() -> Self {
        Self {
            resolution: 0.08,
            max_grid_dim: 128,
            newton_iters: 2,
            smooth_normals: true,
        }
    }
}

/// Topological integrity diagnostic report for an exported or processed triangle mesh.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct MeshTopologyReport {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub degenerate_triangles: usize,
    pub euler_characteristic: i64,
    pub is_watertight: bool,
}

/// 12 cube edges as `(corner_a, corner_b)` using bit encoding `x | (y << 1) | (z << 2)`.
const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1), (2, 3), (4, 5), (6, 7), // X edges
    (0, 2), (1, 3), (4, 6), (5, 7), // Y edges
    (0, 4), (1, 5), (2, 6), (3, 7), // Z edges
];

const CORNER_OFFSETS: [[f32; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

/// Extract a watertight Surface Nets triangle mesh from any signed distance function `eval_sdf`
/// and linear vertex color function `eval_color` over `[bmin, bmax]`.
pub fn extract_surface_nets_from_sdf<F, C>(
    bmin: Vec3,
    bmax: Vec3,
    config: SurfaceNetsConfig,
    eval_sdf: F,
    eval_color: C,
) -> Result<ExportedMeshBuffers, String>
where
    F: Fn(Vec3) -> f32,
    C: Fn(Vec3) -> [f32; 4],
{
    let max_dim = config.max_grid_dim.clamp(8, 192) as usize;
    let extent = (bmax - bmin).max(Vec3::splat(0.05));
    let mut step = if config.resolution.is_finite() && config.resolution > 1e-4 {
        config.resolution
    } else {
        extent.max_element() / 48.0
    };
    let min_step = extent.max_element() / (max_dim.saturating_sub(3) as f32).max(1.0);
    step = step.max(min_step);

    // Pad by 2 cells so the surface is strictly closed inside the sampled volume!
    let pad = Vec3::splat(step * 2.0);
    let orig = bmin - pad;
    let span = (bmax + pad) - orig;
    let nx = ((span.x / step).ceil() as usize).clamp(4, max_dim);
    let ny = ((span.y / step).ceil() as usize).clamp(4, max_dim);
    let nz = ((span.z / step).ceil() as usize).clamp(4, max_dim);

    let sx = nx + 1;
    let sy = ny + 1;
    let sz = nz + 1;
    let mut field = vec![1.0f32; sx * sy * sz];
    let gidx = |x: usize, y: usize, z: usize| -> usize { (z * sy + y) * sx + x };

    for z in 0..sz {
        let wz = orig.z + z as f32 * step;
        for y in 0..sy {
            let wy = orig.y + y as f32 * step;
            for x in 0..sx {
                let wx = orig.x + x as f32 * step;
                let d = eval_sdf(Vec3::new(wx, wy, wz));
                field[gidx(x, y, z)] = if d.is_finite() { d } else { 1.0 };
            }
        }
    }

    // Pass 1: Place 1 dual vertex per sign-changing cell at the centroid of zero-crossing edges.
    let mut cell_to_vert: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut colors_rgba: Vec<[f32; 4]> = Vec::new();
    let mut out_min = Vec3::splat(f32::INFINITY);
    let mut out_max = Vec3::splat(f32::NEG_INFINITY);
    let grad_eps = (step * 0.25).max(1e-4);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let vals = [
                    field[gidx(x, y, z)],
                    field[gidx(x + 1, y, z)],
                    field[gidx(x, y + 1, z)],
                    field[gidx(x + 1, y + 1, z)],
                    field[gidx(x, y, z + 1)],
                    field[gidx(x + 1, y, z + 1)],
                    field[gidx(x, y + 1, z + 1)],
                    field[gidx(x + 1, y + 1, z + 1)],
                ];
                let mut mask = 0u8;
                for (ci, &v) in vals.iter().enumerate() {
                    if v <= 0.0 {
                        mask |= 1 << ci;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut sum = Vec3::ZERO;
                let mut count = 0u32;
                for &(a, b) in &CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va <= 0.0) != (vb <= 0.0) {
                        let denom = va - vb;
                        let t = if denom.abs() > 1e-8 {
                            (va / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let pa = Vec3::from(CORNER_OFFSETS[a]);
                        let pb = Vec3::from(CORNER_OFFSETS[b]);
                        sum += pa.lerp(pb, t);
                        count += 1;
                    }
                }
                let local_c = if count > 0 {
                    sum / count as f32
                } else {
                    Vec3::splat(0.5)
                };
                let cell_min = orig + Vec3::new(x as f32, y as f32, z as f32) * step;
                let mut wp = cell_min + local_c * step;

                // Optional Newton projection onto exact zero isosurface clamped inside the cell!
                for _ in 0..config.newton_iters.min(4) {
                    let d = eval_sdf(wp);
                    if !d.is_finite() || d.abs() < step * 0.01 {
                        break;
                    }
                    let gx = eval_sdf(wp + Vec3::X * grad_eps) - eval_sdf(wp - Vec3::X * grad_eps);
                    let gy = eval_sdf(wp + Vec3::Y * grad_eps) - eval_sdf(wp - Vec3::Y * grad_eps);
                    let gz = eval_sdf(wp + Vec3::Z * grad_eps) - eval_sdf(wp - Vec3::Z * grad_eps);
                    let g = Vec3::new(gx, gy, gz) / (2.0 * grad_eps);
                    let gl = g.length();
                    if gl > 1e-4 {
                        wp -= (g / gl) * (d / gl).clamp(-step * 0.35, step * 0.35);
                        wp = wp.clamp(cell_min, cell_min + Vec3::splat(step));
                    } else {
                        break;
                    }
                }

                let vid = positions.len() as u32;
                cell_to_vert.insert((x, y, z), vid);
                out_min = out_min.min(wp);
                out_max = out_max.max(wp);
                positions.push(wp.to_array());
                colors_rgba.push(eval_color(wp));
            }
        }
    }

    if positions.is_empty() {
        return Err("Surface Nets found 0 sign-changing isosurface cells".to_string());
    }

    // Pass 2: Emit dual quads around every interior sign-changing grid edge (X, Y, Z).
    let mut indices: Vec<u32> = Vec::with_capacity(positions.len() * 6);
    let mut push_quad = |v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
        if !flip {
            indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        } else {
            indices.extend_from_slice(&[v0, v2, v1, v0, v3, v2]);
        }
    };

    for z in 1..nz {
        for y in 1..ny {
            for x in 1..nx {
                let v_base = field[gidx(x, y, z)] <= 0.0;

                // Edge along +X: (x, y, z) -> (x+1, y, z), shared by 4 cells around (y-1..y, z-1..z)
                if x < nx {
                    let v_x = field[gidx(x + 1, y, z)] <= 0.0;
                    if v_base != v_x {
                        if let (Some(&c0), Some(&c1), Some(&c2), Some(&c3)) = (
                            cell_to_vert.get(&(x, y - 1, z - 1)),
                            cell_to_vert.get(&(x, y, z - 1)),
                            cell_to_vert.get(&(x, y, z)),
                            cell_to_vert.get(&(x, y - 1, z)),
                        ) {
                            push_quad(c0, c1, c2, c3, !v_base);
                        }
                    }
                }

                // Edge along +Y: (x, y, z) -> (x, y+1, z), shared by 4 cells around (x-1..x, z-1..z)
                if y < ny {
                    let v_y = field[gidx(x, y + 1, z)] <= 0.0;
                    if v_base != v_y {
                        if let (Some(&c0), Some(&c1), Some(&c2), Some(&c3)) = (
                            cell_to_vert.get(&(x - 1, y, z - 1)),
                            cell_to_vert.get(&(x - 1, y, z)),
                            cell_to_vert.get(&(x, y, z)),
                            cell_to_vert.get(&(x, y, z - 1)),
                        ) {
                            push_quad(c0, c1, c2, c3, !v_base);
                        }
                    }
                }

                // Edge along +Z: (x, y, z) -> (x, y, z+1), shared by 4 cells around (x-1..x, y-1..y)
                if z < nz {
                    let v_z = field[gidx(x, y, z + 1)] <= 0.0;
                    if v_base != v_z {
                        if let (Some(&c0), Some(&c1), Some(&c2), Some(&c3)) = (
                            cell_to_vert.get(&(x - 1, y - 1, z)),
                            cell_to_vert.get(&(x, y - 1, z)),
                            cell_to_vert.get(&(x, y, z)),
                            cell_to_vert.get(&(x - 1, y, z)),
                        ) {
                            push_quad(c0, c1, c2, c3, !v_base);
                        }
                    }
                }
            }
        }
    }

    if indices.len() < 3 {
        return Err("Surface Nets generated 0 triangles".to_string());
    }

    let normals = recompute_vertex_normals(&positions, &indices, config.smooth_normals);
    Ok(ExportedMeshBuffers {
        positions,
        normals,
        colors_rgba,
        indices,
        min_pos: out_min.to_array(),
        max_pos: out_max.to_array(),
    })
}

/// Extract a watertight Surface Nets mesh directly from an SDF/CSG `SceneScript`!
pub fn extract_surface_nets_from_scene_script(
    script: &SceneScript,
    config: SurfaceNetsConfig,
) -> Result<ExportedMeshBuffers, String> {
    if script.solids.is_empty() {
        return Err("SceneScript contains 0 SDF solids for Surface Nets reconstruction".to_string());
    }
    let compiled = CompiledCsgScene::compile(&script.solids);
    let full_tape: Vec<usize> = (0..compiled.solids.len()).collect();
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for node in &script.solids {
        if matches!(node.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
            continue;
        }
        let r = (bounds_with_modifiers(&node.shape, &node.modifiers) * Vec3::from(node.scale).abs())
            .length();
        let c = Vec3::from(node.pos);
        bmin = bmin.min(c - Vec3::splat(r));
        bmax = bmax.max(c + Vec3::splat(r));
    }
    if !bmin.is_finite() {
        return Err("SceneScript solids produced invalid bounds".to_string());
    }
    extract_surface_nets_from_sdf(
        bmin,
        bmax,
        config,
        |p| compiled.eval_tape(&full_tape, p).dist,
        |p| {
            let hit = compiled.eval_tape(&full_tape, p);
            let c = hit.blend_color;
            [
                crate::codecs::mesh_to_splats::srgb_f32_to_linear(c.x),
                crate::codecs::mesh_to_splats::srgb_f32_to_linear(c.y),
                crate::codecs::mesh_to_splats::srgb_f32_to_linear(c.z),
                1.0,
            ]
        },
    )
}

/// Reconstruct a watertight Surface Nets mesh from a general 3DGS splat cloud using a
/// spatially-hashed signed-envelope field (`union of oriented splat balls` + normal-weighted sign).
pub fn extract_surface_nets_from_splats(
    splats: &[SplatGpu],
    config: SurfaceNetsConfig,
) -> Result<ExportedMeshBuffers, String> {
    if splats.is_empty() {
        return Err("Cannot reconstruct Surface Nets mesh from 0 splats".to_string());
    }
    let (bmin, bmax) = compute_bounds(splats);
    let extent = (bmax - bmin).max(Vec3::splat(0.05));
    let max_dim = config.max_grid_dim.clamp(12, 128) as usize;
    let step = config
        .resolution
        .max(extent.max_element() / (max_dim.saturating_sub(4) as f32).max(1.0));
    let cell_sz = (step * 2.2).max(0.05);
    let inv_cell = 1.0 / cell_sz;

    struct CompactSplat {
        pos: Vec3,
        nrm: Vec3,
        rad: f32,
        lin_rgb: [f32; 3],
    }
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    let mut items = Vec::with_capacity(splats.len());
    for sp in splats {
        let pos = sp.position();
        if !pos.is_finite() {
            continue;
        }
        let (nrm, _) = unpack_normal_anim(sp.anim_extra[3]);
        let (rgb, _) = unpack_rgb_ramp(sp.cov0_color[3]);
        let trace = (sp.cov0_color[0] + sp.cov1_kind[0] + sp.cov1_kind[2]).max(1e-6);
        let rad = ((trace / 3.0).sqrt() * 1.45).clamp(step * 0.75, cell_sz * 0.9);
        let idx = items.len();
        items.push(CompactSplat {
            pos,
            nrm: if nrm.length_squared() > 1e-4 { nrm } else { Vec3::Y },
            rad,
            lin_rgb: [
                srgb_u8_to_linear(rgb[0]),
                srgb_u8_to_linear(rgb[1]),
                srgb_u8_to_linear(rgb[2]),
            ],
        });
        let cx = (pos.x * inv_cell).floor() as i32;
        let cy = (pos.y * inv_cell).floor() as i32;
        let cz = (pos.z * inv_cell).floor() as i32;
        grid.entry((cx, cy, cz)).or_default().push(idx);
    }

    let query = |p: Vec3| -> (f32, [f32; 4]) {
        let cx = (p.x * inv_cell).floor() as i32;
        let cy = (p.y * inv_cell).floor() as i32;
        let cz = (p.z * inv_cell).floor() as i32;
        let mut best_d = cell_sz * 1.5;
        let mut best_col = [0.75, 0.75, 0.75, 1.0];
        let mut best_dist_sq = f32::INFINITY;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &i in bucket {
                            let s = &items[i];
                            let dp = p - s.pos;
                            let d2 = dp.length_squared();
                            let d_ball = d2.sqrt() - s.rad;
                            if d_ball < best_d {
                                best_d = d_ball;
                            }
                            if d2 < best_dist_sq {
                                best_dist_sq = d2;
                                best_col = [s.lin_rgb[0], s.lin_rgb[1], s.lin_rgb[2], 1.0];
                            }
                            let _ = s.nrm;
                        }
                    }
                }
            }
        }
        (best_d, best_col)
    };

    let mut cfg = config;
    cfg.resolution = step;
    cfg.newton_iters = 0; // Ball-envelope field is already smooth on the grid
    extract_surface_nets_from_sdf(
        bmin - Vec3::splat(step),
        bmax + Vec3::splat(step),
        cfg,
        |p| query(p).0,
        |p| query(p).1,
    )
}

/// Recompute area-weighted smooth (or per-face) vertex normals for an `ExportedMeshBuffers`.
pub fn recompute_vertex_normals(
    positions: &[[f32; 3]],
    indices: &[u32],
    smooth: bool,
) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let pa = Vec3::from(positions[a]);
        let pb = Vec3::from(positions[b]);
        let pc = Vec3::from(positions[c]);
        let fnrm = (pb - pa).cross(pc - pa);
        let contrib = if smooth {
            fnrm
        } else {
            fnrm.normalize_or_zero()
        };
        accum[a] += contrib;
        accum[b] += contrib;
        accum[c] += contrib;
    }
    accum
        .into_iter()
        .map(|n| {
            let un = n.normalize_or_zero();
            if un.length_squared() > 1e-4 {
                un.to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect()
}

/// Inspect topological health (watertightness, Euler characteristic, boundary & non-manifold edges).
pub fn check_topology_health(mesh: &ExportedMeshBuffers) -> MeshTopologyReport {
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    let mut degenerate_triangles = 0usize;
    let tri_count = mesh.indices.len() / 3;

    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        if a == b
            || b == c
            || c == a
            || (a as usize) >= mesh.positions.len()
            || (b as usize) >= mesh.positions.len()
            || (c as usize) >= mesh.positions.len()
        {
            degenerate_triangles += 1;
            continue;
        }
        let pa = Vec3::from(mesh.positions[a as usize]);
        let pb = Vec3::from(mesh.positions[b as usize]);
        let pc = Vec3::from(mesh.positions[c as usize]);
        if (pb - pa).cross(pc - pa).length_squared() < 1e-12 {
            degenerate_triangles += 1;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    let boundary_edges = edge_counts.values().filter(|&&c| c == 1).count();
    let non_manifold_edges = edge_counts.values().filter(|&&c| c > 2).count();
    let v = mesh.positions.len() as i64;
    let e = edge_counts.len() as i64;
    let f = (tri_count - degenerate_triangles) as i64;
    let euler_characteristic = v - e + f;

    MeshTopologyReport {
        vertex_count: mesh.positions.len(),
        triangle_count: tri_count,
        boundary_edges,
        non_manifold_edges,
        degenerate_triangles,
        euler_characteristic,
        is_watertight: tri_count > 0 && boundary_edges == 0 && non_manifold_edges == 0,
    }
}

/// Weld vertices within `eps` spatial tolerance, dropping newly degenerate triangles and recomputing normals.
pub fn weld_vertices(mesh: &ExportedMeshBuffers, eps: f32) -> ExportedMeshBuffers {
    let tol = if eps.is_finite() && eps > 1e-7 { eps } else { 1e-4 };
    let inv = 1.0 / tol;
    let mut cell_map: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(mesh.positions.len());
    let mut remap = vec![0u32; mesh.positions.len()];
    let mut pos_out: Vec<[f32; 3]> = Vec::new();
    let mut col_out: Vec<[f32; 4]> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();

    for (i, &p) in mesh.positions.iter().enumerate() {
        let key = (
            (p[0] * inv).round() as i64,
            (p[1] * inv).round() as i64,
            (p[2] * inv).round() as i64,
        );
        let c = mesh.colors_rgba.get(i).copied().unwrap_or([1.0; 4]);
        if let Some(&vid) = cell_map.get(&key) {
            remap[i] = vid;
            let k = vid as usize;
            let n = counts[k] as f32;
            for ch in 0..3 {
                pos_out[k][ch] = (pos_out[k][ch] * n + p[ch]) / (n + 1.0);
            }
            for ch in 0..4 {
                col_out[k][ch] = (col_out[k][ch] * n + c[ch]) / (n + 1.0);
            }
            counts[k] += 1;
        } else {
            let vid = pos_out.len() as u32;
            cell_map.insert(key, vid);
            remap[i] = vid;
            pos_out.push(p);
            col_out.push(c);
            counts.push(1);
        }
    }

    let mut idx_out = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a != b && b != c && c != a {
            idx_out.extend_from_slice(&[a, b, c]);
        }
    }
    let normals = recompute_vertex_normals(&pos_out, &idx_out, true);
    let (min_pos, max_pos) = bounds_of_positions(&pos_out);
    ExportedMeshBuffers {
        positions: pos_out,
        normals,
        colors_rgba: col_out,
        indices: idx_out,
        min_pos,
        max_pos,
    }
}

/// Bevel/chamfer hard dihedral edges (`> angle_threshold_deg`) by insetting adjacent face corners
/// and stitching crisp chamfer ribbons along hard creases.
pub fn bevel_hard_edges(
    mesh: &ExportedMeshBuffers,
    angle_threshold_deg: f32,
    inset: f32,
) -> ExportedMeshBuffers {
    let inset_t = inset.clamp(0.01, 0.35);
    let cos_thresh = angle_threshold_deg.clamp(5.0, 175.0).to_radians().cos();
    let tri_count = mesh.indices.len() / 3;
    if tri_count == 0 {
        return mesh.clone();
    }

    let mut face_nrms = Vec::with_capacity(tri_count);
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for t in 0..tri_count {
        let (a, b, c) = (
            mesh.indices[t * 3],
            mesh.indices[t * 3 + 1],
            mesh.indices[t * 3 + 2],
        );
        let pa = Vec3::from(mesh.positions[a as usize]);
        let pb = Vec3::from(mesh.positions[b as usize]);
        let pc = Vec3::from(mesh.positions[c as usize]);
        face_nrms.push((pb - pa).cross(pc - pa).normalize_or_zero());
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_faces.entry(key).or_default().push(t);
        }
    }

    // Identify hard edges & vertices touching hard edges.
    let mut hard_edges: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
    let mut hard_verts: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for (&ekey, flist) in &edge_faces {
        if flist.len() == 2 {
            let (f0, f1) = (flist[0], flist[1]);
            if face_nrms[f0].dot(face_nrms[f1]) < cos_thresh {
                hard_edges.insert(ekey, (f0, f1));
                hard_verts.insert(ekey.0);
                hard_verts.insert(ekey.1);
            }
        }
    }
    if hard_edges.is_empty() {
        return mesh.clone();
    }

    // Split triangles, insetting vertices that lie on hard creases toward each face's centroid,
    // and bridge every hard edge with a 2-triangle bevel quad!
    let mut out_pos: Vec<[f32; 3]> = Vec::with_capacity(tri_count * 3);
    let mut out_col: Vec<[f32; 4]> = Vec::with_capacity(tri_count * 3);
    let mut out_idx: Vec<u32> = Vec::with_capacity(tri_count * 3 + hard_edges.len() * 6);
    // Track per-(face, orig_vert) -> new_vert_idx for stitching chamfer quads.
    let mut face_vert_map: HashMap<(usize, u32), u32> = HashMap::with_capacity(tri_count * 3);

    for t in 0..tri_count {
        let orig = [
            mesh.indices[t * 3],
            mesh.indices[t * 3 + 1],
            mesh.indices[t * 3 + 2],
        ];
        let pts = [
            Vec3::from(mesh.positions[orig[0] as usize]),
            Vec3::from(mesh.positions[orig[1] as usize]),
            Vec3::from(mesh.positions[orig[2] as usize]),
        ];
        let centroid = (pts[0] + pts[1] + pts[2]) / 3.0;
        let mut new_tri = [0u32; 3];
        for k in 0..3 {
            let ov = orig[k];
            let p_new = if hard_verts.contains(&ov) {
                pts[k].lerp(centroid, inset_t)
            } else {
                pts[k]
            };
            let nv = out_pos.len() as u32;
            out_pos.push(p_new.to_array());
            out_col.push(mesh.colors_rgba.get(ov as usize).copied().unwrap_or([1.0; 4]));
            face_vert_map.insert((t, ov), nv);
            new_tri[k] = nv;
        }
        out_idx.extend_from_slice(&new_tri);
    }

    for (&(u, v), &(f0, f1)) in &hard_edges {
        if let (Some(&u0), Some(&v0), Some(&u1), Some(&v1)) = (
            face_vert_map.get(&(f0, u)),
            face_vert_map.get(&(f0, v)),
            face_vert_map.get(&(f1, u)),
            face_vert_map.get(&(f1, v)),
        ) {
            out_idx.extend_from_slice(&[u0, v0, v1, u0, v1, u1]);
        }
    }

    let normals = recompute_vertex_normals(&out_pos, &out_idx, false);
    let (min_pos, max_pos) = bounds_of_positions(&out_pos);
    ExportedMeshBuffers {
        positions: out_pos,
        normals,
        colors_rgba: out_col,
        indices: out_idx,
        min_pos,
        max_pos,
    }
}

/// Slice a mesh cleanly along plane `(plane_origin, plane_normal)` keeping the positive half-space
/// `(p - origin)·n >= 0`, optionally capping the planar cut cross-section so the result stays watertight!
pub fn plane_slice_and_cap(
    mesh: &ExportedMeshBuffers,
    plane_origin: Vec3,
    plane_normal: Vec3,
    cap_hole: bool,
) -> ExportedMeshBuffers {
    let n = plane_normal.normalize_or_zero();
    if n.length_squared() < 1e-4 {
        return mesh.clone();
    }
    let mut out_pos: Vec<[f32; 3]> = Vec::new();
    let mut out_col: Vec<[f32; 4]> = Vec::new();
    let mut out_idx: Vec<u32> = Vec::new();
    let mut cut_segments: Vec<(Vec3, Vec3, [f32; 4])> = Vec::new();

    let mut push_vert = |p: Vec3, c: [f32; 4]| -> u32 {
        let id = out_pos.len() as u32;
        out_pos.push(p.to_array());
        out_col.push(c);
        id
    };
    let lerp_col = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    };

    for tri in mesh.indices.chunks_exact(3) {
        let idx = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if idx[0] >= mesh.positions.len()
            || idx[1] >= mesh.positions.len()
            || idx[2] >= mesh.positions.len()
        {
            continue;
        }
        let pts = [
            Vec3::from(mesh.positions[idx[0]]),
            Vec3::from(mesh.positions[idx[1]]),
            Vec3::from(mesh.positions[idx[2]]),
        ];
        let cols = [
            mesh.colors_rgba.get(idx[0]).copied().unwrap_or([1.0; 4]),
            mesh.colors_rgba.get(idx[1]).copied().unwrap_or([1.0; 4]),
            mesh.colors_rgba.get(idx[2]).copied().unwrap_or([1.0; 4]),
        ];
        let dists = [
            (pts[0] - plane_origin).dot(n),
            (pts[1] - plane_origin).dot(n),
            (pts[2] - plane_origin).dot(n),
        ];
        let inside = [dists[0] >= 0.0, dists[1] >= 0.0, dists[2] >= 0.0];
        let in_count = inside.iter().filter(|&&b| b).count();
        if in_count == 0 {
            continue;
        }
        if in_count == 3 {
            let v0 = push_vert(pts[0], cols[0]);
            let v1 = push_vert(pts[1], cols[1]);
            let v2 = push_vert(pts[2], cols[2]);
            out_idx.extend_from_slice(&[v0, v1, v2]);
            continue;
        }

        // Clip triangle by Sutherland-Hodgman against single half-space
        let mut poly_p: Vec<Vec3> = Vec::with_capacity(4);
        let mut poly_c: Vec<[f32; 4]> = Vec::with_capacity(4);
        let mut cross_pts: Vec<(Vec3, [f32; 4])> = Vec::with_capacity(2);
        for e in 0..3 {
            let ne = (e + 1) % 3;
            if inside[e] {
                poly_p.push(pts[e]);
                poly_c.push(cols[e]);
            }
            if inside[e] != inside[ne] {
                let denom = dists[e] - dists[ne];
                let t = if denom.abs() > 1e-8 {
                    (dists[e] / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let ip = pts[e].lerp(pts[ne], t);
                let ic = lerp_col(cols[e], cols[ne], t);
                poly_p.push(ip);
                poly_c.push(ic);
                cross_pts.push((ip, ic));
            }
        }
        if poly_p.len() >= 3 {
            let v0 = push_vert(poly_p[0], poly_c[0]);
            for k in 1..(poly_p.len() - 1) {
                let vk = push_vert(poly_p[k], poly_c[k]);
                let vk1 = push_vert(poly_p[k + 1], poly_c[k + 1]);
                out_idx.extend_from_slice(&[v0, vk, vk1]);
            }
        }
        if cross_pts.len() == 2 {
            cut_segments.push((cross_pts[0].0, cross_pts[1].0, cross_pts[0].1));
        }
    }

    if cap_hole && cut_segments.len() >= 3 {
        let mut centroid = Vec3::ZERO;
        let mut avg_col = [0.0f32; 4];
        for &(a, b, c) in &cut_segments {
            centroid += (a + b) * 0.5;
            for ch in 0..4 {
                avg_col[ch] += c[ch];
            }
        }
        let inv_n = 1.0 / cut_segments.len() as f32;
        centroid *= inv_n;
        for ch in 0..4 {
            avg_col[ch] *= inv_n;
        }
        let center_v = push_vert(centroid, avg_col);
        let (t1, t2) = engine_splat::types::tangent_basis(n);
        for &(a, b, c) in &cut_segments {
            let va = push_vert(a, c);
            let vb = push_vert(b, c);
            // Orient cap triangle normal toward `-n` (outward of the cut plane!)
            let tri_n = (a - centroid).cross(b - centroid);
            if tri_n.dot(-n) >= 0.0 {
                out_idx.extend_from_slice(&[center_v, va, vb]);
            } else {
                out_idx.extend_from_slice(&[center_v, vb, va]);
            }
        }
        let _ = (t1, t2, Vec2::ZERO);
    }

    let raw = ExportedMeshBuffers {
        positions: out_pos,
        normals: Vec::new(),
        colors_rgba: out_col,
        indices: out_idx,
        min_pos: [0.0; 3],
        max_pos: [0.0; 3],
    };
    weld_vertices(&raw, 1e-4)
}

fn bounds_of_positions(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in positions {
        let v = Vec3::from(p);
        if v.is_finite() {
            bmin = bmin.min(v);
            bmax = bmax.max(v);
        }
    }
    if !bmin.is_finite() {
        ([0.0; 3], [0.0; 3])
    } else {
        (bmin.to_array(), bmax.to_array())
    }
}
