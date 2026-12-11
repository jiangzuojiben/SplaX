//! Load-time normal orientation consistency propagation and flatness-confidence denoising
//! for 3DGS formats that do not store an explicit signed normal channel (`.spz`, `.compressed.ply`,
//! `.splat`, `KHR_gaussian_splatting`, and `.ply` files without `nx/ny/nz`).
//!
//! Two-stage O(N) spatial-hash pipeline:
//! 1. **Tangent-plane coplanar orientation consistency**: measures the fraction of anti-parallel
//!    tangent-plane neighbors among flat disc splats (`flatness >= 0.35`).
//!    - If the cloud is already consistently oriented (e.g., SplaX-exported `.spz` where local `+Z`
//!      was canonicalized to `+n_out`, anti-parallel rate `<= 2%`), sign-flip propagation is skipped
//!      so authored normals are never disturbed.
//!    - Otherwise (e.g., unoriented external `.spz`/`.ply` with random ±50% shortest-axis signs),
//!      runs confidence-seeded BFS across same-sheet neighbors and orients each connected component
//!      outward via centroid voting.
//! 2. **Flatness-confidence denoising**: for near-spherical splats (`flatness = 1 - s_min / s_mid < 0.35`),
//!    suppresses random shortest-axis noise by blending toward the confidence-weighted normal of
//!    neighboring flat splats.

use engine_splat::types::{AnimMode, SplatGpu, pack_normal_anim, unpack_normal_anim};
use glam::Vec3;
use std::collections::{HashMap, VecDeque};

/// Compute flatness confidence in `[0, 1]` from principal semi-scales: `1 - s_min / s_mid`.
/// Flat surface discs yield values near `1.0`; near-spherical blobs yield values near `0.0`.
#[inline]
pub fn flatness_confidence(scale: Vec3) -> f32 {
    let mut s = [
        if scale.x.is_finite() { scale.x.abs() } else { 1e-4 },
        if scale.y.is_finite() { scale.y.abs() } else { 1e-4 },
        if scale.z.is_finite() { scale.z.abs() } else { 1e-4 },
    ];
    s.sort_by(|a, b| a.total_cmp(b));
    let s_min = s[0];
    let s_mid = s[1].max(1e-6);
    (1.0 - s_min / s_mid).clamp(0.0, 1.0)
}

#[inline]
fn mid_scale(scale: Vec3) -> f32 {
    let mut s = [
        if scale.x.is_finite() { scale.x.abs() } else { 0.01 },
        if scale.y.is_finite() { scale.y.abs() } else { 0.01 },
        if scale.z.is_finite() { scale.z.abs() } else { 0.01 },
    ];
    s.sort_by(|a, b| a.total_cmp(b));
    s[1]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn cell_coord(p: Vec3, inv_cell: f32) -> (i32, i32, i32) {
    (
        (p.x * inv_cell).floor().clamp(-1e8, 1e8) as i32,
        (p.y * inv_cell).floor().clamp(-1e8, 1e8) as i32,
        (p.z * inv_cell).floor().clamp(-1e8, 1e8) as i32,
    )
}

fn for_each_neighbor<F: FnMut(usize, Vec3, f32)>(
    idx: usize,
    positions: &[Vec3],
    grid: &HashMap<(i32, i32, i32), Vec<usize>>,
    inv_cell: f32,
    search_r2: f32,
    mut cb: F,
) {
    let p = positions[idx];
    let (cx, cy, cz) = cell_coord(p, inv_cell);
    let mut visited = 0usize;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                    for &j in bucket {
                        if j == idx {
                            continue;
                        }
                        let dp = positions[j] - p;
                        let d2 = dp.length_squared();
                        if d2 > 1e-12 && d2 <= search_r2 {
                            cb(j, dp, d2);
                            visited += 1;
                            if visited >= 32 {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Orient and denoise shortest-axis-inferred normals on decoded 3DGS splats in-place.
///
/// `scales` must correspond 1:1 to `splats` in the same SplaX local coordinate space.
pub fn orient_and_denoise_inferred_normals(splats: &mut [SplatGpu], scales: &[Vec3]) {
    let n = splats.len();
    if n < 4 || scales.len() != n {
        return;
    }

    // 1. Extract positions, normals, anim modes, flatness confidences, and median tangent radius.
    let mut positions = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut anim_modes = Vec::with_capacity(n);
    let mut conf = Vec::with_capacity(n);
    let mut global_sum = Vec3::ZERO;

    let sample_step = (n / 4096).max(1);
    let mut sample_radii = Vec::with_capacity((n / sample_step) + 1);

    for i in 0..n {
        let p = splats[i].position();
        let (nrm, mode) = unpack_normal_anim(splats[i].anim_extra[3]);
        let nrm = {
            let v = nrm.normalize_or_zero();
            if v.length_squared() > 1e-4 { v } else { Vec3::Y }
        };
        let sc = scales[i];
        let f = flatness_confidence(sc);
        if i % sample_step == 0 {
            sample_radii.push(mid_scale(sc));
        }
        positions.push(p);
        normals.push(nrm);
        anim_modes.push(mode);
        conf.push(f);
        global_sum += p;
    }
    let global_center = global_sum / (n as f32);

    sample_radii.sort_by(|a, b| a.total_cmp(b));
    let median_r = sample_radii
        .get(sample_radii.len() / 2)
        .copied()
        .unwrap_or(0.02)
        .clamp(1e-4, 0.5);

    // Spatial hash cell size tuned to local surface neighborhood (~3x median tangent radius).
    let cell_size = (median_r * 3.0).clamp(2e-3, 1.0);
    let inv_cell = 1.0 / cell_size;
    let search_r = cell_size * 1.35;
    let search_r2 = search_r * search_r;

    const MAX_PER_CELL: usize = 20;
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(n / 2);
    for (i, &p) in positions.iter().enumerate() {
        let key = cell_coord(p, inv_cell);
        let bucket = grid.entry(key).or_default();
        if bucket.len() < MAX_PER_CELL {
            bucket.push(i);
        }
    }

    // 2. Measure anti-parallel rate among flat, tangent-plane coplanar neighbors.
    //    Checking `|dp · n_i| / |dp| < 0.30` restricts comparison to the SAME surface sheet,
    //    avoiding false positives across back-to-back paired double-sided splats.
    const FLAT_THRESH: f32 = 0.35;
    let mut coplanar_pairs = 0u64;
    let mut antiparallel_pairs = 0u64;
    let probe_step = (n / 8192).max(1);
    for i in (0..n).step_by(probe_step) {
        if conf[i] < FLAT_THRESH {
            continue;
        }
        let ni = normals[i];
        for_each_neighbor(i, &positions, &grid, inv_cell, search_r2, |j, dp, d2| {
            if conf[j] < FLAT_THRESH {
                return;
            }
            let inv_d = d2.sqrt().recip();
            let plane_off = dp.dot(ni).abs() * inv_d;
            if plane_off > 0.30 {
                return;
            }
            let d = ni.dot(normals[j]);
            if d.abs() > 0.65 {
                coplanar_pairs += 1;
                if d < -0.65 {
                    antiparallel_pairs += 1;
                }
            }
        });
    }

    let antiparallel_ratio = if coplanar_pairs >= 16 {
        antiparallel_pairs as f32 / coplanar_pairs as f32
    } else {
        0.0
    };

    let mut modified = vec![false; n];

    // 3. Stage 1: Unoriented cloud detected -> BFS connected-component orientation propagation.
    if antiparallel_ratio > 0.02 {
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        let mut comp_nodes: Vec<usize> = Vec::new();

        // Process highest-flatness splats as seeds first.
        let mut seed_order: Vec<usize> = (0..n).filter(|&i| conf[i] >= FLAT_THRESH).collect();
        seed_order.sort_by(|&a, &b| conf[b].total_cmp(&conf[a]));

        for seed in seed_order {
            if visited[seed] {
                continue;
            }
            visited[seed] = true;
            queue.clear();
            comp_nodes.clear();
            queue.push_back(seed);
            comp_nodes.push(seed);

            while let Some(u) = queue.pop_front() {
                let nu = normals[u];
                let mut to_push: Vec<(usize, bool)> = Vec::new();
                for_each_neighbor(u, &positions, &grid, inv_cell, search_r2, |v, dp, d2| {
                    if visited[v] || conf[v] < 0.20 {
                        return;
                    }
                    let inv_d = d2.sqrt().recip();
                    let plane_off = dp.dot(nu).abs() * inv_d;
                    if plane_off > 0.35 {
                        return;
                    }
                    let d = nu.dot(normals[v]);
                    if d.abs() > 0.35 {
                        to_push.push((v, d < 0.0));
                    }
                });
                for (v, flip) in to_push {
                    if visited[v] {
                        continue;
                    }
                    visited[v] = true;
                    if flip {
                        normals[v] = -normals[v];
                        modified[v] = true;
                    }
                    queue.push_back(v);
                    comp_nodes.push(v);
                }
            }

            // Orient the entire connected component outward using weighted radial voting.
            if comp_nodes.len() >= 3 {
                let mut comp_center = Vec3::ZERO;
                for &idx in &comp_nodes {
                    comp_center += positions[idx];
                }
                comp_center /= comp_nodes.len() as f32;
                // Prefer component center for large closed components, blend with global center
                // for small patches on a larger object.
                let ref_center = if comp_nodes.len() * 4 >= n {
                    comp_center
                } else {
                    global_center
                };
                let mut outward_vote = 0.0f64;
                for &idx in &comp_nodes {
                    let radial = positions[idx] - ref_center;
                    let w = conf[idx] as f64;
                    outward_vote += (radial.dot(normals[idx]) as f64) * w;
                }
                if outward_vote < 0.0 {
                    for &idx in &comp_nodes {
                        normals[idx] = -normals[idx];
                        modified[idx] = true;
                    }
                }
            }
        }
    }

    // 4. Stage 2: Flatness-confidence denoising for near-spherical splats (`conf < FLAT_THRESH`).
    let inv_two_sigma2 = 0.5 / (cell_size * cell_size).max(1e-8);
    let mut denoised_normals = Vec::new();
    for i in 0..n {
        if conf[i] >= FLAT_THRESH {
            continue;
        }
        let mut acc = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        for_each_neighbor(i, &positions, &grid, inv_cell, search_r2, |j, _dp, d2| {
            if conf[j] < FLAT_THRESH {
                return;
            }
            let w = conf[j] * (-d2 * inv_two_sigma2).exp();
            acc += normals[j] * w;
            w_sum += w;
        });

        let target = if w_sum > 1e-4 && acc.length_squared() > 1e-6 {
            acc.normalize()
        } else {
            let radial = (positions[i] - global_center).normalize_or_zero();
            if radial.length_squared() > 1e-4 {
                radial
            } else {
                continue;
            }
        };

        let blend = 1.0 - smoothstep(0.10, FLAT_THRESH, conf[i]);
        let mut own = normals[i];
        if own.dot(target) < 0.0 {
            own = -own;
        }
        let blended = (own * (1.0 - blend) + target * blend).normalize_or_zero();
        if blended.length_squared() > 1e-4 {
            denoised_normals.push((i, blended));
        }
    }
    for (i, nrm) in denoised_normals {
        normals[i] = nrm;
        modified[i] = true;
    }

    // 5. Pack updated normals back into `SplatGpu::anim_extra[3]`, preserving existing anim_mode byte.
    for i in 0..n {
        if modified[i] {
            let packed_xyz = pack_normal_anim(normals[i], AnimMode::Static).to_bits() & 0x00FF_FFFF;
            let bits = packed_xyz | ((anim_modes[i] as u32) << 24);
            splats[i].anim_extra[3] = f32::from_bits(bits);
        }
    }
}
